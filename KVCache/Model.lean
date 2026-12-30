import Std

/-!
Full-attention pages in a single pool shared by all decoder layers.
A logical position names an index in the layer's *shifted* K and V views.
The physical block stride is twice the page length times the layer count.
-/
namespace KVCache

/-- Physical block ID paired with its 1-based allocation event.
A shared page keeps its original generation, even if the original request ended. -/
structure Lease where
  block : Nat
  born : Nat
  deriving DecidableEq, Repr

structure Layout where
  page : Nat
  layers : Nat
  channels : Nat
  first : Nat
  count : Nat
  projectionRows : Nat
  projectionCols : Nat
  vocabSize : Nat
  deriving DecidableEq, Repr

def Layout.stride (c : Layout) := c.layers * 2 * c.page

def Layout.blocks (c : Layout) (len : Nat) := (len + c.page - 1) / c.page

def Layout.inside (c : Layout) (block : Nat) :=
  c.first ≤ block ∧ block < c.first + c.count

/-- Index into a shifted view, before adding the layer and K/V offset. -/
def Layout.slot (c : Layout) (table : List Lease) (i : Nat) :=
  let b := table[i / c.page]?.getD ⟨0, 0⟩
  b.block * c.stride + i % c.page

def Layout.addresses (c : Layout) (table : List Lease) (n : Nat) :=
  (List.range n).map (c.slot table)

/-- A release tag and observed row-major BF16 gate/up projection words at layer 0.
The training-side source and version labels need independent validation. -/
structure Release where
  version : Nat
  gate : List Nat
  up : List Nat
  deriving DecidableEq, Repr

/-- One row per logical token. Each row concatenates all K/V channels of every layer. -/
abbrev Rows := List (List Int)

structure View where
  request : Nat
  version : Nat
  adapter : Nat
  tokens : List Nat
  table : List Lease
  values : Rows
  deriving DecidableEq, Repr

structure Frame where
  view : View
  past : Nat
  reads : List Nat
  writes : List Nat
  fresh : Rows
  logits : List Int
  reference : List Int
  /-- Row-major BF16 words read when each layer-0 linear operator executes. -/
  gate : List (List Nat)
  up : List (List Nat)
  deriving DecidableEq, Repr

def Frame.release (f : Frame) : Release :=
  ⟨f.view.version, f.gate.flatten, f.up.flatten⟩

inductive Event where
  | run (frame : Frame)
  | fork (source target : Nat) (table : List Lease) (copies : List (Nat × Nat))
  | free (request : Nat)
  | evict
  | reset
  | load (version : Nat)
  deriving DecidableEq, Repr

structure Trace where
  layout : Layout
  releases : List Release
  events : List Event
  deriving DecidableEq, Repr

/-- A page carries a whole causal prefix, but only the KV rows of this block.
Version and adapter are isolation domains even when projections happen to match. -/
structure Content where
  version : Nat
  adapter : Nat
  tokens : List Nat
  values : Rows
  deriving DecidableEq, Repr

structure Page where
  lease : Lease
  content : Content
  deriving DecidableEq, Repr

def View.slice (v : View) (c : Layout) (k stop : Nat) : Content :=
  let n := min stop ((k + 1) * c.page)
  ⟨v.version, v.adapter, v.tokens.take n, (v.values.take n).drop (k * c.page)⟩

/-- Only pages touching a new write are assigned. Unchanged shared pages
keep their prior owner, generation and payload in the pool. -/
def Frame.written (f : Frame) (c : Layout) : List Page :=
  (f.view.table.zipIdx.filter fun (_, k) => f.past < (k + 1) * c.page).map fun (b, k) =>
    ⟨b, f.view.slice c k f.view.tokens.length⟩

structure State where
  clock : Nat
  version : Nat
  live : List View
  pages : List Page
  deriving DecidableEq, Repr

def Trace.initial (t : Trace) : State :=
  ⟨1, (t.releases.head?.map Release.version).getD 0, [], []⟩

def State.find (s : State) (req : Nat) := s.live.find? (·.request == req)
def State.fetch (s : State) (b : Nat) := s.pages.find? (·.lease.block == b)
def State.except (s : State) (req : Nat) := s.live.filter (·.request != req)

def View.uses (v : View) (block : Nat) :=
  v.table.any (·.block == block)

/-- Forking shares the immutable complete prefix. Only the private partial
tail copy allocates a new page. Sources are read from the pre-fork state. -/
def State.copied (s : State) (pairs : List (Nat × Nat)) : List Page :=
  pairs.filterMap fun (src, dst) =>
    (s.fetch src).map fun old => ⟨⟨dst, s.clock⟩, old.content⟩

def State.install (s : State) (new : List Page) :=
  new ++ s.pages.filter fun p => !(new.any (·.lease.block == p.lease.block))

/-- Deterministic ghost pool. Its hypotheses are checked separately at each
cut. A free drops unreferenced partial pages, while immutable complete pages
survive until eviction or reset. The allocation clock survives resets. -/
def advance (c : Layout) (s : State) (e : Event) : State :=
  let next := { s with clock := s.clock + 1 }
  match e with
  | .run f =>
    { next with
      live := f.view :: s.except f.view.request
      pages := s.install (f.written c) }
  | .fork src dst table copies =>
    let child := (s.find src).map fun parent => { parent with request := dst, table := table }
    { next with live := child.toList ++ s.live, pages := s.install (s.copied copies) }
  | .free req =>
    let rest := s.except req
    { next with live := rest
                pages := s.pages.filter fun p =>
                  p.content.values.length == c.page || rest.any (·.uses p.lease.block) }
  | .evict => { next with pages := s.pages.filter fun p => s.live.any (·.uses p.lease.block) }
  | .reset => { next with pages := [], live := [] }
  | .load version => { next with version := version }

/-- Reconstruct the pool immediately before the next event in this history. -/
def Trace.before (t : Trace) (history : List Event) :=
  history.foldl (advance t.layout) t.initial

end KVCache
