import KVCache.Address

/-! A second observation path for deployments. The pool model erases all
floating point payloads, retaining lengths, tokens and allocation epochs.
It does not claim that an unobserved model or score vector is correct. -/
namespace KVCache

structure Geometry where
  page : Nat
  layers : Nat
  first : Nat
  count : Nat
  deriving DecidableEq

def Layout.geometry (c : Layout) : Geometry := ⟨c.page, c.layers, c.first, c.count⟩

/-- Only the address and page fields are used by the physical policy. -/
def Geometry.layout (g : Geometry) : Layout :=
  ⟨g.page, g.layers, 0, g.first, g.count, 0, 0, 0⟩

structure Launch where
  request : Nat
  version : Nat
  adapter : Nat
  tokens : List Nat
  past : Nat
  table : List Lease
  deriving DecidableEq

def Frame.launch (f : Frame) : Launch :=
  ⟨f.view.request, f.view.version, f.view.adapter, f.view.tokens, f.past, f.view.table⟩

/-- Empty channel lists retain only the presence of a written token in each page. -/
def Launch.erased (u : Launch) : Frame :=
  ⟨⟨u.request, u.version, u.adapter, u.tokens, u.table, List.replicate u.tokens.length []⟩,
    u.past, [], [], [], [], [], [], []⟩

inductive Operation where
  | run (u : Launch)
  | fork (source target : Nat) (table : List Lease) (copies : List (Nat × Nat))
  | free (request : Nat)
  | evict
  | reset
  | load (version : Nat)
  deriving DecidableEq

def Event.operation : Event → Operation
  | .run f => .run f.launch
  | .fork s t b p => .fork s t b p
  | .free r => .free r
  | .evict => .evict
  | .reset => .reset
  | .load v => .load v

def Operation.erased : Operation → Event
  | .run u => .run u.erased
  | .fork s t b p => .fork s t b p
  | .free r => .free r
  | .evict => .evict
  | .reset => .reset
  | .load v => .load v

/-- Absolute row indices at the underlying storage, including the layer and
key/value view displacement. Lane 2*i is K and lane 2*i+1 is V. -/
structure Lane where
  reads : List Nat
  writes : List Nat
  deriving DecidableEq

def Layout.lane (c : Layout) (u : Launch) (i : Nat) : Lane :=
  let rows := (c.addresses u.table u.tokens.length).map (· + i * c.page)
  ⟨rows, rows.drop u.past⟩

def Layout.lanes (c : Layout) (u : Launch) :=
  (List.range (2 * c.layers)).map (c.lane u)

/-- Pool grants, ledger acquires, prefix probes, physical block copies,
queued generation stamps and ATen observations are distinct measurements. -/
structure IORecord where
  granted : List Nat
  acquired : List Nat
  lookup : Option (List Nat)
  copies : List (Nat × Nat)
  ticket : List Lease
  lanes : List Lane
  deriving DecidableEq

structure Snapshot where
  live : List (Nat × List Nat)
  registered : List Nat
  cached : List Nat
  shared : List (Nat × Nat)
  deriving DecidableEq

structure Entry where
  op : Operation
  io : IORecord
  returned : List Nat
  snapshot : Snapshot
  deriving DecidableEq

structure Audit where
  geometry : Geometry
  initial : Nat
  steps : List Entry
  deriving DecidableEq

def Geometry.next (g : Geometry) (s : State) (e : Entry) :=
  advance g.layout s e.op.erased

def Audit.start (a : Audit) : State := ⟨1, a.initial, [], []⟩

def Audit.before (a : Audit) (pre : List Entry) := pre.foldl a.geometry.next a.start

def State.refs (s : State) (id : Nat) :=
  (s.live.filter (·.uses id)).length

def State.snapshot (s : State) (page : Nat) : Snapshot :=
  let full := (s.pages.filter (·.content.values.length == page)).map (·.lease.block)
  let shared := s.pages.filterMap fun p =>
    let n := s.refs p.lease.block
    if 1 < n then some (p.lease.block, n) else none
  ⟨s.live.map (fun v => (v.request, v.table.map Lease.block)),
   full, full.filter (fun id => s.refs id == 0), shared⟩

abbrev Snapshot.Agrees (a b : Snapshot) : Prop :=
  a.live.Perm b.live ∧ a.registered.Perm b.registered ∧
  a.cached.Perm b.cached ∧ a.shared.Perm b.shared

def State.discarded (s next : State) :=
  (s.pages.map (·.lease.block)).filter fun id => !(next.pages.any (·.lease.block == id))

def expected (g : Geometry) (s : State) : Operation → IORecord
  | .run u =>
    let n := g.layout.blocks u.past
    let probe := if (s.find u.request).isNone then
      some ((u.table.take n).map Lease.block) else none
    ⟨(u.table.drop n).map Lease.block, probe.getD [], probe, [], u.table, g.layout.lanes u⟩
  | .fork _ _ table pairs =>
    ⟨pairs.map Prod.snd, (table.take (table.length - pairs.length)).map Lease.block,
      none, pairs, [], []⟩
  | _ => ⟨[], [], none, [], [], []⟩

def Launch.Guarded (u : Launch) (c : Layout) (s : State) : Prop :=
  u.version = s.version ∧ u.past < u.tokens.length ∧ c.Table u.table u.tokens.length ∧
  u.erased.Extends c s ∧ (∀ p ∈ u.table.zipIdx, u.erased.Owns c s p.1 p.2)

def Launch.test (u : Launch) (c : Layout) (s : State) : Bool :=
  u.version == s.version && u.past < u.tokens.length && c.tableOK u.table u.tokens.length &&
  u.erased.extendsOK c s && u.table.zipIdx.all (fun p => u.erased.ownsOK c s p.1 p.2)

theorem Launch.test_iff (u : Launch) (c : Layout) (s : State) :
    u.test c s = true ↔ u.Guarded c s := by
  simp [test, Guarded, Layout.tableOK_iff, Frame.extendsOK_iff, Frame.ownsOK_iff, and_assoc]

def Operation.Guarded (c : Layout) (s : State) : Operation → Prop
  | .run u => u.Guarded c s
  | .fork src dst table pairs =>
    s.find dst = none ∧ ∃ v, s.find src = some v ∧ v.Split c s table pairs
  | .free req => ∃ v, s.find req = some v
  | .evict => True
  | .reset => s.live = []
  | .load v => s.live = [] ∧ s.version < v

def Operation.test (c : Layout) (s : State) : Operation → Bool
  | .run u => u.test c s
  | .fork src dst table pairs =>
    (s.find dst).isNone && (s.find src).any (fun v => v.splitOK c s table pairs)
  | .free req => (s.find req).isSome
  | .evict => true
  | .reset => s.live.isEmpty
  | .load v => s.live.isEmpty && s.version < v

theorem Operation.test_iff (c : Layout) (s : State) (op : Operation) :
    op.test c s = true ↔ op.Guarded c s := by
  cases op with
  | run u => exact u.test_iff c s
  | fork src dst table pairs =>
    simp only [test, Guarded]
    cases s.find src <;> simp [View.splitOK_iff]
  | free req => simp [test, Guarded, Option.isSome_iff_exists]
  | _ => simp [test, Guarded]

abbrev Entry.Consistent (g : Geometry) (s : State) (e : Entry) : Prop :=
  e.io = expected g s e.op ∧
  (∀ id ∈ e.io.granted, ∀ p ∈ s.pages, p.lease.block ≠ id) ∧
  e.returned.Perm (s.discarded (g.next s e)) ∧
  e.snapshot.Agrees ((g.next s e).snapshot g.page)

def Entry.Allowed (g : Geometry) (s : State) (e : Entry) : Prop :=
  e.op.Guarded g.layout s ∧ e.Consistent g s

def Entry.test (g : Geometry) (s : State) (e : Entry) : Bool :=
  e.op.test g.layout s && decide (e.Consistent g s)

theorem Entry.test_iff (g : Geometry) (s : State) (e : Entry) :
    e.test g s = true ↔ e.Allowed g s := by
  simp only [test, Allowed, Bool.and_eq_true, Operation.test_iff, decide_eq_true_eq]

end KVCache
