import KVCache.Model

/-!
The checker inspects chronological events. The specification quantifies over
arbitrary cuts of the original trace, entries of a block table, and KV rows.
-/
namespace KVCache

def Trace.versions (t : Trace) := t.releases.map Release.version

def Trace.Sane (t : Trace) : Prop :=
  0 < t.layout.page ∧ 0 < t.layout.layers ∧ 0 < t.layout.channels ∧
  0 < t.layout.count ∧ t.versions.Nodup ∧ t.releases ≠ [] ∧
  0 < t.layout.projectionRows ∧ 0 < t.layout.projectionCols ∧ 0 < t.layout.vocabSize ∧
  (∀ r ∈ t.releases, r.gate.length = t.layout.projectionRows * t.layout.projectionCols ∧
     r.gate.length = r.up.length ∧ (∀ x ∈ r.gate, x < 65536) ∧ ∀ x ∈ r.up, x < 65536) ∧
  ∃ f, Event.run f ∈ t.events

def Trace.header (t : Trace) : Bool :=
  0 < t.layout.page && 0 < t.layout.layers && 0 < t.layout.channels &&
  0 < t.layout.count && decide t.versions.Nodup && !t.releases.isEmpty &&
  0 < t.layout.projectionRows && 0 < t.layout.projectionCols && 0 < t.layout.vocabSize &&
  t.releases.all (fun r => r.gate.length == t.layout.projectionRows * t.layout.projectionCols &&
     r.gate.length == r.up.length && (r.gate ++ r.up).all (· < 65536)) &&
  t.events.any (fun | .run _ => true | _ => false)

theorem Trace.header_iff (t : Trace) : t.header = true ↔ t.Sane := by
  have found : t.events.any (fun | .run _ => true | _ => false) = true ↔
      ∃ f, Event.run f ∈ t.events := by
    rw [List.any_eq_true]
    constructor
    · rintro ⟨e, he, h⟩
      cases e <;> first | contradiction | exact ⟨_, he⟩
    · rintro ⟨f, hf⟩
      exact ⟨.run f, hf, rfl⟩
  simp [header, Sane, found, and_assoc]

def Layout.Table (c : Layout) (table : List Lease) (n : Nat) : Prop :=
  table.length = c.blocks n ∧ (table.map Lease.block).Nodup ∧
  ∀ b ∈ table, c.inside b.block

def Layout.tableOK (c : Layout) (table : List Lease) (n : Nat) : Bool :=
  table.length == c.blocks n && decide (table.map Lease.block).Nodup &&
  table.all (fun b => c.first ≤ b.block && b.block < c.first + c.count)

theorem Layout.tableOK_iff (c : Layout) (l : List Lease) (n : Nat) :
    c.tableOK l n = true ↔ c.Table l n := by
  simp [tableOK, Table, inside, and_assoc]

/-- A resumed active request extends precisely its old sequence and table.
New requests may skip prefill only on a page boundary. -/
def Frame.Extends (f : Frame) (c : Layout) (s : State) : Prop :=
  match s.find f.view.request with
  | none => f.past % c.page = 0
  | some prior =>
    prior.version = f.view.version ∧ prior.adapter = f.view.adapter ∧
    prior.tokens.length = f.past ∧ prior.tokens = f.view.tokens.take f.past ∧
    prior.table = f.view.table.take (c.blocks f.past) ∧ prior.values = f.view.values.take f.past

def Frame.extendsOK (f : Frame) (c : Layout) (s : State) : Bool :=
  match s.find f.view.request with
  | none => f.past % c.page == 0
  | some prior =>
    prior.version == f.view.version && prior.adapter == f.view.adapter &&
    prior.tokens.length == f.past && prior.tokens == f.view.tokens.take f.past &&
    prior.table == f.view.table.take (c.blocks f.past) && prior.values == f.view.values.take f.past

theorem Frame.extendsOK_iff (f : Frame) (c : Layout) (s : State) :
    f.extendsOK c s = true ↔ f.Extends c s := by
  unfold extendsOK Extends
  cases s.find f.view.request <;> simp [and_assoc]

/-- The old part is present under this physical allocation and full prefix.
A partial append cannot touch another request's page. Fresh pages are vacant. -/
def Frame.Owns (f : Frame) (c : Layout) (s : State) (b : Lease) (k : Nat) : Prop :=
  if k * c.page < f.past then
    s.fetch b.block = some ⟨b, f.view.slice c k f.past⟩ ∧
    ((k + 1) * c.page ≤ f.past ∨ ∀ v ∈ s.except f.view.request, v.uses b.block = false)
  else s.fetch b.block = none ∧ b.born = s.clock

def Frame.ownsOK (f : Frame) (c : Layout) (s : State) (b : Lease) (k : Nat) : Bool :=
  if k * c.page < f.past then
    s.fetch b.block == some ⟨b, f.view.slice c k f.past⟩ &&
      ((k + 1) * c.page ≤ f.past || (s.except f.view.request).all (fun v => !v.uses b.block))
  else (s.fetch b.block).isNone && b.born == s.clock

theorem Frame.ownsOK_iff (f : Frame) (c : Layout) (s : State) (b : Lease) (k : Nat) :
    f.ownsOK c s b k = true ↔ f.Owns c s b k := by
  unfold ownsOK Owns
  split <;> simp

/-- A projection's two dimensions are distinct from the K/V channel count.
The shape check rules out a reinterpretation of the same flattened words. -/
def Layout.Sized (c : Layout) (m : List (List Nat)) : Prop :=
  m.length = c.projectionRows ∧ ∀ row ∈ m, row.length = c.projectionCols

def Layout.sized (c : Layout) (m : List (List Nat)) : Bool :=
  m.length == c.projectionRows && m.all (fun row => row.length == c.projectionCols)

theorem Layout.sized_iff (c : Layout) (m : List (List Nat)) :
    c.sized m = true ↔ c.Sized m := by
  simp [sized, Sized]

def Frame.Measured (f : Frame) (c : Layout) : Prop :=
  c.Sized f.gate ∧ c.Sized f.up ∧
  (∀ tok ∈ f.view.tokens, tok < c.vocabSize) ∧
  f.logits.length = c.vocabSize ∧ f.logits = f.reference

def Frame.measured (f : Frame) (c : Layout) : Bool :=
  c.sized f.gate && c.sized f.up &&
  f.view.tokens.all (· < c.vocabSize) &&
  f.logits.length == c.vocabSize && f.logits == f.reference

theorem Frame.measured_iff (f : Frame) (c : Layout) :
    f.measured c = true ↔ f.Measured c := by
  simp [measured, Measured, Layout.sized_iff, and_assoc]

def Frame.Allowed (f : Frame) (c : Layout) (s : State) : Prop :=
  f.view.version = s.version ∧ f.past < f.view.tokens.length ∧
  c.Table f.view.table f.view.tokens.length ∧
  f.Extends c s ∧
  (∀ p ∈ f.view.table.zipIdx, f.Owns c s p.1 p.2) ∧
  f.reads = c.addresses f.view.table f.view.tokens.length ∧
  f.writes = f.reads.drop f.past ∧
  f.view.values.length = f.view.tokens.length ∧
  (∀ row ∈ f.view.values, row.length = c.layers * 2 * c.channels) ∧
  f.fresh = f.view.values.drop f.past ∧
  f.Measured c

def Frame.test (f : Frame) (c : Layout) (s : State) : Bool :=
  f.view.version == s.version && f.past < f.view.tokens.length &&
  c.tableOK f.view.table f.view.tokens.length &&
  f.extendsOK c s &&
  f.view.table.zipIdx.all (fun p => f.ownsOK c s p.1 p.2) &&
  f.reads == c.addresses f.view.table f.view.tokens.length &&
  f.writes == f.reads.drop f.past &&
  f.view.values.length == f.view.tokens.length &&
  f.view.values.all (fun row => row.length == c.layers * 2 * c.channels) &&
  f.fresh == f.view.values.drop f.past &&
  f.measured c

theorem Frame.test_iff (f : Frame) (c : Layout) (s : State) :
    f.test c s = true ↔ f.Allowed c s := by
  simp [test, Allowed, Layout.tableOK_iff, extendsOK_iff, ownsOK_iff, measured_iff, and_assoc]

/-- The parent and child physically share complete pages. A partial page
is copied to a vacated block before the requests can diverge. -/
def View.Split (v : View) (c : Layout) (s : State) (table : List Lease)
    (copies : List (Nat × Nat)) : Prop :=
  let n := v.tokens.length / c.page
  c.Table table v.tokens.length ∧
  table.take n = v.table.take n ∧
  (∀ b ∈ table.drop n, s.fetch b.block = none ∧ b.born = s.clock) ∧
  copies = ((v.table.drop n).map Lease.block).zip ((table.drop n).map Lease.block)

def View.splitOK (v : View) (c : Layout) (s : State) (table : List Lease)
    (copies : List (Nat × Nat)) : Bool :=
  let n := v.tokens.length / c.page
  c.tableOK table v.tokens.length &&
  table.take n == v.table.take n &&
  (table.drop n).all (fun b => (s.fetch b.block).isNone && b.born == s.clock) &&
  copies == ((v.table.drop n).map Lease.block).zip ((table.drop n).map Lease.block)

theorem View.splitOK_iff (v : View) (c : Layout) (s : State) (table : List Lease)
    (copies : List (Nat × Nat)) :
    v.splitOK c s table copies = true ↔ v.Split c s table copies := by
  simp [splitOK, Split, Layout.tableOK_iff, and_assoc]

def Allowed (t : Trace) (s : State) : Event → Prop
  | .run f => f.Allowed t.layout s ∧ f.release ∈ t.releases
  | .fork src dst table copies =>
    s.find dst = none ∧ ∃ v, s.find src = some v ∧ v.Split t.layout s table copies
  | .free req => ∃ v, s.find req = some v
  | .evict => True
  | .reset => s.live = []
  | .load version => s.live = [] ∧ s.version < version ∧ version ∈ t.versions

def test (t : Trace) (s : State) : Event → Bool
  | .run f => f.test t.layout s && t.releases.contains f.release
  | .fork src dst table copies =>
    (s.find dst).isNone && (s.find src).any (fun v => v.splitOK t.layout s table copies)
  | .free req => (s.find req).isSome
  | .evict => true
  | .reset => s.live.isEmpty
  | .load version => s.live.isEmpty && s.version < version && t.versions.contains version

theorem test_iff (t : Trace) (s : State) (e : Event) :
    test t s e = true ↔ Allowed t s e := by
  cases e with
  | run f => simp [test, Allowed, Frame.test_iff]
  | fork src dst table copies =>
    simp only [test, Allowed]
    cases s.find src <;> simp [View.splitOK_iff]
  | free req => simp [test, Allowed, Option.isSome_iff_exists]
  | _ => simp [test, Allowed, and_assoc]

end KVCache
