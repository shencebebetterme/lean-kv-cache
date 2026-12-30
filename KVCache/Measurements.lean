import KVCache.Provenance

namespace KVCache

/-- Greedy tie-breaking uses the earliest vocabulary index. -/
def greedy (xs : List Int) : Option Nat :=
  match xs.zipIdx with
  | [] => none
  | first :: rest =>
    some (rest.foldl (fun best x => if best.1 < x.1 then x else best) first).2

structure Counts where
  frames : Nat
  reads : Nat
  writes : Nat
  reused : Nat
  logits : Nat
  logitChanges : Nat
  greedyChanges : Nat
  deriving DecidableEq, Repr

def Trace.frames (t : Trace) : List Frame :=
  t.events.filterMap (fun | .run f => some f | _ => none)

/-- These are observations, including on a rejected trace. Counts use all
events, even those after the first failure. Logit vectors supplied by the
wire format have equal lengths. -/
def Trace.counts (t : Trace) : Counts :=
  let fs := t.frames
  ⟨fs.length,
   (fs.map (·.reads.length)).sum,
   (fs.map (·.writes.length)).sum,
   (fs.map Frame.past).sum,
   (fs.map (·.logits.length)).sum,
   (fs.map fun f => ((f.logits.zip f.reference).filter (fun p => p.1 != p.2)).length).sum,
   (fs.filter fun f => greedy f.logits != greedy f.reference).length⟩

inductive Projection where
  | gate
  | up
  deriving DecidableEq, Repr

def Release.words (r : Release) (p : Projection) : List Nat :=
  match p with
  | .gate => r.gate
  | .up => r.up

structure Readback where
  request : Nat
  version : Nat
  installed : Nat
  observed : Nat
  deriving DecidableEq, Repr

/-- Compare a single row-major BF16 word at installation and at forward
entry. Reject out-of-range coordinates instead of wrapping to another row. -/
def Trace.parameter (t : Trace) (i : Nat) (p : Projection) (row col : Nat) :
    Option Readback := do
  let .run f ← t.events[i]? | none
  let r ← t.releases.find? (fun r => r.version == f.view.version)
  if row < t.layout.projectionRows ∧ col < t.layout.projectionCols then
    let j := row * t.layout.projectionCols + col
    let installed ← (r.words p)[j]?
    let observed ← (f.release.words p)[j]?
    return ⟨f.view.request, f.view.version, installed, observed⟩
  else none

/-- A mismatched readback is sufficient to refute validity, even on a cold
run with no reused pages and a matching complete vocabulary vector. -/
theorem Valid.integrity {t : Trace} (h : Valid t) {i row col : Nat}
    {p : Projection} {x : Readback} (obs : t.parameter i p row col = some x) :
    x.installed = x.observed := by
  have get : ∃ f, t.events[i]? = some (.run f) := by
    cases event : t.events[i]? with
    | none => simp [Trace.parameter, event] at obs
    | some e =>
      cases e with
      | run f => exact ⟨f, rfl⟩
      | _ => simp [Trace.parameter, event] at obs
  obtain ⟨f, event⟩ := get
  have mem : Event.run f ∈ t.events := List.mem_iff_getElem?.mpr ⟨i, event⟩
  obtain ⟨_, _, cut⟩ := List.mem_iff_append.mp mem
  cases found : t.releases.find? (fun r => r.version == f.view.version) with
  | none => simp [Trace.parameter, event, found] at obs
  | some r =>
    have matchTag := List.find?_some found
    have same : r = f.release := h.release_eq (List.mem_of_find?_eq_some found)
      (h.forward cut) (beq_iff_eq.mp matchTag)
    subst r
    by_cases inside : row < t.layout.projectionRows ∧ col < t.layout.projectionCols
    · cases word : (f.release.words p)[row * t.layout.projectionCols + col]? with
      | none => simp [Trace.parameter, event, found, inside, word] at obs
      | some n =>
        simp [Trace.parameter, event, found, inside, word] at obs
        rw [← obs]
    · simp [Trace.parameter, event, inside] at obs

structure Exposure where
  request : Nat
  block : Nat
  born : Nat
  stored : Nat
  requested : Nat
  deriving DecidableEq, Repr

/-- Recover both version numbers directly from a reused page and its consumer.
The argument k is a logical block number in the request. -/
def Trace.exposure (t : Trace) (i k : Nat) : Option Exposure := do
  let .run f ← t.events[i]? | none
  if k * t.layout.page < f.past then
    let b ← f.view.table[k]?
    let p ← (t.before (t.events.take i)).fetch b.block
    return ⟨f.view.request, b.block, p.lease.born, p.content.version, f.view.version⟩
  else none

/-- A concrete cross-version exposure refutes the general specification by
itself, independently of the logit comparison and of the executable verdict. -/
theorem Valid.isolation {t : Trace} (h : Valid t) {i k : Nat} {x : Exposure}
    (obs : t.exposure i k = some x) : x.stored = x.requested := by
  have get : ∃ f, t.events[i]? = some (.run f) := by
    cases event : t.events[i]? with
    | none => simp [Trace.exposure, event] at obs
    | some e =>
      cases e with
      | run f => exact ⟨f, rfl⟩
      | _ => simp [Trace.exposure, event] at obs
  rcases get with ⟨f, event⟩
  have cut : t.events = t.events.take i ++ Event.run f :: t.events.drop (i+1) := by
    rcases List.getElem?_eq_some_iff.mp event with ⟨hi, frame⟩
    have parts := List.take_append_drop i t.events
    rw [List.drop_eq_getElem_cons hi, frame] at parts
    exact parts.symm
  by_cases hit : k * t.layout.page < f.past
  · cases entry : f.view.table[k]? with
    | none => simp [Trace.exposure, event, hit, entry] at obs
    | some b =>
      have present := (h.frame cut).resident entry hit
      simp [Trace.exposure, event, hit, entry, present, View.slice] at obs
      rw [← obs]
  · simp [Trace.exposure, event, hit] at obs

end KVCache
