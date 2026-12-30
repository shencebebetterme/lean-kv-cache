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
