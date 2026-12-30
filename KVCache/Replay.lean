import KVCache.Policy

namespace KVCache

/-- The executable's first counterexample is zero-based in the full event log. -/
def scan (t : Trace) (s : State) : List Event → Option Nat
  | [] => none
  | e :: es =>
    if test t s e then (scan t (advance t.layout s e) es).map Nat.succ
    else some 0

def Trace.firstBad (t : Trace) := scan t t.initial t.events

def check (t : Trace) : Bool :=
  t.header && t.firstBad.isNone

/-- Safety for every event against the exact prefix of events preceding it.
The final state need not be quiescent. -/
def Valid (t : Trace) : Prop :=
  t.Sane ∧ ∀ pre e post, t.events = pre ++ e :: post → Allowed t (t.before pre) e

theorem scan_iff (t : Trace) (s : State) (es : List Event) :
    scan t s es = none ↔
      ∀ pre e post, es = pre ++ e :: post → Allowed t (pre.foldl (advance t.layout) s) e := by
  induction es generalizing s with
  | nil =>
    constructor
    · intro _ pre e post eq
      cases pre <;> contradiction
    · intro _
      rfl
  | cons head tail ih =>
    have step : scan t s (head :: tail) = none ↔
        Allowed t s head ∧ scan t (advance t.layout s head) tail = none := by
      by_cases hd : test t s head = true <;> simp [scan, ← test_iff, hd]
    rw [step, ih]
    constructor
    · rintro ⟨h, ht⟩ (_ | ⟨a, pre⟩) e post eq
      · simp only [List.nil_append, List.cons.injEq] at eq
        exact eq.1 ▸ h
      · simp only [List.cons_append, List.cons.injEq] at eq
        rw [← eq.1]
        exact ht pre e post eq.2
    · intro h
      exact ⟨h [] head tail rfl, fun pre e post eq =>
        h (head :: pre) e post (congrArg (head :: ·) eq)⟩

theorem check_iff (t : Trace) : check t = true ↔ Valid t := by
  simp only [check, Bool.and_eq_true, Trace.header_iff, Option.isNone_iff_eq_none,
    Trace.firstBad, scan_iff, Valid, Trace.before]

theorem sound {t : Trace} (h : check t = true) : Valid t :=
  (check_iff t).mp h

theorem complete {t : Trace} (h : Valid t) : check t = true :=
  (check_iff t).mpr h

theorem refute {t : Trace} (h : check t = false) : ¬ Valid t :=
  fun valid => Bool.false_ne_true (h.symm.trans (complete valid))

theorem Valid.frame {t : Trace} (h : Valid t) {pre post : List Event} {f : Frame}
    (eq : t.events = pre ++ .run f :: post) : f.Allowed t.layout (t.before pre) :=
  h.2 pre (.run f) post eq

theorem Valid.first_write {t : Trace} (h : Valid t) {pre post : List Event} {f : Frame}
    (eq : t.events = pre ++ .run f :: post) {b : Lease} {k : Nat}
    (entry : f.view.table[k]? = some b) (newPage : f.past ≤ k * t.layout.page) :
    (t.before pre).fetch b.block = none ∧ b.born = pre.length + 1 := by
  have owner := (h.frame eq).2.2.2.2.1 (b,k) (List.mem_zipIdx_iff_getElem?.mpr entry)
  have clock : ∀ (s : State) (events : List Event),
      (events.foldl (advance t.layout) s).clock = events.length + s.clock := by
    intro s events
    induction events generalizing s with
    | nil => simp
    | cons e es ih =>
      rw [List.foldl_cons, ih, List.length_cons]
      have plus : (advance t.layout s e).clock = s.clock + 1 := by cases e <;> rfl
      rw [plus]
      omega
  change f.Owns _ _ b k at owner
  rw [Frame.Owns, ite_eq_right (Nat.not_lt.mpr newPage)] at owner
  exact ⟨owner.1, owner.2.trans (clock t.initial pre)⟩

end KVCache
