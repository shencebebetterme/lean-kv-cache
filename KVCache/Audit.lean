import KVCache.Device

namespace KVCache

def auditScan (g : Geometry) (s : State) : List Entry → Option Nat
  | [] => none
  | e :: es => if e.test g s then (auditScan g (g.next s e) es).map Nat.succ else some 0

theorem auditScan_iff (g : Geometry) (s : State) (es : List Entry) :
    auditScan g s es = none ↔
      ∀ pre e post, es = pre ++ e :: post → e.Allowed g (pre.foldl g.next s) := by
  induction es generalizing s with
  | nil =>
    constructor
    · intro _ pre e post eq
      cases pre <;> contradiction
    · intro _
      rfl
  | cons head tail ih =>
    have step : auditScan g s (head :: tail) = none ↔
        head.Allowed g s ∧ auditScan g (g.next s head) tail = none := by
      by_cases hd : head.test g s = true <;> simp [auditScan, ← Entry.test_iff, hd]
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

namespace Audit

def firstBad (a : Audit) := auditScan a.geometry a.start a.steps

def check (a : Audit) : Bool :=
  0 < a.geometry.page && 0 < a.geometry.layers && 0 < a.geometry.count &&
  a.steps.any (fun e => match e.op with | .run _ => true | _ => false) && a.firstBad.isNone

/-- A model-independent safety policy for a physical cache window. -/
structure Safe (a : Audit) : Prop where
  page : 0 < a.geometry.page
  layers : 0 < a.geometry.layers
  blocks : 0 < a.geometry.count
  used : ∃ e ∈ a.steps, ∃ u, e.op = .run u
  atStep : ∀ pre e post, a.steps = pre ++ e :: post → e.Allowed a.geometry (a.before pre)

theorem check_iff (a : Audit) : a.check = true ↔ a.Safe := by
  have found : a.steps.any (fun e => match e.op with | .run _ => true | _ => false) = true ↔
      ∃ e ∈ a.steps, ∃ u, e.op = .run u := by
    rw [List.any_eq_true]
    constructor
    · rintro ⟨e, mem, f⟩
      refine ⟨e, mem, ?_⟩
      cases eq : e.op <;> first | exact ⟨_, rfl⟩ | simp [eq] at f
    · rintro ⟨e, mem, u, eq⟩
      exact ⟨e, mem, by simp [eq]⟩
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, found, Option.isNone_iff_eq_none,
    firstBad, auditScan_iff]
  exact ⟨fun ⟨⟨⟨⟨hp, hl⟩, hb⟩, hu⟩, h⟩ => ⟨hp, hl, hb, hu, h⟩,
    fun h => ⟨⟨⟨⟨h.page, h.layers⟩, h.blocks⟩, h.used⟩, h.atStep⟩⟩

theorem sound {a : Audit} (h : a.check = true) : a.Safe := (check_iff a).mp h

theorem refute {a : Audit} (h : a.check = false) : ¬ a.Safe :=
  fun safe => Bool.false_ne_true (h.symm.trans ((check_iff a).mpr safe))

theorem Safe.atIndex {a : Audit} (h : a.Safe) {i : Nat} {e : Entry}
    (found : a.steps[i]? = some e) :
    e.Allowed a.geometry (a.before (a.steps.take i)) := by
  apply h.atStep _ _ (a.steps.drop (i+1))
  obtain ⟨lt, eq⟩ := List.getElem?_eq_some_iff.mp found
  have split := List.take_append_drop i a.steps
  rw [List.drop_eq_getElem_cons lt, eq] at split
  exact split.symm

abbrev Linked (a : Audit) (t : Trace) : Prop :=
  a.geometry = t.layout.geometry ∧ a.initial = t.initial.version ∧
  a.steps.map Entry.op = t.events.map Event.operation

end Audit

/-- Full dataflow correctness, actual allocator and storage observables, and
exact agreement on every ordered transition, including generation stamps. -/
def Isolated (t : Trace) (a : Audit) : Prop := Valid t ∧ a.Safe ∧ a.Linked t

def checkExternal (t : Trace) (a : Audit) : Bool :=
  check t && a.check && decide (a.Linked t)

theorem external_iff (t : Trace) (a : Audit) :
    checkExternal t a = true ↔ Isolated t a := by
  simp only [checkExternal, Isolated, Bool.and_eq_true, check_iff, Audit.check_iff,
    decide_eq_true_eq, and_assoc]

theorem external_sound {t : Trace} {a : Audit} (h : checkExternal t a = true) :
    Isolated t a := (external_iff t a).mp h

theorem external_complete {t : Trace} {a : Audit} (h : Isolated t a) :
    checkExternal t a = true := (external_iff t a).mpr h

theorem external_refute {t : Trace} {a : Audit} (h : checkExternal t a = false) :
    ¬ Isolated t a := fun safe => Bool.false_ne_true (h.symm.trans (external_complete safe))

end KVCache
