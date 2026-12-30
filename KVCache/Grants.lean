import KVCache.Audit

/-! Allocation provenance follows the observed calls to the block pool.
A matching block number after a reset is insufficient evidence of identity. -/
namespace KVCache

/-- The exact generation was granted and survived without a return or
a second grant of the same address. The first transaction has generation 1. -/
def Issued (pre : List Entry) (b : Lease) : Prop :=
  ∃ before e after, pre = before ++ e :: after ∧
    b.born = before.length + 1 ∧ b.block ∈ e.io.granted ∧
    ∀ later ∈ after, b.block ∉ later.returned ∧ b.block ∉ later.io.granted

private theorem in_grant {c : Layout} {u : Launch} {s : State} {i : Nat} {b : Lease}
    (positive : 0 < c.page) (allowed : u.Guarded c s)
    (entry : u.table[i]? = some b) (newBlock : u.past ≤ i * c.page) :
    b.block ∈ (u.table.drop (c.blocks u.past)).map Lease.block ∧ b.born = s.clock := by
  have valid : u.erased.Owns c s b i :=
    allowed.2.2.2.2 (b, i) (List.mem_zipIdx_iff_getElem?.mpr entry)
  have after : u.erased.past ≤ i * c.page := newBlock
  rw [Frame.Owns, ite_eq_right (Nat.not_lt.mpr after)] at valid
  have le : c.blocks u.past ≤ i := by
    apply Nat.le_of_lt_succ
    rw [Layout.blocks, Nat.div_lt_iff_lt_mul positive, Nat.succ_mul]
    omega
  refine ⟨List.mem_map.mpr ⟨b, List.mem_iff_getElem?.mpr ⟨i - c.blocks u.past, ?_⟩, rfl⟩, valid.2⟩
  rw [List.getElem?_drop, Nat.add_sub_of_le le]
  exact entry

theorem Launch.Guarded.resident {c : Layout} {u : Launch} {s : State} {i : Nat} {b : Lease}
    (allowed : u.Guarded c s) (entry : u.table[i]? = some b) (old : i * c.page < u.past) :
    s.fetch b.block = some ⟨b, u.erased.view.slice c i u.past⟩ := by
  have valid : u.erased.Owns c s b i :=
    allowed.2.2.2.2 (b, i) (List.mem_zipIdx_iff_getElem?.mpr entry)
  have prior : i * c.page < u.erased.past := old
  rw [Frame.Owns, ite_eq_left prior] at valid
  exact valid.1

private theorem step_origin {g : Geometry} {s : State} {e : Entry} {q : Page}
    (positive : 0 < g.page) (allowed : e.Allowed g s) (page : q ∈ (g.next s e).pages) :
    (∃ old ∈ s.pages, old.lease = q.lease) ∨
    (q.lease.block ∈ e.io.granted ∧ q.lease.born = s.clock) := by
  have guard := allowed.1
  rw [allowed.2.1]
  unfold Geometry.next at page
  cases op : e.op <;> rw [op] at page guard
  case run u =>
    rcases List.mem_append.mp page with installed | kept
    · rcases List.mem_map.mp installed with ⟨⟨b, k⟩, chosen, rfl⟩
      have atK : u.table[k]? = some b :=
        List.mem_zipIdx_iff_getElem?.mp (List.mem_filter.mp chosen).1
      have ok : u.Guarded g.layout s := guard
      by_cases old : k * g.layout.page < u.past
      · exact .inl ⟨_, State.fetch_mem (ok.resident atK old), rfl⟩
      · exact .inr (in_grant positive ok atK (Nat.le_of_not_lt old))
    · exact .inl ⟨q, (List.mem_filter.mp kept).1, rfl⟩
  case fork src dst table pairs =>
    rcases List.mem_append.mp page with installed | kept
    · rcases List.mem_filterMap.mp installed with ⟨⟨left, right⟩, present, eq⟩
      cases existsPage : s.fetch left with
      | none => simp [existsPage] at eq
      | some p =>
        simp [existsPage] at eq
        subst q
        exact .inr ⟨List.mem_map.mpr ⟨(left, right), present, rfl⟩, rfl⟩
    · exact .inl ⟨q, (List.mem_filter.mp kept).1, rfl⟩
  case free | evict => exact .inl ⟨q, (List.mem_filter.mp page).1, rfl⟩
  case reset => contradiction
  case load => exact .inl ⟨q, page, rfl⟩

private theorem retained {g : Geometry} {s : State} {e : Entry} {p : Page}
    (allowed : e.Allowed g s) (mem : p ∈ (g.next s e).pages) :
    p.lease.block ∉ e.returned := by
  intro bad
  have discarded := allowed.2.2.2.1.mem_iff.mp bad
  have keep : (g.next s e).pages.any (·.lease.block == p.lease.block) = true :=
    List.any_eq_true.mpr ⟨p, mem, by simp⟩
  have drop := (List.mem_filter.mp discarded).2
  simp [keep] at drop

/-- Every resident instance has a matching physical grant, including
private fork copies, without any intervening return or reassignment. -/
theorem Audit.Safe.resident {a : Audit} (safe : a.Safe) {pre post : List Entry}
    (cut : a.steps = pre ++ post) {p : Page} (page : p ∈ (a.before pre).pages) :
    Issued pre p.lease := by
  let Inv := fun (past : List Entry) =>
    (a.before past).clock = past.length + 1 ∧ ∀ q ∈ (a.before past).pages, Issued past q.lease
  have step : ∀ past e tail, a.steps = past ++ e :: tail → Inv past → Inv (past ++ [e]) := by
    intro past e tail eq ih
    have ok := safe.atStep past e tail eq
    have walk : a.before (past ++ [e]) = a.geometry.next (a.before past) e := by
      simp [Audit.before]
    unfold Inv
    rw [walk]
    constructor
    · have shift : (a.geometry.next (a.before past) e).clock = (a.before past).clock + 1 := by
        unfold Geometry.next
        cases e.op.erased <;> rfl
      simp [shift, ih.1]
    · intro q present
      rcases step_origin safe.page ok present with ⟨r, mem, same⟩ | ⟨grant, born⟩
      · have keep := retained ok present
        have noNew : q.lease.block ∉ e.io.granted := fun granted =>
          ok.2.2.1 q.lease.block granted r mem (congrArg Lease.block same)
        have prior := ih.2 r mem
        rw [same] at prior
        obtain ⟨first, issued, rest, parts, age, got, untilNow⟩ := prior
        refine ⟨first, issued, rest ++ [e], by simp [parts], age, got, ?_⟩
        intro x hx
        rcases List.mem_append.mp hx with old | last
        · exact untilNow _ old
        · rw [List.mem_singleton.mp last]
          exact ⟨keep, noNew⟩
      · exact ⟨past, e, [], rfl, born.trans ih.1, grant, by simp⟩
  have walk : ∀ (left rest : List Entry), a.steps = left ++ rest ++ post →
      Inv left → Inv (left ++ rest) := by
    intro left rest
    induction rest generalizing left with
    | nil => simp
    | cons e rest ih =>
      intro eq before
      have next := step left e (rest ++ post) (by simpa using eq) before
      simpa using ih (left ++ [e]) (by simpa using eq) next
  exact (walk [] pre cut ⟨rfl, by simp [Audit.before, Audit.start]⟩).2 p page

/-- For any read from an existing page, the submitted ticket must
identify the unreturned grant in the observed prefix. -/
theorem Audit.Safe.ticket {a : Audit} (safe : a.Safe) {pre post : List Entry}
    {e : Entry} {u : Launch} (cut : a.steps = pre ++ e :: post) (run : e.op = .run u)
    {i : Nat} {b : Lease} (ticket : e.io.ticket[i]? = some b) (hit : i * a.geometry.page < u.past) :
    Issued pre b ∧ (a.before pre).fetch b.block =
      some ⟨b, u.erased.view.slice a.geometry.layout i u.past⟩ := by
  have ok := safe.atStep pre e post cut
  have guard := ok.1
  rw [run] at guard
  rw [ok.2.1, run] at ticket
  have found := Launch.Guarded.resident guard ticket hit
  exact ⟨safe.resident cut (State.fetch_mem found), found⟩

/-- The ticket is also pinned to *each current* allocation even on a
later use of the exact same physical number. -/
theorem Audit.Safe.submitted {a : Audit} (safe : a.Safe) {n : Nat} {e : Entry} {u : Launch}
    (found : a.steps[n]? = some e) (run : e.op = .run u) :
    e.io.ticket = u.table ∧ e.io.lanes = a.geometry.layout.lanes u := by
  rw [(safe.atIndex found).2.1, run]
  exact ⟨rfl, rfl⟩

end KVCache
