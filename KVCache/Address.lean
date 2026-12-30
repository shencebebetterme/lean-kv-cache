import KVCache.Provenance

namespace KVCache

private theorem radix {base x y a b : Nat} (ha : a < base) (hb : b < base)
    (eq : x * base + a = y * base + b) : x = y ∧ a = b := by
  have divide (m n : Nat) (hn : n < base) : (m * base + n) / base = m :=
    Nat.div_eq_of_lt_le (Nat.le_add_right _ _) (by rw [Nat.add_mul, Nat.one_mul]; omega)
  have xy := congrArg (· / base) eq
  rw [divide x a ha, divide y b hb] at xy
  subst y
  exact ⟨rfl, Nat.add_left_cancel eq⟩

private theorem split_lane (c : Layout) (b i lane : Nat) :
    b * c.stride + i % c.page + lane * c.page =
    (b * (c.layers * 2) + lane) * c.page + i % c.page := by
  rw [Layout.stride, Nat.add_mul, Nat.mul_assoc b (c.layers * 2)]
  omega

/-- Lane 2l is the K region at layer l and lane 2l+1 the V region.
Two in-bounds addresses in a single table can coincide only if both their
logical token positions and their layer/side lanes coincide. -/
theorem Layout.Table.no_alias {c : Layout} {table : List Lease} {n i j a b : Nat}
    (h : c.Table table n) (hp : 0 < c.page)
    (hi : i < n) (hj : j < n) (ha : a < c.layers * 2) (hb : b < c.layers * 2)
    (eq : c.slot table i + a * c.page = c.slot table j + b * c.page) :
    i = j ∧ a = b := by
  have bound (x : Nat) (lt : x < n) : x / c.page < table.length := by
    rw [h.1]
    exact c.has_block hp lt
  unfold slot at eq
  rw [split_lane, split_lane] at eq
  have digits := radix (Nat.mod_lt i hp) (Nat.mod_lt j hp) eq
  have axes := radix ha hb digits.1
  have ib := bound i hi
  have jb := bound j hj
  have blocks := axes.1
  simp only [List.getElem?_eq_getElem ib, List.getElem?_eq_getElem jb,
    Option.getD_some] at blocks
  have pos : i / c.page = j / c.page :=
    h.2.1.eq_of_getElem_eq (by simpa using ib) (by simpa using jb) (by simpa using blocks)
  have same := Nat.div_add_mod i c.page
  rw [pos, digits.2, Nat.div_add_mod] at same
  exact ⟨same.symm, axes.2⟩

theorem Frame.Allowed.slot {f : Frame} {c : Layout} {s : State}
    (h : f.Allowed c s) {i : Nat} (hi : i < f.view.tokens.length) :
    f.reads[i]? = some (c.slot f.view.table i) := by
  rw [h.2.2.2.2.2.1, Layout.addresses, List.getElem?_map, List.getElem?_range hi]
  rfl

theorem Frame.Allowed.store {f : Frame} {c : Layout} {s : State}
    (h : f.Allowed c s) {j : Nat} (hj : f.past + j < f.view.tokens.length) :
    f.writes[j]? = some (c.slot f.view.table (f.past + j)) := by
  rw [h.2.2.2.2.2.2.1, List.getElem?_drop]
  exact h.slot hj

/-- An actual recorded write in any lane cannot collide with a read from
the immutable history in any lane, even across layers. -/
theorem Valid.history_disjoint {t : Trace} (h : Valid t)
    {pre post : List Event} {f : Frame}
    (eq : t.events = pre ++ .run f :: post) {i j a b addr dst : Nat}
    (hi : i < f.past) (hj : f.past + j < f.view.tokens.length)
    (ha : a < t.layout.layers * 2) (hb : b < t.layout.layers * 2)
    (read : f.reads[i]? = some addr) (write : f.writes[j]? = some dst) :
    addr + a * t.layout.page ≠ dst + b * t.layout.page := by
  have step := h.frame eq
  have ir := Nat.lt_trans hi step.2.1
  rw [step.slot ir, Option.some.injEq] at read
  rw [step.store hj, Option.some.injEq] at write
  subst addr dst
  intro overlap
  have same := (step.2.2.1.no_alias h.1.1 ir hj ha hb overlap).1
  omega

end KVCache
