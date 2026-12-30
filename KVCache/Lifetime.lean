import KVCache.Grants

namespace KVCache

theorem Issued.origin {pre : List Entry} {b : Lease} (h : Issued pre b) :
    ∃ k e, b.born = k + 1 ∧ pre[k]? = some e ∧ b.block ∈ e.io.granted := by
  obtain ⟨before, e, after, rfl, born, got, _⟩ := h
  exact ⟨before.length, e, born, by simp, got⟩

theorem Issued.alive {pre : List Entry} {b : Lease} (h : Issued pre b)
    {k : Nat} {e : Entry} (later : b.born ≤ k) (step : pre[k]? = some e) :
    b.block ∉ e.returned ∧ b.block ∉ e.io.granted := by
  obtain ⟨before, first, after, rfl, born, _, kept⟩ := h
  rw [List.append_cons, List.getElem?_append_right (by simp; omega)] at step
  exact kept _ (List.mem_iff_getElem?.mpr ⟨_, step⟩)

theorem Issued.no_newer {pre : List Entry} {x y : Lease} (h : Issued pre x)
    (other : Issued pre y) (same : x.block = y.block) : y.born ≤ x.born := by
  obtain ⟨k, e, epoch, step, granted⟩ := other.origin
  apply Classical.byContradiction
  intro late
  exact (h.alive (by omega) step).2 (same.symm ▸ granted)

/-- Distinct requests using the same address at a cut cannot both hold
unreturned grants with different generation numbers. -/
theorem Issued.unique {pre : List Entry} {x y : Lease} (h : Issued pre x)
    (other : Issued pre y) (same : x.block = y.block) : x = y := by
  have born := Nat.le_antisymm (other.no_newer h same.symm) (h.no_newer other same)
  cases x
  cases y
  exact Lease.mk.injEq _ _ _ _ |>.mpr ⟨same, born⟩

namespace Audit.Safe
variable {a : Audit} {pre post : List Entry} {e : Entry} {u : Launch}
  {i : Nat} {b : Lease}

/-- For any queued prefix hit, every previous physical return of the
same number strictly predates the grant on the submitted ticket. -/
theorem after_return (h : a.Safe) (cut : a.steps = pre ++ e :: post) (run : e.op = .run u)
    (ticket : e.io.ticket[i]? = some b) (hit : i * a.geometry.page < u.past)
    {k : Nat} {prior : Entry} (found : pre[k]? = some prior) (freed : b.block ∈ prior.returned) :
    k + 1 < b.born := by
  have issued := (h.ticket cut run ticket hit).1
  by_cases late : b.born ≤ k
  · exact False.elim ((issued.alive late found).1 freed)
  obtain ⟨j, grant, born, atGrant, got⟩ := issued.origin
  apply Classical.byContradiction
  intro stale
  have eq : j = k := by omega
  subst j
  rw [found] at atGrant
  cases Option.some.inj atGrant
  have step : a.steps[k]? = some prior := by
    rw [cut, List.getElem?_append_left (List.getElem?_eq_some_iff.mp found).choose]
    exact found
  have valid := h.atIndex step
  have removed := (List.mem_filter.mp (valid.2.2.2.1.mem_iff.mp freed)).1
  obtain ⟨p, present, address⟩ := List.mem_map.mp removed
  exact valid.2.2.1 _ got p present address

/-- When another live request refers to the same prefix block, the
consumer can only take the whole page. Partial tails must be private. -/
theorem shared_whole (h : a.Safe) (cut : a.steps = pre ++ e :: post) (run : e.op = .run u)
    (ticket : e.io.ticket[i]? = some b) (hit : i * a.geometry.page < u.past)
    {v : View} (other : v ∈ (a.before pre).except u.request) (owner : v.uses b.block = true) :
    (i + 1) * a.geometry.page ≤ u.past := by
  have ok := h.atStep _ _ _ cut
  have guard := ok.1
  rw [run] at guard
  rw [ok.2.1, run] at ticket
  have allowed : u.Guarded a.geometry.layout (a.before pre) := guard
  have owns := allowed.2.2.2.2 (b, i) (List.mem_zipIdx_iff_getElem?.mpr ticket)
  have old : i * a.geometry.layout.page < u.erased.past := hit
  rw [Frame.Owns, ite_eq_left old] at owns
  exact owns.2.resolve_right fun single => Bool.false_ne_true ((single _ other).symm.trans owner)

end Audit.Safe
end KVCache
