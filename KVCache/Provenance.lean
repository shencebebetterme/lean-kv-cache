import KVCache.Replay

/-!
A resident page can be traced to an actual write, through any number of
forks. This excludes stale reads independently of tensor/logit equality.
-/
namespace KVCache

theorem Layout.has_block (c : Layout) {n i : Nat} (hp : 0 < c.page) (hi : i < n) :
    i / c.page < c.blocks n := by
  unfold blocks
  rw [show n + c.page - 1 = n - 1 + c.page by omega, Nat.add_div_right _ hp]
  exact Nat.lt_succ_of_le (Nat.div_le_div_right (by omega))

theorem State.fetch_mem {s : State} {b : Nat} {p : Page}
    (h : s.fetch b = some p) : p ∈ s.pages :=
  List.mem_of_find?_eq_some h

private theorem step_source (c : Layout) (s : State) (e : Event) {p : Page}
    (h : p ∈ (advance c s e).pages) :
    (∃ q ∈ s.pages, q.content = p.content) ∨
    (∃ f, e = .run f ∧ ∃ q ∈ f.written c, q.content = p.content) := by
  cases e with
  | run f =>
    rcases List.mem_append.mp h with fresh | old
    · exact .inr ⟨f, rfl, p, fresh, rfl⟩
    · exact .inl ⟨p, (List.mem_filter.mp old).1, rfl⟩
  | fork src dst table copies =>
    rcases List.mem_append.mp h with fresh | old
    · rcases List.mem_filterMap.mp fresh with ⟨⟨a,b⟩, _, hp⟩
      cases eq : s.fetch a with
      | none => simp [eq] at hp
      | some q =>
        simp [eq] at hp
        exact .inl ⟨q, State.fetch_mem eq, by rw [← hp]⟩
    · exact .inl ⟨p, (List.mem_filter.mp old).1, rfl⟩
  | free _ | evict => exact .inl ⟨p, (List.mem_filter.mp h).1, rfl⟩
  | reset => simp [advance] at h
  | load _ => exact .inl ⟨p, h, rfl⟩

private theorem history_source (c : Layout) (s : State) (pre : List Event) {p : Page}
    (h : p ∈ (pre.foldl (advance c) s).pages) :
    (∃ q ∈ s.pages, q.content = p.content) ∨
    (∃ f, Event.run f ∈ pre ∧ ∃ q ∈ f.written c, q.content = p.content) := by
  induction pre generalizing s with
  | nil => exact .inl ⟨p, h, rfl⟩
  | cons e es ih =>
    rcases ih (advance c s e) h with ⟨old, mem, eq⟩ | ⟨f, mem, rest⟩
    · rcases step_source _ _ _ mem with ⟨q, hq, same⟩ | ⟨f, rfl, q, hq, same⟩
      · exact .inl ⟨q, hq, same.trans eq⟩
      · exact .inr ⟨f, .head _, q, hq, same.trans eq⟩
    · exact .inr ⟨f, List.mem_cons_of_mem _ mem, rest⟩

theorem Frame.written_tag {c : Layout} {f : Frame} {p : Page} (h : p ∈ f.written c) :
    p.content.version = f.view.version ∧ p.content.adapter = f.view.adapter := by
  rcases List.mem_map.mp h with ⟨⟨_, _⟩, _, rfl⟩
  exact ⟨rfl, rfl⟩

/-- Every reused block must resolve to a matching lease and matching data,
including all earlier tokens conditioning this block. -/
theorem Frame.Allowed.resident {c : Layout} {s : State} {f : Frame}
    (h : f.Allowed c s) {k : Nat} {b : Lease}
    (entry : f.view.table[k]? = some b) (old : k * c.page < f.past) :
    s.fetch b.block = some ⟨b, f.view.slice c k f.past⟩ := by
  have owner : f.Owns c s b k :=
    h.2.2.2.2.1 (b,k) (List.mem_zipIdx_iff_getElem?.mpr entry)
  rw [Frame.Owns, ite_eq_left old] at owner
  exact owner.1

/-- Even if the writer released its request or a fork changed the physical
block, every reused logical page has a prior writer at this exact weight and
adapter version, with matching causal tokens and gathered K/V values. -/
theorem Valid.writer {t : Trace} (h : Valid t) {pre post : List Event} {f : Frame}
    (eq : t.events = pre ++ .run f :: post) {k : Nat} {b : Lease}
    (entry : f.view.table[k]? = some b) (old : k * t.layout.page < f.past) :
    ∃ g, Event.run g ∈ pre ∧ g.view.version = f.view.version ∧
      g.view.adapter = f.view.adapter ∧
      ∃ q ∈ g.written t.layout, q.content = f.view.slice t.layout k f.past := by
  have mem := State.fetch_mem ((h.frame eq).resident entry old)
  rcases history_source t.layout t.initial pre mem with
    ⟨q, impossible, _⟩ | ⟨g, hg, q, hq, link⟩
  · simp [Trace.initial] at impossible
  · have tag := Frame.written_tag hq
    rw [link] at tag
    exact ⟨g, hg, tag.1.symm, tag.2.symm, q, hq, link⟩

/-- Equal publication IDs at two actual calls force equal, fully shaped
gate and up matrices, even if the inputs never activate a changed column. -/
theorem Valid.same_weights {t : Trace} (h : Valid t) {g f : Frame}
    (hg : Event.run g ∈ t.events) (hf : Event.run f ∈ t.events)
    (tag : g.view.version = f.view.version) : g.gate = f.gate ∧ g.up = f.up := by
  obtain ⟨_, _, eg⟩ := List.mem_iff_append.mp hg
  obtain ⟨_, _, ef⟩ := List.mem_iff_append.mp hf
  have release := h.release_eq (h.forward eg) (h.forward ef) tag
  exact ⟨(h.measured eg).1.eq_of_flatten (h.measured ef).1 (congrArg Release.gate release),
    (h.measured eg).2.1.eq_of_flatten (h.measured ef).2.1 (congrArg Release.up release)⟩

/-- Reuse binds the writer and reader to the same observed projections as
well as the same version, adapter, causal prefix and recorded K/V slice. -/
theorem Valid.writer_weights {t : Trace} (h : Valid t) {pre post : List Event} {f : Frame}
    (eq : t.events = pre ++ .run f :: post) {k : Nat} {b : Lease}
    (entry : f.view.table[k]? = some b) (old : k * t.layout.page < f.past) :
    ∃ g, Event.run g ∈ pre ∧ g.view.version = f.view.version ∧
      g.view.adapter = f.view.adapter ∧ g.gate = f.gate ∧ g.up = f.up ∧
      ∃ q ∈ g.written t.layout, q.content = f.view.slice t.layout k f.past := by
  obtain ⟨g, hg, hv, ha, content⟩ := h.writer eq entry old
  have calls := h.same_weights (g := g) (f := f) (by simp [eq, hg]) (by simp [eq]) hv
  exact ⟨g, hg, hv, ha, calls.1, calls.2, content⟩

def State.Bounded (s : State) : Prop :=
  ∀ p ∈ s.pages, p.content.version ≤ s.version

theorem State.Bounded.step {s : State} {t : Trace} {e : Event}
    (h : s.Bounded) (ok : Allowed t s e) : (advance t.layout s e).Bounded := by
  have monotone : s.version ≤ (advance t.layout s e).version := by
    cases e with
    | load version =>
      rw [Allowed] at ok
      exact Nat.le_of_lt ok.2.1
    | _ => exact Nat.le_refl _
  intro p hp
  rcases step_source _ _ _ hp with ⟨q, hq, eq⟩ | ⟨f, rfl, q, hq, eq⟩
  · rw [← eq]
    exact Nat.le_trans (h q hq) monotone
  · have tag := (Frame.written_tag hq).1
    rw [← eq, tag]
    rw [Allowed] at ok
    exact Nat.le_trans (Nat.le_of_eq ok.1.1) monotone

private theorem scan_bounded {t : Trace} (s : State) (hs : s.Bounded)
    (pre post : List Event) (ok : scan t s (pre ++ post) = none) :
    (pre.foldl (advance t.layout) s).Bounded := by
  induction pre generalizing s with
  | nil => exact hs
  | cons e es ih =>
    have allowed : Allowed t s e :=
      (scan_iff _ _ _).mp ok [] e (es ++ post) rfl
    have ht := (test_iff _ _ _).mpr allowed
    simp only [List.cons_append, scan, ht, ↓reduceIte, Option.map_eq_none_iff] at ok
    exact ih _ (hs.step allowed) ok

/-- An incremental first run after a strict weight-version increase is
impossible in an accepted trace. No explicit flush flag is assumed: this
follows from the version provenance of the pages that still reside. -/
theorem Valid.cold_after_load {t : Trace} (h : Valid t)
    {pre post : List Event} {version : Nat} {f : Frame}
    (eq : t.events = pre ++ .load version :: .run f :: post) :
    f.past = 0 := by
  have load := h.2 pre (.load version) _ eq
  rw [Allowed] at load
  have scanned : scan t t.initial (pre ++ .load version :: .run f :: post) = none := by
    rw [← eq, scan_iff]
    exact h.2
  have bounded : (t.before pre).Bounded :=
    scan_bounded t.initial (by simp [State.Bounded, Trace.initial]) pre _ scanned
  have run : f.Allowed t.layout (advance t.layout (t.before pre) (.load version)) := by
    have hf := h.frame (pre := pre ++ [.load version]) (post := post)
      (f := f) (by simp [eq])
    simpa only [Trace.before, List.foldl_append, List.foldl_cons, List.foldl_nil] using hf
  by_cases notCold : f.past = 0
  · exact notCold
  exfalso
  have len : 0 < f.view.table.length := by
    rw [run.2.2.1.1]
    have block := t.layout.has_block (i := 0) h.1.1 (Nat.zero_lt_of_lt run.2.1)
    simpa using block
  have atZero := run.resident (List.getElem?_eq_getElem len) (by simpa using Nat.pos_of_ne_zero notCold)
  have page := State.fetch_mem atZero
  have le : f.view.version ≤ (t.before pre).version := bounded _ page
  have ver : f.view.version = version := run.1
  exact (Nat.not_le.mpr load.2.1) (ver ▸ le)

end KVCache
