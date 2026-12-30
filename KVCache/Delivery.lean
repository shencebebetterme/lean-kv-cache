import KVCache.Grants
import KVCache.Bindings

namespace KVCache

/-- The v2 scheduler view and the physical witness agree at this actual
forward, even if two different requests happen to return equal bytes. -/
theorem Isolated.forward {t : Trace} {a : Audit} (h : Isolated t a)
    {pre post : List Event} {f : Frame} (cut : t.events = pre ++ .run f :: post) :
    ∃ e, a.steps[pre.length]? = some e ∧ e.op = .run f.launch ∧
      e.io.ticket = f.view.table ∧ e.io.lanes = t.layout.lanes f.launch := by
  have list := congrArg (fun xs => xs[pre.length]?) h.2.2.2.2
  simp only [List.getElem?_map, cut, List.getElem?_append_right (Nat.le_refl _),
    Nat.sub_self, List.getElem?_cons_zero, Option.map_some] at list
  cases found : a.steps[pre.length]? with
  | none => simp [found] at list
  | some e =>
    simp only [found, Option.map_some, Option.some.injEq] at list
    have run : e.op = .run f.launch := list
    have same := h.2.1.submitted found run
    rw [h.2.2.1] at same
    exact ⟨e, rfl, run, same⟩

def Entry.read (e : Entry) (lane position : Nat) : Option Nat := do
  let l ← e.io.lanes[lane]?
  l.reads[position]?

def Entry.write (e : Entry) (lane position : Nat) : Option Nat := do
  let l ← e.io.lanes[lane]?
  l.writes[position]?

theorem Entry.read_address {e : Entry} {c : Layout} {u : Launch} {lane i : Nat}
    (ok : e.io.lanes = c.lanes u) (hl : lane < 2 * c.layers) (hi : i < u.tokens.length) :
    e.read lane i = some (c.slot u.table i + lane * c.page) := by
  simp [read, ok, Layout.lanes, List.getElem?_range hl, Layout.lane, Layout.addresses,
    List.getElem?_range hi]

theorem Entry.write_address {e : Entry} {c : Layout} {u : Launch} {lane j : Nat}
    (ok : e.io.lanes = c.lanes u) (hl : lane < 2 * c.layers)
    (hj : u.past + j < u.tokens.length) :
    e.write lane j = some (c.slot u.table (u.past + j) + lane * c.page) := by
  simp [write, ok, Layout.lanes, List.getElem?_range hl, Layout.lane, Layout.addresses,
    List.getElem?_range hj]

/-- The restriction on preexisting tokens extends to absolute ATen addresses,
even for a read and a write at different layer/side lanes. -/
theorem Audit.Safe.no_clobber {a : Audit} (h : a.Safe)
    {n : Nat} {e : Entry} {u : Launch} (step : a.steps[n]? = some e) (run : e.op = .run u)
    {i j r w : Nat} (old : i < u.past) (fresh : u.past + j < u.tokens.length)
    (reader : r < 2 * a.geometry.layers) (writer : w < 2 * a.geometry.layers) :
    e.read r i ≠ e.write w j := by
  have lanes := (h.submitted step run).2
  have guard := (h.atIndex step).1
  rw [run] at guard
  have valid : u.Guarded a.geometry.layout _ := guard
  have inside := Nat.lt_trans old valid.2.1
  rw [e.read_address lanes reader inside, e.write_address lanes writer fresh]
  intro eq
  have right : r < a.geometry.layout.layers * 2 := Nat.mul_comm 2 _ ▸ reader
  have left : w < a.geometry.layout.layers * 2 := Nat.mul_comm 2 _ ▸ writer
  have impossible := (valid.2.2.1.no_alias h.page inside fresh right left (Option.some.inj eq)).1
  omega

private theorem previous {g : Geometry} {s : State} {e : Entry} {p : Page}
    (active : p ∈ (g.next s e).pages) :
    (∃ q ∈ s.pages, q.content = p.content) ∨
    ∃ u, e.op = .run u ∧ ∃ q ∈ u.erased.written g.layout, q.content = p.content := by
  unfold Geometry.next at active
  cases op : e.op <;> rw [op] at active
  case run u =>
    rcases List.mem_append.mp active with new | kept
    · exact .inr ⟨u, rfl, p, new, rfl⟩
    · exact .inl ⟨p, (List.mem_filter.mp kept).1, rfl⟩
  case fork =>
    rcases List.mem_append.mp active with moved | kept
    · rcases List.mem_filterMap.mp moved with ⟨⟨src, _⟩, _, found⟩
      cases old : s.fetch src with
      | none => simp [old] at found
      | some q =>
        simp [old] at found
        exact .inl ⟨q, State.fetch_mem old, by rw [← found]⟩
    · exact .inl ⟨p, (List.mem_filter.mp kept).1, rfl⟩
  case free | evict => exact .inl ⟨p, (List.mem_filter.mp active).1, rfl⟩
  case reset => contradiction
  case load => exact .inl ⟨p, active, rfl⟩

private theorem prior_run {g : Geometry} {s : State} {pre : List Entry} {p : Page}
    (active : p ∈ (pre.foldl g.next s).pages) :
    (∃ q ∈ s.pages, q.content = p.content) ∨
    ∃ e ∈ pre, ∃ u, e.op = .run u ∧ ∃ q ∈ u.erased.written g.layout, q.content = p.content := by
  induction pre generalizing s with
  | nil => exact .inl ⟨p, active, rfl⟩
  | cons e pre ih =>
    rcases ih active with ⟨q, kept, same⟩ | ⟨w, earlier, rest⟩
    · rcases previous kept with ⟨r, fromState, link⟩ | ⟨u, emitted, r, written, link⟩
      · exact .inl ⟨r, fromState, link.trans same⟩
      · exact .inr ⟨e, .head _, u, emitted, r, written, link.trans same⟩
    · exact .inr ⟨w, List.mem_cons_of_mem _ earlier, rest⟩

/-- A pool-only replay also recovers a preceding write under the same
version, adapter and causal prefix. The page content here has zero channels. -/
theorem Audit.Safe.writer {a : Audit} (h : a.Safe) {pre post : List Entry}
    {e : Entry} {u : Launch} (cut : a.steps = pre ++ e :: post) (run : e.op = .run u)
    {i : Nat} {b : Lease} (ticket : e.io.ticket[i]? = some b) (hit : i * a.geometry.page < u.past) :
    ∃ w ∈ pre, ∃ v, w.op = .run v ∧ v.version = u.version ∧ v.adapter = u.adapter ∧
      ∃ q ∈ v.erased.written a.geometry.layout, q.content = u.erased.view.slice a.geometry.layout i u.past := by
  have present := State.fetch_mem (h.ticket cut run ticket hit).2
  rcases prior_run (g := a.geometry) (pre := pre) (s := a.start) present with
    ⟨_, missing, _⟩ | ⟨w, hw, v, launched, q, written, same⟩
  · contradiction
  · have tags := Frame.written_tag written
    rw [same] at tags
    exact ⟨w, hw, v, launched, tags.1.symm, tags.2.symm, q, written, same⟩

theorem Deployed.execution {a : Audit} {b : Bindings} (h : Deployed a b)
    {pre post : List Entry} {e : Entry} {u : Launch}
    (cut : a.steps = pre ++ e :: post) (run : e.op = .run u) :
    ∃ f, b.forwards[(pre.filterMap Entry.launch?).length]? = some f ∧
      f.request = u.request ∧ f.version = u.version := by
  have used : a.launches[(pre.filterMap Entry.launch?).length]? = some u := by
    rw [Audit.launches, cut, List.filterMap_append, List.getElem?_append_right (Nat.le_refl _)]
    simp [Entry.launch?, run]
  obtain ⟨f, atIndex, req, tag, _⟩ := h.reads used
  exact ⟨f, atIndex, req, tag⟩

/-- The grant survives and the writer and consumer have identical actual
operator-entry observations for every selected layer and every TP partition. -/
theorem Deployed.reuse {a : Audit} {b : Bindings} (h : Deployed a b)
    {pre post : List Entry} {e : Entry} {u : Launch}
    (cut : a.steps = pre ++ e :: post) (run : e.op = .run u)
    {i : Nat} {lease : Lease} (ticket : e.io.ticket[i]? = some lease)
    (hit : i * a.geometry.page < u.past) :
    Issued pre lease ∧
    ∃ earlier ∈ pre, ∃ v writer reader, earlier.op = .run v ∧
      v.version = u.version ∧ v.adapter = u.adapter ∧
      writer ∈ b.forwards ∧ reader ∈ b.forwards ∧
      writer.request = v.request ∧ reader.request = u.request ∧
      writer.version = v.version ∧ reader.version = u.version ∧
      writer.layers = reader.layers ∧
      ∀ l ∈ reader.layers, (u.version, l) ∈ b.coverage := by
  obtain ⟨w, hw, v, op, version, adapter, _⟩ := h.1.writer cut run ticket hit
  obtain ⟨left, right, parts⟩ := List.mem_iff_append.mp hw
  have before : a.steps = left ++ w :: (right ++ e :: post) := by simp [cut, parts]
  obtain ⟨writer, wrote, wreq, wtag⟩ := h.execution before op
  obtain ⟨reader, read, rreq, rtag⟩ := h.execution cut run
  have writerSeen := List.mem_iff_getElem?.mpr ⟨_, wrote⟩
  have readerSeen := List.mem_iff_getElem?.mpr ⟨_, read⟩
  have tag := wtag.trans (version.trans rtag.symm)
  refine ⟨(h.1.ticket cut run ticket hit).1, w, hw, v, writer, reader, op, version, adapter,
    writerSeen, readerSeen, wreq, rreq, wtag, rtag, h.same_version writerSeen readerSeen tag, ?_⟩
  intro l layer
  rw [← rtag]
  exact h.committed readerSeen layer

end KVCache
