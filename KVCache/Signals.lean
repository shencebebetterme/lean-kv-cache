import KVCache.Delivery
import KVCache.Measurements

/-! Kernel-replayable incident evidence. The observations also make sense
on an invalid trace and are independent of its acceptance bit. -/
namespace KVCache

structure PoolStats where
  grants : Nat
  returns : Nat
  acquisitions : Nat
  lookups : Nat
  prefixPages : Nat
  copyPairs : Nat
  physicalReads : Nat
  physicalWrites : Nat
  deriving DecidableEq

def Audit.stats (a : Audit) : PoolStats :=
  let lanes := a.steps.flatMap (·.io.lanes)
  let probes := a.steps.filterMap (·.io.lookup)
  ⟨(a.steps.flatMap (·.io.granted)).length, (a.steps.flatMap Entry.returned).length,
   (a.steps.flatMap (·.io.acquired)).length, probes.length, probes.flatten.length,
   (a.steps.flatMap (·.io.copies)).length, (lanes.flatMap Lane.reads).length,
   (lanes.flatMap Lane.writes).length⟩

structure Generation where
  request : Nat
  current : Lease
  issued : Lease
  deriving DecidableEq

def Audit.generation (a : Audit) (n i : Nat) : Option Generation := do
  let e ← a.steps[n]?
  let u ← e.launch?
  let current ← u.table[i]?
  let queued ← e.io.ticket[i]?
  return ⟨u.request, current, queued⟩

structure Transfer where
  request : Nat
  expected : Nat
  actual : Nat
  deriving DecidableEq

def Lane.atPosition (l : Lane) (store : Bool) (position : Nat) :=
  (if store then l.writes else l.reads)[position]?

def Audit.transfer (a : Audit) (n lane position : Nat) (store : Bool) : Option Transfer := do
  let e ← a.steps[n]?
  let u ← e.launch?
  let spec ← (a.geometry.layout.lanes u)[lane]?
  let seen ← e.io.lanes[lane]?
  let ref ← spec.atPosition store position
  let obs ← seen.atPosition store position
  return ⟨u.request, ref, obs⟩

def Audit.exposure (a : Audit) (n i : Nat) : Option Exposure := do
  let e ← a.steps[n]?
  let u ← e.launch?
  if i * a.geometry.page < u.past then
    let b ← e.io.ticket[i]?
    let p ← (a.before (a.steps.take n)).fetch b.block
    return ⟨u.request, b.block, p.lease.born, p.content.version, u.version⟩
  else none

namespace Audit.Safe
variable {a : Audit}

theorem current (h : a.Safe) {n i : Nat} {x : Generation}
    (observed : a.generation n i = some x) : x.current = x.issued := by
  cases entry : a.steps[n]? with
  | none => simp [generation, entry] at observed
  | some e =>
    cases op : e.op with
    | run u =>
      have same := (h.submitted entry op).1
      cases present : u.table[i]? <;> simp [generation, entry, Entry.launch?, op, same, present] at observed
      rw [← observed]
    | _ => simp [generation, entry, Entry.launch?, op] at observed

theorem address (h : a.Safe) {n lane position : Nat} {store : Bool} {x : Transfer}
    (observed : a.transfer n lane position store = some x) : x.actual = x.expected := by
  cases entry : a.steps[n]? with
  | none => simp [transfer, entry] at observed
  | some e =>
    cases op : e.op with
    | run u =>
      have same := (h.submitted entry op).2
      cases present : (a.geometry.layout.lanes u)[lane]? with
      | none => simp [transfer, entry, Entry.launch?, op, same, present] at observed
      | some l =>
        cases pos : l.atPosition store position <;>
          simp [transfer, entry, Entry.launch?, op, same, present, pos] at observed
        rw [← observed]
    | _ => simp [transfer, entry, Entry.launch?, op] at observed

theorem isolation (h : a.Safe) {n i : Nat} {x : Exposure}
    (observed : a.exposure n i = some x) : x.stored = x.requested := by
  cases entry : a.steps[n]? with
  | none => simp [exposure, entry] at observed
  | some e =>
    cases op : e.op with
    | run u =>
      by_cases old : i * a.geometry.page < u.past
      · cases ticket : e.io.ticket[i]? with
        | none => simp [exposure, entry, Entry.launch?, op, ticket] at observed
        | some b =>
          have guard := (h.atIndex entry).1
          rw [op] at guard
          have current := (h.submitted entry op).1
          have existsPage := Launch.Guarded.resident guard (current ▸ ticket) old
          simp [exposure, entry, Entry.launch?, op, old, ticket, existsPage] at observed
          rw [← observed]
          rfl
      · simp [exposure, entry, Entry.launch?, op, old] at observed
    | _ => simp [exposure, entry, Entry.launch?, op] at observed

end Audit.Safe

/-- Evidence for a changed projection at a particular layer and optional
rank. The labels refer to the observed bytes, not to a proof about SHA-256. -/
def LayerStamp.identityAt (l : LayerStamp) (p : Projection) (rank : Option Nat) : Option Nat := do
  match rank with
  | none => return match p with
    | .gate => l.gateSha256
    | .up => l.upSha256
  | some r =>
    let s ← l.shards.find? (·.rank == r)
    return match p with
    | .gate => s.gateSha256
    | .up => s.upSha256

def Bindings.identityAt (layers : List LayerStamp) (layer : Nat) (p : Projection)
    (rank : Option Nat) : Option Nat := do
  let l ← layers.find? (·.layer == layer)
  l.identityAt p rank

def Bindings.compareAt (b : Bindings) (i layer : Nat) (p : Projection) (rank : Option Nat) :
    Option Readback := do
  let f ← b.forwards[i]?
  let m ← b.mounts.find? (·.version == f.version)
  let installed ← identityAt m.layers layer p rank
  let observed ← identityAt f.layers layer p rank
  return ⟨f.request, f.version, installed, observed⟩

/-- One entry in the model named by a matching version is determined by the
unique installation, including all recorded whole matrices and partitions. -/
theorem Bindings.Matches.mounted {a : Audit} {b : Bindings} (h : b.Matches a)
    {m : Mount} {f : Forward} (mount : m ∈ b.mounts) (call : f ∈ b.forwards)
    (same : m.version = f.version) : m.layers = f.layers := by
  obtain ⟨n, member, version, layers⟩ := h.2.2.2.2.2 f call
  have eq : m.version = n.version := same.trans version.symm
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mount
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp member
  have ij : i = j := h.2.1.eq_of_getElem_eq
    (by simpa using hi) (by simpa using hj) (by simpa using eq)
  subst j
  exact layers

/-- This local contradiction suffices even when the physical replay passes. -/
theorem Bindings.Matches.integrity {a : Audit} {b : Bindings} (h : b.Matches a)
    {i layer : Nat} {p : Projection} {rank : Option Nat} {x : Readback}
    (obs : b.compareAt i layer p rank = some x) : x.installed = x.observed := by
  cases call : b.forwards[i]? with
  | none => simp [compareAt, call] at obs
  | some f =>
    cases found : b.mounts.find? (·.version == f.version) with
    | none => simp [compareAt, call, found] at obs
    | some m =>
      have equalTag := List.find?_some found
      have same := h.mounted (List.mem_of_find?_eq_some found)
        (List.mem_iff_getElem?.mpr ⟨i, call⟩) (beq_iff_eq.mp equalTag)
      cases word : identityAt f.layers layer p rank <;>
        simp [compareAt, call, found, same, word] at obs
      rw [← obs]

end KVCache
