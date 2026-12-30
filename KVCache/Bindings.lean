import KVCache.Audit

/-! An independent large-model path. A stamp is opaque evidence from the
model observer. The byte-to-digest conversion is external to this logic. -/
namespace KVCache

inductive Scalar where
  | bf16 | f16 | f32
  deriving DecidableEq

structure RankStamp where
  rank : Nat
  gateSha256 : Nat
  upSha256 : Nat
  deriving DecidableEq

structure LayerStamp where
  layer : Nat
  dtype : Scalar
  width : Nat
  intermediate : Nat
  gateSha256 : Nat
  upSha256 : Nat
  digest : Nat
  shards : List RankStamp
  deriving DecidableEq

structure Mount where
  version : Nat
  layers : List LayerStamp
  deriving DecidableEq

structure Forward where
  request : Nat
  version : Nat
  layers : List LayerStamp
  deriving DecidableEq

structure Bindings where
  mounts : List Mount
  forwards : List Forward
  deriving DecidableEq

def Bindings.coverage (b : Bindings) : List (Nat × LayerStamp) :=
  b.mounts.flatMap fun m => m.layers.map (m.version, ·)

def Audit.versions (a : Audit) :=
  a.initial :: a.steps.filterMap fun e => match e.op with
    | .load v => some v
    | _ => none

def Entry.launch? (e : Entry) : Option Launch :=
  match e.op with
  | .run u => some u
  | _ => none

def Audit.launches (a : Audit) := a.steps.filterMap Entry.launch?

def Bindings.world (b : Bindings) :=
  ((b.mounts.head?.bind (·.layers.head?)).map (·.shards.length)).getD 0

def LayerStamp.shape (l : LayerStamp) := (l.layer, l.dtype, l.width, l.intermediate)

def Bindings.shapes (b : Bindings) :=
  (b.mounts.head?.map (·.layers.map LayerStamp.shape)).getD []

abbrev LayerStamp.WellFormed (l : LayerStamp) (world depth : Nat) : Prop :=
  l.layer < depth ∧ 0 < l.width ∧ 0 < l.intermediate ∧
  l.intermediate % world = 0 ∧ l.shards.map RankStamp.rank = List.range world

/-- All listed layers are independently measured at every mount and every
forward. Exact coverage of the publisher's layer set is a separate link. -/
abbrev Bindings.Matches (b : Bindings) (a : Audit) : Prop :=
  b.mounts.map Mount.version = a.versions ∧
  (b.mounts.map Mount.version).Nodup ∧
  0 < b.world ∧
  (∀ m ∈ b.mounts, m.layers.map LayerStamp.shape = b.shapes ∧
    (m.layers.map LayerStamp.layer).Pairwise (· < ·) ∧
    ∀ l ∈ m.layers, l.WellFormed b.world a.geometry.layers) ∧
  b.forwards.map (fun f => (f.request, f.version)) =
    a.launches.map (fun u => (u.request, u.version)) ∧
  ∀ f ∈ b.forwards, ∃ m ∈ b.mounts, m.version = f.version ∧ m.layers = f.layers

def Deployed (a : Audit) (b : Bindings) : Prop := a.Safe ∧ b.Matches a

def deployedCheck (a : Audit) (b : Bindings) := a.check && decide (b.Matches a)

theorem deployed_iff (a : Audit) (b : Bindings) : deployedCheck a b = true ↔ Deployed a b := by
  simp only [deployedCheck, Deployed, Bool.and_eq_true, Audit.check_iff, decide_eq_true_eq]

namespace Deployed
variable {a : Audit} {b : Bindings}

theorem forward (h : Deployed a b) {f : Forward} (seen : f ∈ b.forwards) :
    ∃ m ∈ b.mounts, m.version = f.version ∧ m.layers = f.layers :=
  h.2.2.2.2.2.2 f seen

theorem reads (h : Deployed a b) {i : Nat} {u : Launch} (used : a.launches[i]? = some u) :
    ∃ f, b.forwards[i]? = some f ∧ f.request = u.request ∧ f.version = u.version ∧
      ∃ m ∈ b.mounts, m.version = u.version ∧ m.layers = f.layers := by
  have pairs := congrArg (fun xs => xs[i]?) h.2.2.2.2.2.1
  simp only [List.getElem?_map, used, Option.map_some] at pairs
  cases found : b.forwards[i]? with
  | none => simp [found] at pairs
  | some f =>
    simp [found] at pairs
    obtain ⟨m, mem, version, layers⟩ := h.forward (List.mem_iff_getElem?.mpr ⟨i, found⟩)
    exact ⟨f, rfl, pairs.1, pairs.2, m, mem, version.trans pairs.2, layers⟩

theorem same_version (h : Deployed a b) {f g : Forward}
    (left : f ∈ b.forwards) (right : g ∈ b.forwards) (tag : f.version = g.version) :
    f.layers = g.layers := by
  obtain ⟨x, hx, vx, lx⟩ := h.forward left
  obtain ⟨y, hy, vy, ly⟩ := h.forward right
  have eq : x.version = y.version := vx.trans (tag.trans vy.symm)
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hy
  have ij : i = j := h.2.2.1.eq_of_getElem_eq
    (by simpa using hi) (by simpa using hj) (by simpa using eq)
  subst j
  exact lx.symm.trans ly

theorem committed (h : Deployed a b) {f : Forward} {l : LayerStamp}
    (call : f ∈ b.forwards) (layer : l ∈ f.layers) :
    (f.version, l) ∈ b.coverage := by
  obtain ⟨m, mem, v, eq⟩ := h.forward call
  exact List.mem_flatMap.mpr ⟨m, mem, List.mem_map.mpr ⟨l, eq.symm ▸ layer, by simp [v]⟩⟩

end Deployed
end KVCache
