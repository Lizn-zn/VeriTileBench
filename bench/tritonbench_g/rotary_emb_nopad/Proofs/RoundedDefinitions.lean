import bench.tritonbench_g.rotary_emb_nopad.Proofs.RoundedExecution
import bench.tritonbench_g.rotary_emb_nopad.Proofs.TypedDefinitions
import VeriTile.Triton.Semantics.Integer

namespace VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
open VeriTile Triton FP.Structural Typed
open VeriTile.Bench.TritonBenchG.RotaryEmbNopad
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

/-- Independent split-half rotation. Coefficients are loaded at entry;
the K input can be observed after Q stores, exactly as the source requires. -/
def uValue {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.UncachedLayout)
    (s data : State A) (key odd : Bool) (i : ULane p) : Cell A :=
  let a := M.fp32Load ((data.mem (uRegion p key) (uOffset p s key Bool.false i)).read .real)
  let b := M.fp32Load ((data.mem (uRegion p key) (uOffset p s key Bool.true i)).read .real)
  let c := M.fp32Load ((s.mem p.cos (uCoefficient p s Bool.false i)).read .real)
  let z := M.fp32Load ((s.mem p.sin (uCoefficient p s Bool.true i)).read .real)
  .mk .real (if odd then M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul a z) (M.binary (some .fp32) .real .mul b c)
    else M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul a c) (M.binary (some .fp32) .real .mul b z))

def uBranch {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.UncachedLayout)
    (s data : State A) (key : Bool) (entry : State A) : State A :=
  Pair.written (uRegion p key) (uActive p s key) (uOffset p s key) (uValue M p s data key) entry

def uReference {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.UncachedLayout)
    (s : State A) : State A :=
  let q := uBranch M p s s Bool.false s
  if s.pids 0%p.KV_GROUP_NUM=0 then uBranch M p s q Bool.true q else q

/-- Independent split-half formula; the same cosine/sine pair rotates Q and K. -/
def cValue {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.CachedLayout)
    (s : State A) (key odd : Bool) (i : CLane p) : Cell A :=
  let r := if key then p.k else p.q
  let a := M.fp32Load ((s.mem r (cInput p s key Bool.false i)).read .real)
  let b := M.fp32Load ((s.mem r (cInput p s key Bool.true i)).read .real)
  let c := M.fp32Load ((s.mem p.cos (cCoefficient p s Bool.false i)).read .real)
  let z := M.fp32Load ((s.mem p.sin (cCoefficient p s Bool.true i)).read .real)
  .mk .real (if odd then M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul a z) (M.binary (some .fp32) .real .mul b c)
    else M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul a c) (M.binary (some .fp32) .real .mul b z))

def cBranch {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.CachedLayout)
    (s : State A) (key : Bool) (entry : State A) :=
  Pair.written (cRegion p key) (cActive p s key) (cOffset p s key) (cValue M p s key) entry

def cReference {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.CachedLayout)
    (s : State A) : State A :=
  if s.pids 0<p.Q_HEAD_NUM then
    cBranch M p s Bool.false (cBranch M p s Bool.true s) else s

end
end VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
