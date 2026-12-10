import bench.tritonbench_g.rotary_emb.FPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.tritonbench_g.rotary_emb.Proofs.Model
import bench.tritonbench_g.rotary_emb_nopad.Proofs.Mathematical_Pair

namespace VeriTile.Bench.Repairs.RotaryEmb.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Typed
open VeriTile.Bench.TritonBenchG.RotaryEmbNopad
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

/-- Independent pair operations over the entry memory. This is a direct
rotation formula, separate from the typed source and its evaluator. -/
def value {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.Layout) (s : State A)
    (key odd : Bool) (i : Typed.Lane p) : Cell A :=
  let a := M.fp32Load ((s.mem (region p key) (offset p s key Bool.false i)).read .real)
  let b := M.fp32Load ((s.mem (region p key) (offset p s key Bool.true i)).read .real)
  let c := M.fp32Load ((s.mem p.Cos (coefficient p s Bool.false odd i)).read .real)
  let z := M.fp32Load ((s.mem p.Sin (coefficient p s Bool.true odd i)).read .real)
  .mk .real (if odd then M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul a z) (M.binary (some .fp32) .real .mul b c)
    else M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul a c) (M.binary (some .fp32) .real .mul b z))

def branch {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.Layout) (s : State A)
    (key : Bool) (entry : State A) : State A :=
  Pair.written (region p key) (active p s key) (offset p s key) (value M p s key) entry

/-- Constructive success of the complete source, retaining all four stores
and the Q-before-K load/store order. -/
def execution {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.Layout) (s : State A) :
    {t : State A // FP.Structural.exec M (Kernels._rotary_kernel p) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [Kernels._rotary_kernel,FP.Structural.exec,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.evalOffsets,FP.Structural.evalDeltas,Option.bind,
    numericLt,natLt,bop,numeric,store,VeriTile.Triton.Region.cast,
    ComputeDType.eraseDType,ofFloat,toFloat]
  rfl

/-- Independent complete memory update with the actual Q-before-K order.
The second branch observes the current memory, so this lemma even preserves
aliases; the checked contract later discharges separation. -/
def reference {A : Type} [Inhabited A] (M : Algebra A) (p : Kernels.Layout)
    (s : State A) : State A :=
  let afterQ := branch M p s Bool.false s
  branch M p afterQ Bool.true afterQ

theorem execution_memory {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.Layout) (s : State A) :
    (execution M p s).val.mem=(reference M p s).mem := by
  simp only [execution,reference,branch,Pair.written,Pair.halfScatter,
    value,offset,coefficient,token,head,dimension,active,region,
    bop,Broadcast.leftIndex,Broadcast.rightIndex,State.setReg,
    masked_scatter_memory]
  dsimp only [TileShape.insertAxis,TileShape.dropInsertedIndex]
  simp only [int_double,int_increment,←Int.natCast_add,←Int.natCast_mul,Int.toNat_natCast,Int.ofNat_lt]
  simp (config := { maxSteps := 1000000 }) +contextual [and_assoc,pair_projection]
  try dsimp only [TileShape.insertAxis,TileShape.dropInsertedIndex]
  try simp only [int_double,int_increment,←Int.natCast_add,←Int.natCast_mul,
    Int.toNat_natCast,Int.ofNat_lt]
  try simp (config := { maxSteps := 1000000 }) +contextual [and_assoc]
  try rfl

#axiomsClean execution
#axiomsClean execution_memory
end
end VeriTile.Bench.Repairs.RotaryEmb.RoundedFP
