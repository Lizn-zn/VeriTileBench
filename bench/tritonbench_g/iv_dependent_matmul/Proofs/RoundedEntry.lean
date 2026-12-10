import bench.tritonbench_g.iv_dependent_matmul.Proofs.RoundedTail
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue Kernels
open VeriTile.Bench.TritonBenchG.IvDependentMatmul.SourceArithmetic FPValue Kernels
open VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages (foldRange range_values)
noncomputable section
set_option maxHeartbeats 24000000
set_option maxRecDepth 40000
set_option linter.unusedSimpArgs false

def aPointerAt (p : Parameters) (s : State Ext) (cur : Nat) : Values Ext .ptr [p.blockRows,p.blockInner] :=
  fun i => (p.input, aOffset p s cur i)
def bPointerAt (p : Parameters) (s : State Ext) (cur : Nat) : Values Ext .ptr [p.blockInner,p.blockColumns] :=
  fun i => (p.weight, bOffset p s cur i)

def Pointers (schedule : Schedule) (p : Parameters) (s t : State Ext) (cur : Nat) : Prop :=
  let pair (an bn : RegName) (k : Nat) :=
    t.regs .ptr [p.blockRows,p.blockInner] an = some (aPointerAt p s k) ∧
    t.regs .ptr [p.blockInner,p.blockColumns] bn = some (bPointerAt p s k)
  match schedule with
  | .preLoad => True
  | .postLoad => pair "a_ptrs" "b_ptrs" cur
  | .mixed => t.regs .ptr [p.blockInner,p.blockColumns] "b_ptrs" = some (bPointerAt p s cur)
  | .two => pair "a_ptrs" "b_ptrs" cur ∧ pair "a_ptrs_next" "b_ptrs_next" (cur+1)
  | .three => pair "a_ptrs" "b_ptrs" cur ∧ pair "a_ptrs_next" "b_ptrs_next" (cur+1) ∧
      pair "a_ptrs_next_next" "b_ptrs_next_next" (cur+2)

def ReadyAt (schedule : Schedule) (p : Parameters) (s t : State Ext) (cur : Nat) (a : Accumulator p) : Prop :=
  Ready p s t a ∧ Pointers schedule p s t cur

theorem prologueWithPointers_run (r : Rounding) (plans : Plans)
    (schedule : Schedule) (p : Parameters) (s : State Ext) :
    ∃ t, run (model r plans) (prologueWithPointers schedule p) s = some t ∧
      ReadyAt schedule p s t 0 (fun _ => .fin 0) := by
  cases schedule <;>
    simp [-Nat.cast_add,-Nat.cast_mul,nat_not_negative,ceil_nat,mod_nat,mask_nat,prologueWithPointers, prologue,FPValue.source,typed,commonView,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.quotation,VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.prefixLength,VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.name,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.iv_dependent_matmul_kernel_i64Kernel,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.iv_dependent_matmul_kernel_i64_candidateKernel,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.preLoadSource,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.preLoadNative,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,natLt,numericLt,
      integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,State.setReg,model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,Rounding.round_none_zero]
  all_goals dsimp [ReadyAt, Pointers]
  all_goals repeat' constructor
  all_goals try simp [-Nat.cast_add,-Nat.cast_mul,nat_not_negative,ceil_nat,mod_nat,mask_nat,State.setReg,rowBlock,colBlock,columnsGrid,
    aPointer,bPointer,aPointerAt,bPointerAt,aOffset,bOffset,aBase,bBase,row,col,bop]
  all_goals funext i
  all_goals try simp [-Nat.cast_add,-Nat.cast_mul,nat_not_negative,ceil_nat,mod_nat,mask_nat,aPointer,bPointer,aPointerAt,bPointerAt,aOffset,bOffset,aBase,bBase,
    row,col,rowBlock,colBlock,columnsGrid,bop]

  all_goals simp only [nat_not_negative, if_false, mod_nat_pulled, ← Int.emod_def,
    ← Int.natCast_ediv, ← Int.natCast_emod, ← Int.natCast_mul, ← Int.natCast_add,
    Int.toNat_natCast, Nat.add_assoc]

#axiomsClean prologueWithPointers_run
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
