import bench.tritonbench_g.iv_dependent_matmul.Proofs.RoundedReference
import VeriTile.Triton.Float.IntegerStage
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue
open VeriTile.Bench.TritonBenchG.IvDependentMatmul.SourceArithmetic
open VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages (foldRange range_values)
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 4000
set_option linter.unusedSimpArgs false

def aPointer (p : Parameters) (s : State Ext) : Values Ext .ptr [p.blockRows,p.blockInner] :=
  fun i => (p.input,aBase p s i)
def bPointer (p : Parameters) (s : State Ext) : Values Ext .ptr [p.blockInner,p.blockColumns] :=
  fun i => (p.weight,bBase p s i)
structure Ready (p : Parameters) (s t : State Ext) (a : Accumulator p) : Prop where
  mem : t.mem=s.mem
  pids : t.pids=s.pids
  undef : t.undef=s.undef
  pm : t.regs .int [] "pid_m"=some (fun _ => (rowBlock p s : Int))
  pn : t.regs .int [] "pid_n"=some (fun _ => (colBlock p s : Int))
  offk : t.regs .int [p.blockInner] "offs_k"=some (fun i => (i.1.val : Int))
  aptr : t.regs .ptr [p.blockRows,p.blockInner] "a_ptr"=some (aPointer p s)
  bptr : t.regs .ptr [p.blockInner,p.blockColumns] "b_ptr"=some (bPointer p s)
  acc : t.regs .real [p.blockRows,p.blockColumns] "accumulator"=some a

theorem suffix_run (r : Rounding) (plans : Plans)
    (p : Parameters) (s t : State Ext) (a : Accumulator p) (h : Ready p s t a) :
    ∃ u, run (model r plans) (suffix p) t=some u ∧ u.mem=(written r plans p s a).mem := by
  simp [-Nat.cast_add,-Nat.cast_mul, nat_not_negative, ceil_nat, mod_nat, mask_nat, suffix,source,typed,commonView,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.quotation,VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.prefixLength,VeriTile.Bench.TritonBenchG.IvDependentMatmul.Kernels.Schedule.name,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.iv_dependent_matmul_kernel_i64Kernel,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.iv_dependent_matmul_kernel_i64_candidateKernel,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.preLoadSource,VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.preLoadNative,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,natLt,numericLt,
    Region.cast,ofFloat,toFloat,State.setReg,store,h.mem,h.pids,h.undef,h.pm,h.pn,h.offk,h.aptr,h.bptr,h.acc,
    model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,Rounding.round_none_zero]
  simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt]
  simp only [written,active,outputOffset,outputValues,row,col,decide_eq_true_eq,Bool.and_eq_true]
  rw [QuantizeIntegerStage.fold_memory,QuantizeIntegerStage.fold_memory]
  rfl
#axiomsClean suffix_run
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
