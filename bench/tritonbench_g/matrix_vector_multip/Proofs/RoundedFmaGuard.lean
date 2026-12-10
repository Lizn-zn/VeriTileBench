import bench.tritonbench_g.matrix_vector_multip.FPEquiv
import bench.tritonbench_g.matrix_vector_multip.Proofs.LegacyFPEquiv
import bench.tritonbench_g.matrix_vector_multip.Proofs.SourceCandidateParts
namespace VeriTile.Bench.Repairs.MatrixVectorMultip.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.MatrixVectorMultip
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

private theorem extAdd_comm (a b : Ext) : a.add b=b.add a := by
  cases a <;> cases b <;> simp [Ext.add,add_comm]

/-- The exact reached-operation condition from the published rule, after
the original accumulator-left addition is commuted. No rounding format is
replaced and the actual FMA remains fused. -/
theorem scalar_contract (r : Rounding) (ok : AdmitsTable r) (plans : Plans) (a b c : Ext)
    (ha : guards r .finite a) (hb : guards r .finite b) (hc : guards r .finite c) :
    (model r plans).binary (some .fp32) .real .add c
      ((model r plans).binary (some .fp32) .real .mul a b) =
      r.apply none (some .fp32) .real ((a.mul b).add c) := by
  have h := ok.2.1 plans a b c ha hb hc
  change FP.ScalarArithmetic.add (algebraOf r plans) (FP.ScalarArithmetic.mul (algebraOf r plans) a b) c = _ at h
  have comm : (model r plans).binary (some .fp32) .real .add c
      ((model r plans).binary (some .fp32) .real .mul a b) =
      FP.ScalarArithmetic.add (algebraOf r plans) (FP.ScalarArithmetic.mul (algebraOf r plans) a b) c := by
    simp [FP.ScalarArithmetic.add,FP.ScalarArithmetic.mul,FP.ScalarReduction.algebra,algebraOf,binaryExact,extAdd_comm]
  exact comm.trans h

theorem acc_step_exact (r : Rounding) (ok : AdmitsTable r) (plans : Plans) (p : Typed.Parameters) (s : State Ext)
    (a : Values Ext .real [p.blockRows,p.blockColumns])
    (b : Values Ext .real [1,p.blockColumns])
    (c : Values Ext .real [p.blockRows,p.blockColumns])
    (ha : s.regs .real [p.blockRows,p.blockColumns] "a"=some a)
    (hb : s.regs .real [1,p.blockColumns] "b"=some b)
    (hc : s.regs .real [p.blockRows,p.blockColumns] "acc"=some c)
    (af : ∀ i, guards r .finite (a i))
    (bf : ∀ i, guards r .finite (b i))
    (cf : ∀ i, guards r .finite (c i)) :
    step (model r plans) ((Source.loopBody p)[5]'(by change 5 < 9; decide)) s =
      step (model r plans) ((Source.Candidate.loopBody p)[5]'(by change 5 < 9; decide)) s := by
  simp [Source.loopBody,Source.loopStatement,Source.source,Source.Candidate.loopBody,
    Source.Candidate.loopStatement,Source.Candidate.source,Kernels.fromParameters,
    Kernels.fmaFromParameters,Kernels.mv_contiguous_kernel,Kernels.mv_contiguous_fma_kernel,
    ComputeKernel.surfaceBody,ComputeKernel.withScalarArguments,Kernels.arguments,
    step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,numeric,Option.bind,ha,hb,hc,FP.Structural.bop,
    Broadcast.leftIndex,Broadcast.rightIndex,FP.ScalarReduction.algebra,algebraOf,fusedTag]
  -- compare the actual per-lane values at the one changed instruction
  congr 2
  funext i
  exact scalar_contract r ok plans _ _ _ (af _) (bf _) (cf _)

#axiomsClean scalar_contract
#axiomsClean acc_step_exact
end
end VeriTile.Bench.Repairs.MatrixVectorMultip.RoundedFP
