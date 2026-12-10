import bench.tritonbench_g.chunk_delta_fwd.FPEquiv
import bench.tritonbench_g.chunk_delta_fwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt ChunkDeltaFwd
open VeriTile.Bench.Repairs.ChunkGlaFwd.FPOutput (DotPrimitive withDot)
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def actualDot (r : Rounding) (plans : Plans) : DotPrimitive Ext where
  apply p left right out options {batch} {_} {_} {_} a b := fun i =>
    match dotSpec r p out (decide ((format p left).prec=24 ∧ (format p right).prec=24)) {options with outDType:=none} with
    | some spec => ofFloat out (dotValues r p spec plans.dots batch (fun j=>toFloat left (a j)) (fun j=>toFloat right (b j)) none i)
    | none => ofFloat out .nan

abbrev old (r : Rounding) (plans : Plans) := engine (withDot (model r plans) (actualDot r plans))

theorem body_step (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (i : Fin (inner p).body.length) :
    step (model r plans) (inner p).body[i] s=step (old r plans) (inner p).body[i] s := by
  change Fin 10 at i
  fin_cases i <;> simp [ChunkDeltaFwd.inner,ChunkDeltaFwd.outer,chunk_delta_rule_fwd_kernel_hKernel,ComputeKernel.surfaceBody,
    Source.countedLoop?,Option.map,Option.getD,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,actualDot,FP.ScalarReduction.algebra,algebraOf,
    Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]

  all_goals rfl

#axiomsClean body_step
end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
