import bench.tritonbench_g.attention_kernel.FPEquiv
import bench.tritonbench_g.attention_kernel.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def actualDot (r : Rounding) (plans : Plans) : Source.Dot Ext where
  apply p left right out options {batch} {_} {_} {_} a b := fun i =>
    match dotSpec r p out (decide ((format p left).prec=24 ∧ (format p right).prec=24)) {options with outDType:=none} with
    | some spec => ofFloat out (dotValues r p spec plans.dots batch (fun j=>toFloat left (a j)) (fun j=>toFloat right (b j)) none i)
    | none => ofFloat out .nan

def adapted (r : Rounding) (plans : Plans) : Algebra Ext :=
  {model r plans with binary := fun p dtype op x y=> (model r plans).binary (if dtype=.fp32 then none else p) dtype op x y}

theorem body_steps (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (i : Fin (Source.parts p).body.length) :
    step (model r plans) ((Source.parts p).body[i]) s = step (engine (withDot (adapted r plans) (actualDot r plans))) ((Source.parts p).body[i]) s := by
  rcases p with ⟨storage,Q,K,V,Bias,Out,q,k,v,bias,o,batches,heads,length,dim,bm,bn,scale⟩
  cases storage <;> change Fin 16 at i
  all_goals fin_cases i <;> simp (maxSteps := 300000) [Source.parts,Source.partsAs,Source.kernel,Source.kernelAs,TypedSource.repaired,TypedSource.FP16.repaired,TypedSource.BF16.repaired,TypedSource._fwd_kernel_alignedKernel,TypedSource.Storage.float,TypedSource.Storage.tile,
    ComputeKernel.surfaceBody,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl

#axiomsClean body_steps
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
