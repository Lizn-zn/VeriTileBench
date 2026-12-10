import bench.tritonbench_g.attn_fwd_causal.FPEquiv
import bench.tritonbench_g.attn_fwd_causal.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def actualDot (r : Rounding) (plans : Plans) : Dot Ext where
  apply p left right out options {batch} {_} {_} {_} a b := fun i =>
    match dotSpec r p out (decide ((format p left).prec=24 ∧ (format p right).prec=24)) {options with outDType:=none} with
    | some spec => ofFloat out (dotValues r p spec plans.dots batch (fun j=>toFloat left (a j)) (fun j=>toFloat right (b j)) none i)
    | none => ofFloat out .nan

def adapted (r : Rounding) (plans : Plans) : Algebra Ext :=
  {model r plans with
    binary := fun p dtype op x y => (model r plans).binary (if dtype=.fp32 then none else p) dtype op x y,
    cast := fun p src dst x => (model r plans).cast (if dst=.fp16 then none else p) src dst x}

abbrev old (r : Rounding) (plans : Plans) := engine (withDot (adapted r plans) (actualDot r plans))

theorem body_step (r : Rounding) (plans : Plans) (p : Parameters) (phase : Bool) (s : State Ext)
    (i : Fin (Source.loopParts p phase).body.length) :
    step (model r plans) (Source.loopParts p phase).body[i] s =
      step (old r plans) (Source.loopParts p phase).body[i] s := by
  cases phase <;> change Fin 22 at i
  all_goals fin_cases i <;> simp (maxSteps := 300000) [Source.loopParts,Source.diagonal,Source.parts,Source.kernel,TypedSource._attn_fwdKernel,
    ComputeKernel.surfaceBody,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl

#axiomsClean body_step
end
end VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
