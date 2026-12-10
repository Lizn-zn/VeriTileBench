import bench.tritonbench_g.chunk_bwd_dqkg.FPEquiv
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed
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
    binary := fun p dtype op x y => (model r plans).binary (if dtype=.fp32 then none else p) dtype op x y}

abbrev old (r : Rounding) (plans : Plans) := engine (withDot (adapted r plans) (actualDot r plans))

theorem body_step (r : Rounding) (plans : Plans) (p : Config) (s : State Ext)
    (i : Fin (Typed.parts p).body.length) :
    step (model r plans) (Typed.parts p).body[i] s =
      step (old r plans) (Typed.parts p).body[i] s := by
  change Fin 12 at i
  fin_cases i <;> simp (maxSteps := 300000) [Typed.parts,Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,Triton.Source.countedLoop?,Triton.Source.prefixBefore,Option.map,Option.getD,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl

#axiomsClean body_step
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
