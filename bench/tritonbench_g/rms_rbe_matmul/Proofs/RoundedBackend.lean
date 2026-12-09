import bench.tritonbench_g.rms_rbe_matmul.FPEquiv
import bench.tritonbench_g.rms_rbe_matmul.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence

namespace VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RmsRbeMatmul
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def actualOps (r : Rounding) (plans : Plans) : KernelSource.Operations Ext :=
  { scalar := {model r plans with
        cast := fun q src dst x =>
          (model r plans).cast (if dst=.fp16 ∨ dst=.f8e5 then none else q) src dst x}
    power := fun p a n=>r.apply (some .powi) p .real (a.powi n)
    decode := fun _ b=>decodeE5 b
    dot := fun pr left right out options {batch} {_} {_} {_} a b i =>
      match dotSpec r pr (if left=.real ∧ right=.real ∧ out=.fp32 then .real else out) (decide ((format pr left).prec=24 ∧ (format pr right).prec=24)) options with
      | some spec=>dotValues r pr spec plans.dots batch a b none i
      | none=>.nan }

theorem prefix_run (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) :
    run (model r plans) (KernelSource.prelude fp8 p) s =
      run (KernelSource.engine (actualOps r plans)) (KernelSource.prelude fp8 p) s := by
  cases fp8 <;> simp [KernelSource.prelude,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero]

#axiomsClean prefix_run
end
end VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
