import bench.tritonbench_g.sgmv_expand_slice.FPEquiv
import bench.tritonbench_g.sgmv_expand_slice.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 40000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def dot (r : Rounding) (plans : Plans) : SourceBody.DotImplementation Ext where
  apply := fun pr left right output options {batch} {_} {_} {_} a b c =>
    match dotSpec r pr output (decide ((format pr left).prec=24 ∧ (format pr right).prec=24))
          {options with outDType:=none} with
    | some spec => fun i=>dotValues r pr spec plans.dots batch a b (some c) i
    | none => fun _=>.nan

abbrev adapted (r : Rounding) (plans : Plans) := SourceBody.install (model r plans) (dot r plans)

theorem dot_support (r : Rounding) (plans : Plans) :
    ∀ {batch : TileShape} {m k n : Nat}
      (a : Values Ext .fp16 (batch++[m,k])) (b : Values Ext .fp16 (batch++[k,n]))
      (c : Values Ext .real (batch++[m,n])),
    (model r plans).dotAcc (some .fp32) .fp16 .fp16 .real {} a b c =
      (adapted r plans).dotAcc (some .fp32) .fp16 .fp16 .real {} a b c := by
  intros
  simp [adapted,SourceBody.install,dot,model,FP.ScalarReduction.algebra,algebraOf,dotSpec,format]

theorem body_run (r : Rounding) (plans : Plans) (starts lengths adapters : MetadataWidth) (add : Bool)
    (p : KernelArgs) (s : State Ext) :
    run (model r plans) (SourceParts.body (abi starts lengths adapters add) p) s =
      run (adapted r plans) (SourceParts.body (abi starts lengths adapters add) p) s := by
  rw [SourceParts.body_same_ABI]
  cases he:(p.inner%16==0) <;> cases add <;>
    simp [SourceParts.body,SourceParts.loopParts,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
      SourceParts.thenBody,SourceParts.outer,Source.intRange?,abi,
      kernel,sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
      ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,
      natLt,numericLt,integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,
      adapted,SourceBody.install,dot,model,FP.ScalarReduction.algebra,algebraOf,dotSpec,format,
      State.setReg,he]

theorem body_safe (r : Rounding) (plans : Plans) (starts lengths adapters : MetadataWidth) (add : Bool)
    (p : KernelArgs) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (SourceParts.body (abi starts lengths adapters add) p) s ↔
      Safety.traceSafeList (adapted r plans) bounds (SourceParts.body (abi starts lengths adapters add) p) s := by
  rw [SourceParts.body_same_ABI]
  cases he:(p.inner%16==0) <;> cases add <;>
    simp (maxSteps := 1600000) [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
      Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
      Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas, SourceParts.body,SourceParts.loopParts,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
      SourceParts.thenBody,SourceParts.outer,Source.intRange?,abi,
      kernel,sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
      ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,
      natLt,numericLt,integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,
      adapted,SourceBody.install,dot,model,FP.ScalarReduction.algebra,algebraOf,dotSpec,format,
      State.setReg,he]

#axiomsClean dot_support
#axiomsClean body_run
#axiomsClean body_safe
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
