import bench.tritonbench_g.softmax_triton3.Proofs.RoundedGuards
namespace VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.SoftmaxTriton2.GuardedReciprocal
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def actualOriginal (M : Algebra Ext)
    (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool)
    (hB : 0 < B) (s : State Ext) :
    {t : State Ext // exec M
      (softmax_kernel out inp mask stride n B hasMask) s = some t} := by
  cases hasMask
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [FP.Structural.exec,softmax_kernel,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,natLt,bop,
      TileShape.axisDim,hB,Option.bind,Function.comp_def,ComputeDType.eraseDType]
    rfl

/-- Every mask selection and every runtime fast/fallback guard case succeeds.
Explicit FP32 casts and their positions are retained in both sources. -/
def actualCandidate (r : Rounding) (plans : Plans) (out inp mask : RegionName)
    (stride n B : Nat) (hasMask : Bool) (hB : 0 < B) (s : State Ext) :
    {t : State Ext // exec (model r plans)
      (guarded_reciprocal_kernel out inp mask stride n B hasMask) s = some t} := by
  classical
  let M:=model r plans
  have finite (precision : FinitePrecision) : M.isFinite precision=some Ext.isFin := rfl
  have le (precision : Option ComputeDType) (dtype : FloatDType) : M.compareLe precision dtype=some Ext.le := rfl
  change {t : State Ext // exec M (guarded_reciprocal_kernel out inp mask stride n B hasMask) s=some t}
  let num := Pair.numeratorValue M inp mask stride n B hasMask s
  let den := Pair.denominatorValue M inp mask stride n B hasMask s
  by_cases hc : TileShape.discreteBoolSum ⟨0,by simp⟩ Bool.false
      (fun i => (num i).isFin) PUnit.unit = B
  all_goals by_cases hf : den.isFin = Bool.true
  all_goals by_cases hz : (M.literal none .real 1).le den = Bool.true
  all_goals cases hasMask
  all_goals
    refine ⟨?_,?_⟩
    swap
    dsimp [num,den,Pair.numeratorValue,Pair.denominatorValue] at hc hf hz
    simp [FP.Structural.exec,guarded_reciprocal_kernel,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,natLt,bop,
      TileShape.axisDim,hB,Option.bind,Function.comp_def,ComputeDType.eraseDType,
      finite,le,numericEq,numericLe,ofFloat,toFloat,hc,hf,hz, show (1.0 : ℝ) = 1 by norm_num]
    rfl

#axiomsClean actualOriginal
#axiomsClean actualCandidate
end
end VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
