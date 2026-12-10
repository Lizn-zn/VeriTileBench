import bench.tritonbench_g.softmax_triton2.Proofs.RoundedGuards
namespace VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt GuardedReciprocal
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def actualOriginal (M : Algebra Ext)
    (out inp : RegionName) (ib ob ir ic orow oc n B : Nat) (hB : 0 < B) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M
      (softmax_kernel out inp ib ob ir ic orow oc n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [FP.Structural.exec,softmax_kernel,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,numericLe,numericEq,natLt,bop,
    TileShape.axisDim,hB,Option.bind,Function.comp_def,ComputeDType.eraseDType]
  rfl

def actualCandidate (r : Rounding) (plans : Plans) (out inp : RegionName)
    (ib ob ir ic orow oc n B : Nat) (hB : 0 < B) (s : State Ext) :
    {t : State Ext // exec (model r plans)
      (guarded_reciprocal_kernel out inp ib ob ir ic orow oc n B) s = some t} := by
  classical
  let M:=model r plans
  have finite (precision : FinitePrecision) : M.isFinite precision=some Ext.isFin := rfl
  have le (precision : Option ComputeDType) (dtype : FloatDType) : M.compareLe precision dtype=some Ext.le := rfl
  change { t : State Ext // exec M (guarded_reciprocal_kernel out inp ib ob ir ic orow oc n B) s=some t }
  let num := SoftmaxTriton1.Rewrite.numeratorValue M inp ib ir ic n B s
  let den := SoftmaxTriton1.Rewrite.denominatorValue M inp ib ir ic n B s
  by_cases hc : TileShape.discreteBoolSum ⟨0,by simp⟩ Bool.false
      (fun i => (num i).isFin) PUnit.unit = B
  all_goals by_cases hf : den.isFin = Bool.true
  all_goals by_cases hz : (M.literal none .real 1).le den = Bool.true
  all_goals
    refine ⟨?_,?_⟩
    swap
    dsimp [num,den,SoftmaxTriton1.Rewrite.numeratorValue,
      SoftmaxTriton1.Rewrite.denominatorValue] at hc hf hz
    simp [FP.Structural.exec,guarded_reciprocal_kernel,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,natLt,bop,
      TileShape.axisDim,hB,Option.bind,Function.comp_def,ComputeDType.eraseDType,
      numericEq,numericLe,numericLt,finite,le,show (1.0 : ℝ) = 1 by norm_num,hc,hf,hz]
    rfl

#axiomsClean actualOriginal
#axiomsClean actualCandidate
end
end VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
