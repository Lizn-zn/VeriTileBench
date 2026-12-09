import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


def setupStage (M : Algebra Ext) (s : State Ext) :
    {t : State Ext // run M setupCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [setupCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind]
  rfl

theorem setup_memory (M : Algebra Ext) (s : State Ext) : (setupStage M s).val.mem=s.mem := rfl

theorem setup_axes (M : Algebra Ext) (s : State Ext) : Axes (setupStage M s).val := by
  constructor <;> simp [setupStage,State.setReg]

alias setup_safe := VeriTile.Triton.FP.MoETopKRenorm.OnExt.setup_safe

def scoreStage (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    {t : State Ext // run (profile rest) scoreCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [scoreCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.tokens,ready.hidden,ready.experts,dot32_available]
  rfl

theorem score_memory (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    (scoreStage rest s ready).val.mem=s.mem := rfl

theorem score_registers (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    RoutingRegisters (scoreStage rest s ready).val (scores rest s.mem) := by
  constructor
  · constructor <;> simp [scoreStage,State.setReg,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]
  · simp [scoreStage,State.setReg,xValues,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,bop] <;> rfl
  · simp [scoreStage,State.setReg,scores,xValues,widenX,routerValues,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,bop,Function.comp_apply] <;> rfl

theorem score_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hr : 262144≤bounds "router") (s : State Ext) (ready : Axes s) :
    Safety.traceSafeList (profile rest) bounds scoreCode s := by
  simp [scoreCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokens,ready.hidden,ready.experts,dot32_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hr)

theorem score_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (r : Fin 16) (c : Fin 128) :
    scores rest mem (r,c,PUnit.unit)=value32 half32 := by
  have left (i : Fin 2048) : widenX (profile rest) mem (r,i,PUnit.unit)=Ext.fin (if i.val=0 then 1 else 0) := by
    simp only [widenX,x_lane mem sample r i]
    split_ifs <;> exact VeriTile.Bench.RoundedExt.Single.back_widen _ _
  have right (i : Fin 2048) : (profile rest).cast p32 .real .real
      (routerValues (profile rest) mem (i,c,PUnit.unit))=Ext.fin 0 := by
    rw [router_lane rest mem sample (i,c,PUnit.unit)]
    exact VeriTile.Bench.RoundedExt.Single.back_widen _ _
  have out := dot32_zero (widenX (profile rest) mem)
    (fun i=>(profile rest).cast p32 .real .real (routerValues (profile rest) mem i)) r c
    (fun i=>if i.val=0 then 1 else 0) left right (fun i => by
      show VeriTile.Bench.RoundedExt.nearestIn ⟨11, 127, -150⟩ (if i.val=0 then (1:ℝ) else 0) =
        Ext.fin (if i.val=0 then 1 else 0)
      by_cases h : i.val=0
      · rw [if_pos h]
        have one := VeriTile.Bench.RoundedExt.Single.nearestIn_rep ⟨11, 127, -150⟩ (by norm_num) 1 0
          (by norm_num) (by simp [VeriTile.Bench.RoundedExt.Format.jmin]) (by norm_num)
        simpa using one
      · rw [if_neg h]
        exact VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)
  show (profile rest).unary p32 .sigmoid ((profile rest).cast p32 .real .real (dot32 (widenX (profile rest) mem)
      (fun i=>(profile rest).cast p32 .real .real (routerValues (profile rest) mem i)) (r,c,PUnit.unit)))=_
  rw [out,VeriTile.Bench.RoundedExt.Single.back_widen]
  exact sigmoid_zero rest

theorem initial_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) :
    scores rest mem=remainingWords 0 := by
  funext p
  rcases p with ⟨r,c,t⟩
  cases t
  rw [score_words rest mem sample]
  show value32 half32=(if c.val<0 then inf32 else half32)
  rw [if_neg (Nat.not_lt_zero _)]


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN

