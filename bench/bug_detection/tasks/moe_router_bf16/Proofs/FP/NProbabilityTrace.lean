import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NRouteLoop
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NMatrixTrace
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
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityTrace
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


theorem probability_safe (M : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (hs : 96≤bounds "route_score") (hp : 96≤bounds "route_prob") (hy : 32768≤bounds "out")
    (s : State Ext) (ready : Axes s) :
    Safety.traceSafeList M bounds (probabilityCode candidate) s := by
  cases candidate
  all_goals
    simp [probabilityCode,program,source,ComputeKernel.surfaceBody,
      VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
      VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.candidate,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
      Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
      State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
      Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
      ready.tokens,ready.hidden,ready.slots]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hs)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hy)

theorem probability_run (M : Algebra Ext) (candidate : Bool) (s : State Ext) (ready : Axes s) :
    run M (probabilityCode candidate) s=some (probabilityState M candidate s) := by
  cases candidate
  all_goals
    simp [probabilityCode,program,source,ComputeKernel.surfaceBody,
      VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
      VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.candidate,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
      bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
      State.scatter_regs,store,ready.tokens,ready.hidden,ready.slots,probabilityState,probabilityRegs,matrixScatter,
      normalizedWeightWith,topValuesWith,normalizeTop,scaledProbability,narrowProbability,zerosWith,
      toFloat,ofFloat,Function.comp_apply,TileShape.insertAxisIndex] <;> rfl

def probStage (M : Algebra Ext) (candidate : Bool) (s : State Ext) (ready : Axes s) :
    {t : State Ext // run M (probabilityCode candidate) s=some t} :=
  ⟨probabilityState M candidate s, probability_run M candidate s ready⟩

theorem probability_mem_generic (M : Algebra Ext) (candidate : Bool) (s : State Ext)
    (ready : Axes s) :
    (probStage M candidate s ready).val.mem=
      (matrixScatter "out" (fun i=>Cell.mk .bf16 (zerosWith M i))
        (matrixScatter "route_prob" (fun i=>Cell.mk .bf16 (normalizedWeightWith M candidate s.mem i)) s)).mem := by
  simp only [probStage,probabilityState,matrixScatter,FP.SiluExpansion.scatter_memory]
  have frames : (probabilityRegs M candidate s).mem=s.mem := by
    cases candidate <;> rfl
  rw [frames]

theorem probability_memory (rest : Algebra Ext) (candidate : Bool) (s : State Ext) (ready : Axes s) :
    (probStage (profile rest) candidate s ready).val.mem=
      (matrixScatter "out" (fun i=>Cell.mk .bf16 (zerosTile rest i))
        (matrixScatter "route_prob" (fun i=>Cell.mk .bf16 (normalizedWeight rest candidate s.mem i)) s)).mem :=
  probability_mem_generic (profile rest) candidate s ready

section
attribute [local irreducible] probStage matrixScatter

theorem probability_frame (rest : Algebra Ext) (candidate : Bool) (s : State Ext) (ready : Axes s)
    (r : RegionName) (i : Nat) (hout : r ≠ "out") (hprob : r ≠ "route_prob") :
    (probStage (profile rest) candidate s ready).val.mem r i=s.mem r i :=
  probability_scatter_frame s (fun i => Cell.mk .bf16 (zerosTile rest i))
    (fun i => Cell.mk .bf16 (normalizedWeight rest candidate s.mem i)) _
    (probability_memory rest candidate s ready) r i hout hprob
end

theorem probability_axes (rest : Algebra Ext) (candidate : Bool) (s : State Ext) (ready : Axes s) :
    Axes (probStage (profile rest) candidate s ready).val := by
  cases candidate <;> constructor <;>
    simp [probStage,probabilityState,probabilityRegs,matrixScatter,State.setReg,State.scatter_regs,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN

