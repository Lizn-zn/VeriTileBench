import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.Lemmas.MoEPacked.Source
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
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
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NPackLoop
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
import bench.support.FP.Lemmas.MoEPacked.NToken
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NMatrixTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityWords
import bench.support.FP.Lemmas.MoERouterBF16.NRouteLoop
import bench.support.FP.Lemmas.MoERouterBF16.NRouteMemory
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 19000
set_option maxHeartbeats 8500000

theorem guard_eval (M : Algebra Ext) (count branch : Nat) (s : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>count)) :
    FP.Structural.evalOp M none (countGuard branch) s=some (fun _=>decide (count=branch)) := by
  simp [countGuard,countGuardKernel,ComputeKernel.surfaceBody,evalOp_unfold,Option.bind,
    numericEq,current]
  rfl

theorem guard_safe (M : Algebra Ext) (branch : Nat) (b : RegionName→Nat) (s : State Ext) :
    Safety.safeOp M none b s (countGuard branch) := by
  simp [countGuard,countGuardKernel,ComputeKernel.surfaceBody,Safety.safeOp.eq_def]

theorem skip_branch (M : Algebra Ext) (b : RegionName→Nat) (count width : Nat)
    (code : List ComputeStmt) (s : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>count)) (different : count≠width) :
    Trace M b [.ifThen (countGuard width) code] s s := by
  have known := guard_eval M count width s current
  simp only [decide_eq_false different] at known
  constructor
  · simp [run,step,known,Option.bind]
  · simp [Safety.traceSafeList,Safety.stepSafe,guard_safe,known,step,Option.bind]

theorem take_branch (M : Algebra Ext) (b : RegionName→Nat) (width : Nat)
    (code : List ComputeStmt) (s t : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>width)) (executed : Trace M b code s t) :
    Trace M b [.ifThen (countGuard width) code] s t := by
  have known := guard_eval M width width s current
  simp only [decide_eq_true rfl] at known
  constructor
  · simp [run,step,known,Option.bind,executed.ran]
  · rw [Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,guard_safe,known] using executed.safe
    · intro _ _
      simp

theorem skip_mapped (M : Algebra Ext) (b : RegionName→Nat) (packed : Bool)
    (tokens count : Nat) (entries : List Nat) (s : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>count))
    (different : ∀ i∈entries, count≠i+2) :
    Trace M b (entries.map (fun i => .ifThen (countGuard (i+2)) (projectionCode packed tokens (i+2)))) s s := by
  induction entries with
  | nil =>
    constructor <;> simp [run,Safety.traceSafeList]
  | cons first rest ih =>
    have one := skip_branch M b count (first+2) (projectionCode packed tokens (first+2)) s current
      (different first (by simp))
    have tail := ih (fun i present=>different i (by simp [present]))
    exact one.concat tail

theorem no_selected_branch (M : Algebra Ext) (b : RegionName→Nat) (packed : Bool)
    (tokens : Nat) (s : State Ext) (current : s.regs .nat [] "count"=some (fun _=>0)) :
    Trace M b (projections packed tokens) s s := by
  have first := skip_branch M b 0 1 (firstProjection packed tokens) s current (by decide)
  have tail := skip_mapped M b packed tokens 0 (List.range (tokens-1)) s current (fun i _=>by omega)
  exact first.concat tail

theorem full_selected_branch (M : Algebra Ext) (b : RegionName→Nat) (packed : Bool)
    (tokens : Nat) (many : 1<tokens) (s t : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>tokens))
    (executed : Trace M b (projectionCode packed tokens tokens) s t) :
    Trace M b (projections packed tokens) s t := by
  have first := skip_branch M b tokens 1 (firstProjection packed tokens) s current (by omega)
  have tail := skip_mapped M b packed tokens tokens (List.range (tokens-2)) s current (fun i inside=>by
    have h := List.mem_range.mp inside
    omega)
  have last := take_branch M b tokens (projectionCode packed tokens tokens) s t current executed
  have len : tokens-1=(tokens-2)+1 := by omega
  have width : tokens-2+2=tokens := by omega
  simpa only [projections,len,List.range_succ,List.map_append,List.map_cons,List.map_nil,width,
    List.singleton_append,List.cons_append] using first.concat (tail.concat last)

#axiomsClean full_selected_branch
#axiomsClean no_selected_branch
end
end VeriTile.Triton.FP.MoEPacked.OnN

