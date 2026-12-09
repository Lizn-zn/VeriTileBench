import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


def topValuesWith (M : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [16,6] :=
  fun i=>M.fp32Load ((mem "route_score" (i.1.val*6+i.2.1.val)).read .real)

def topValues (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :=
  topValuesWith (profile rest) mem

def normalizeTop (M : Algebra Ext) (scores : Values Ext .real [16,6]) : Values Ext .real [16,6] :=
  let sums := M.reduceSum p32 (shape:=[16,6]) 1 Bool.true scores
  fun i=>M.binary p32 .real .div (scores i) (M.binary p32 .real .add
    (sums (i.1,0,PUnit.unit)) (M.literal p32 .real 0.00000000000000000001))

def scaledProbability (M : Algebra Ext) (scores : Values Ext .real [16,6]) : Values Ext .real [16,6] :=
  fun i=>M.binary p32 .real .mul (scores i) (M.literal p32 .real 2.826)

def narrowProbability (M : Algebra Ext) (v : Values Ext .real [16,6]) : Values Ext .bf16 [16,6] :=
  fun i=>M.cast none .real .bf16 (v i)

def normalizedWeightWith (M : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .bf16 [16,6] :=
  let scores := topValuesWith M mem
  narrowProbability M (scaledProbability M (if candidate then scores else normalizeTop M scores))

def normalizedWeight (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext) :=
  normalizedWeightWith (profile rest) candidate mem

def zerosWith (M : Algebra Ext) : Values Ext .bf16 [16,2048] :=
  fun _=>M.cast none .real .bf16 (M.literal none .real 0)

def zerosTile (rest : Algebra Ext) := zerosWith (profile rest)

def probabilityRegs (M : Algebra Ext) (candidate : Bool) (s : State Ext) : State Ext :=
  let scores := topValuesWith M s.mem
  let loaded := s.setReg "top" .real [16,6] scores
  let top := if candidate then scores else normalizeTop M scores
  let adjusted := if candidate then loaded else loaded.setReg "top" .real [16,6] top
  let prob := scaledProbability M top
  let wide := adjusted.setReg "prob" .real [16,6] prob
  wide.setReg "prob" .bf16 [16,6] (narrowProbability M prob)

def probabilityState (M : Algebra Ext) (candidate : Bool) (s : State Ext) : State Ext :=
  matrixScatter "out" (fun i=>Cell.mk .bf16 (zerosWith M i))
    (matrixScatter "route_prob" (fun i=>Cell.mk .bf16 (normalizedWeightWith M candidate s.mem i))
      (probabilityRegs M candidate s))

section
theorem probability_scatter_frame (s : State Ext)
    (zeros : TileIndex [16,2048] → Cell Ext) (weights : TileIndex [16,6] → Cell Ext)
    (mem : RegionName → Nat → Cell Ext)
    (written : mem = (matrixScatter "out" zeros (matrixScatter "route_prob" weights s)).mem)
    (r : RegionName) (i : Nat) (hout : r ≠ "out") (hprob : r ≠ "route_prob") :
    mem r i = s.mem r i := by
  calc
    mem r i = (matrixScatter "out" zeros (matrixScatter "route_prob" weights s)).mem r i :=
      congrArg (fun cell => cell r i) written
    _ = (matrixScatter "route_prob" weights s).mem r i := matrixScatter_frame zeros _ i hout
    _ = s.mem r i := matrixScatter_frame weights s i hprob

end

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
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
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

