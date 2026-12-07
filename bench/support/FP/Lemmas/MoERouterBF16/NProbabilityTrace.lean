import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import VeriTile.Triton.Float.StructuralSafety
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
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NMatrixTrace
import bench.support.FP.Lemmas.MoERouterBF16.NRouteLoop
import bench.support.FP.Lemmas.MoERouterBF16.NRouteMemory
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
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
end VeriTile.Triton.FP.MoETopKRenorm.OnN

