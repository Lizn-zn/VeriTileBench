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
import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbability
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
/-! `moe_topk_renorm_skipped` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds. The router is zero, so
every routing score is `1/2` and each token selects experts 0 to 5. Only
expert 0 has nonzero weights, and its output in column 0 is `unit = silu(1)`.
The original scales it by the renormalised weight `1/2 / (3 + ε) · 2.826`,
the candidate by the raw `1/2 · 2.826`. -/
namespace VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact

open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000

theorem bounded_zero : Bounded (Ext.fin 0) := ⟨0, rfl, by norm_num [standardBound]⟩
theorem bounded_one : Bounded (Ext.fin 1) := ⟨1, rfl, by norm_num [standardBound]⟩

theorem bounded_x (off : Nat) : Bounded (xWord off) := by
  unfold xWord; split_ifs
  · exact bounded_one
  · exact bounded_zero

theorem bounded_single (off : Nat) : Bounded (singleWord one16 off) := by
  unfold singleWord; split_ifs
  · exact bounded_one
  · exact bounded_zero

end
end VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded


namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded (bounded_x bounded_zero bounded_single)

theorem standard_inputs : StandardInputs (interface Ext) vals := by
  intro i j _
  fin_cases i
  · exact bounded_x _
  · exact bounded_zero
  · exact bounded_single _
  · exact bounded_single _
  · exact bounded_single _
  · exact bounded_zero
  · exact bounded_zero
  · exact bounded_zero

end VeriTile.Triton.FP.MoETopKRenorm.OnExt
