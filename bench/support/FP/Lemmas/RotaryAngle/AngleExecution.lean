import bench.support.FP.Lemmas.RotaryPair.Execution
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import VeriTile.Triton.DSL.PythonConstants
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
import bench.support.FP.Lemmas.RotaryPair.WitnessWords
import bench.support.FP.Lemmas.RotaryPair.Source
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RotaryAngle.AngleSource
set_option autoImplicit false
namespace VeriTile.Triton.FP.RotaryAngle
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (Carrier)
noncomputable section
set_option maxRecDepth 13000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

def execution (M : Algebra Carrier) (v : Variant) (rows sequence : Nat) (s : State Carrier) :
    {t : State Carrier // run M (source v rows sequence).surfaceBody s = some t} := by
  cases v
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, RotaryPair.referenceBody, newThetaBody, narrowFrequencyBody, halfAngleBody,
      ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg,
      numericEq, numericLt, natLt, integralMod, integralFloorDiv, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl

#axiomsClean execution
end
end VeriTile.Triton.FP.RotaryAngle

