import bench.support.FP.Lemmas.RotaryPair.RoundedGeneric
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
import bench.support.FP.Lemmas.RotaryPair.Execution
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.RotaryPair.WitnessWords
import bench.support.FP.Lemmas.RotaryPair.Output
import bench.support.FP.Lemmas.RotaryPair.Safety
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
import bench.support.FP.Lemmas.RotaryAngle.AngleExecution
import bench.support.FP.Lemmas.RotaryAngle.AngleOutput
import bench.support.FP.Lemmas.RotaryAngle.AngleSafety
import bench.support.FP.Lemmas.RotaryAngle.AngleSource
set_option autoImplicit false
/-! The angle-variant RoPE execution, output and safety lemmas for an arbitrary
carrier. The proofs are those of `AngleExecution`, `AngleOutput` and
`AngleSafety`; nothing in them depends on the carrier. -/
namespace VeriTile.Triton.FP.RotaryAngle.Generic
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (offset matrix_bound)
open VeriTile.Triton.FP.RotaryAngle (Variant source newThetaBody narrowFrequencyBody halfAngleBody theta)
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 16000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1500
variable {α : Type} [Inhabited α]

def execution (M : Algebra α) (v : Variant) (rows sequence : Nat) (s : State α) :
    {t : State α // run M (source v rows sequence).surfaceBody s = some t} := by
  cases v
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, RotaryPair.referenceBody, newThetaBody, narrowFrequencyBody, halfAngleBody,
      ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg,
      numericEq, numericLt, natLt, integralMod, integralFloorDiv, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl


def scaledExponent (M : Algebra α) (j : Nat) : α :=
  M.binary (some .fp64) .real .div
    (M.binary (some .fp64) .real .mul
      (M.literal (some .fp64) .real (-2.0))
      (M.cast (some .fp64) .real .real (M.fromNat (some .fp32) (j%64))))
    (M.literal (some .fp64) .real 128.0)

def frequency (M : Algebra α) (v : Variant) (j : Nat) : α :=
  let p := some ComputeDType.fp64
  let exponent := scaledExponent M j
  let q := some ComputeDType.fp32
  let raw := M.cast q .real .real (M.binary p .real .pow (M.literal p .real (theta v)) exponent)
  match v with
  | .narrowFrequency => M.cast q .bf16 .real (M.cast q .real .bf16 raw)
  | _ => raw

def phase (M : Algebra α) (v : Variant) (sequence r j : Nat) : α :=
  let p := some ComputeDType.fp32
  let position := M.cast p .real .real (M.fromNat p (r%sequence))
  let angle := M.binary p .real .mul position (frequency M v j)
  match v with
  | .halfAngle => M.cast p .fp16 .real (M.cast p .real .fp16 angle)
  | _ => M.cast p .real .real (M.cast p .real .real angle)

def scalarResult (M : Algebra α) (v : Variant) (sequence : Nat) (s : State α)
    (r j : Nat) : α :=
  let p := some ComputeDType.fp32
  let angle := phase M v sequence r j
  let cosine := M.cast none .real .bf16 (M.unary p .cos angle)
  let sine := M.cast none .real .bf16 (M.unary p .sin angle)
  let x := M.cast none .bf16 .bf16 (RotaryPair.Generic.inputAt s r j)
  let z := M.cast none .bf16 .bf16 (RotaryPair.Generic.inputAt s r (if j<64 then j+64 else j-64))
  let z := if j<64 then M.unary none (.neg .bf16) z else z
  M.cast none .bf16 .bf16 (M.binary none .bf16 .add
    (M.binary none .bf16 .mul x cosine) (M.binary none .bf16 .mul z sine))

theorem execution_mem (M : Algebra α) (v : Variant) (rows sequence : Nat) (s : State α) :
    (execution M v rows sequence s).val.mem =
      ((TileShape.allIndices [rows,128]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16
          (scalarResult M v sequence s i.1.val i.2.1.val))) s).mem := by
  have fullWidth (j : Fin 128) : j.val < 128 := j.isLt
  cases v <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  all_goals
    simp only [offset, scalarResult, phase, theta, frequency, scaledExponent, RotaryPair.Generic.inputAt, bop, ofFloat, toFloat, integralMod,
      integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply,
      Nat.add_zero, Bool.false_eq_true, decide_eq_true_eq, fullWidth, if_true, ↓reduceIte, id_eq]

theorem output_cell (M : Algebra α) (v : Variant) (rows sequence : Nat) (s : State α)
    (i : TileIndex [rows,128]) :
    (execution M v rows sequence s).val.mem "out" (offset i) =
      Cell.mk .bf16 (scalarResult M v sequence s i.1.val i.2.1.val) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows = TileShape.linearIndex [rows,128] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,128]


theorem safe (M : Algebra α) (v : Variant) (rows sequence : Nat)
    (b : RegionName → Nat) (q : rows*128 ≤ b "q") (y : rows*128 ≤ b "out") (s : State α) :
    Safety.traceSafeList M b (source v rows sequence).surfaceBody s := by
  have reading (r : Fin rows) (j : Fin 128) : r.val*128+j.val < b "q" :=
    Nat.lt_of_lt_of_le (matrix_bound r j) q
  have peer (r : Fin rows) (j : Fin 128) : r.val*128+(if j.val<64 then j.val+64 else j.val-64) < b "q" :=
    reading r ⟨(if j.val<64 then j.val+64 else j.val-64),(RotaryPair.rotation_peer_bound .reference j)⟩
  have writing (r : Fin rows) (j : Fin 128) : r.val*128+j.val < b "out" :=
    Nat.lt_of_lt_of_le (matrix_bound r j) y
  cases v <;> simp [source, RotaryPair.referenceBody, newThetaBody, narrowFrequencyBody, halfAngleBody, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr,
    Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask, Safety.addressSafe,
    Safety.maskActive, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop,
    numericEq, numericLt, natLt, integralMod, integralFloorDiv, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, TileShape.dropInsertedIndex]
  all_goals simp only [Safety.safeOp.eq_def, true_and, and_true]
  all_goals exact ⟨reading,fun r j => peer r j,reading,writing⟩


end
end VeriTile.Triton.FP.RotaryAngle.Generic

