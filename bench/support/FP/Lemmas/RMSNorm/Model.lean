import bench.support.FP.Lemmas.RMSNorm.Source
import Mathlib.Data.Real.Sqrt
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
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 12000000

abbrev Carrier := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value16
abbrev value32 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value32

def x16 : FP.Value .bf16 := FP.Value.ofBits .bf16 0x4300
def square : FP.Value .fp32 := FP.Value.ofBits .fp32 0x46800000
def width32 : FP.Value .fp32 := FP.Value.ofBits .fp32 0x45000000
def invRMS : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3c000000
def eps32 : FP.Value .fp32 := FP.round .fp32 .ieeeValue ((1 : Rat)/1000000)
def weight32 : FP.Value .fp32 := FP.Value.ofBits .fp32 0x49800000
/-- The only reciprocal square root reached on the witness is at 2^14,
whose exact reciprocal square root is the representable word 2^-7. -/
def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph.model rest
  {base with
    literal := fun p d x =>
      if x=2048 then value32 width32
      else if x=(0.000001 : ℝ) then value32 eps32
      else base.literal p d x
    unary := fun p op a => match op with
      | .rsqrt => if a.2=square then value32 invRMS else base.unary p .rsqrt a
      | _ => base.unary p op a }

/-- Keep the reduction in source order while exposing a small kernel-computable interval. -/
theorem foldl_finRange_val {α : Type} (n : Nat) (step : α → Nat → α) (init : α) :
    (List.finRange n).foldl (fun carry i => step carry i.val) init =
      (List.range' 0 n).foldl step init := by
  rw [← List.foldl_map]
  congr 1
  apply List.ext_getElem
  · simp
  · intro i left right
    simp

theorem width_literal (rest : Algebra Carrier) :
    (model rest).literal (some .fp32) .real 2048 = value32 width32 := by simp [model]

theorem eps_literal (rest : Algebra Carrier) :
    (model rest).literal (some .fp32) .real 0.000001 = value32 eps32 := by
  norm_num [model]

#axiomsClean width_literal
#axiomsClean eps_literal
end
end VeriTile.Bench.Lemmas.RMSNorm.SourceGraph

