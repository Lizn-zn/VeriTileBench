import bench.support.FP.Lemmas.RMSNorm.Source
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import Mathlib.Data.Real.Sqrt
import bench.support.FP.Lemmas.RMSNorm.Model
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.SourceGraph
open VeriTile.Bench.Lemmas.RMSNorm VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier model value16 value32
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 12000000

def x32 : FP.Value .fp32 := FP.Value.ofBits .fp32 0x43000000
def totalSquare : FP.Value .fp32 := FP.Value.ofBits .fp32 0x4c000000
def expected (candidate : Bool) : FP.Value .bf16 :=
  if candidate then FP.Value.infinity .bf16 else FP.Value.ofBits .bf16 0x4980

theorem reciprocal_sqrt_exact : (1 : ℝ)/Real.sqrt 16384 = 1/128 := by
  have squareEq : (16384 : ℝ) = 128^2 := by norm_num
  rw [squareEq, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 128)]

theorem square_rational : square.toRat? = some 16384 := by decide +kernel
theorem reciprocal_rational : invRMS.toRat? = some (1/128) := by decide +kernel

theorem input_widens : FP.cast .fp32 .ieeeValue x16 = x32 := by decide +kernel
theorem input_square : FP.mul .ieeeValue x32 x32 = square := by decide +kernel
theorem width_divide : FP.div .ieeeValue totalSquare width32 = square := by decide +kernel
theorem epsilon_rounds_away : FP.add .ieeeValue square eps32 = square := by decide +kernel
theorem normalized_one : FP.mul .ieeeValue x32 invRMS = one32 := by decide +kernel

theorem foldl_interval_append {α : Type} (start left right : Nat)
    (step : α → Nat → α) (init : α) :
    (List.range' start (left + right)).foldl step init =
      (List.range' (start + left) right).foldl step ((List.range' start left).foldl step init) := by
  rw [← List.range'_append_1, List.foldl_append]

theorem columns_sum :
    (List.finRange 2048).foldl (fun acc _ => FP.add .ieeeValue acc square) zero32 = totalSquare := by
  let step := (fun carry (col : Nat) => FP.add .ieeeValue carry (square))
  rw [foldl_finRange_val 2048 step zero32]
  change (List.range' 0 2048).foldl step zero32 = totalSquare
  have prefix256 : (List.range' 0 256).foldl step zero32 = (FP.Value.ofBits .fp32 0x4a800000) := by
    decide +kernel
  have prefix512 : (List.range' 0 512).foldl step zero32 = (FP.Value.ofBits .fp32 0x4b000000) := by
    rw [foldl_interval_append 0 256 256, prefix256]
    change (List.range' 256 256).foldl step (FP.Value.ofBits .fp32 0x4a800000) = (FP.Value.ofBits .fp32 0x4b000000)
    decide +kernel
  have prefix768 : (List.range' 0 768).foldl step zero32 = (FP.Value.ofBits .fp32 0x4b400000) := by
    rw [foldl_interval_append 0 512 256, prefix512]
    change (List.range' 512 256).foldl step (FP.Value.ofBits .fp32 0x4b000000) = (FP.Value.ofBits .fp32 0x4b400000)
    decide +kernel
  have prefix1024 : (List.range' 0 1024).foldl step zero32 = (FP.Value.ofBits .fp32 0x4b800000) := by
    rw [foldl_interval_append 0 768 256, prefix768]
    change (List.range' 768 256).foldl step (FP.Value.ofBits .fp32 0x4b400000) = (FP.Value.ofBits .fp32 0x4b800000)
    decide +kernel
  have prefix1280 : (List.range' 0 1280).foldl step zero32 = (FP.Value.ofBits .fp32 0x4ba00000) := by
    rw [foldl_interval_append 0 1024 256, prefix1024]
    change (List.range' 1024 256).foldl step (FP.Value.ofBits .fp32 0x4b800000) = (FP.Value.ofBits .fp32 0x4ba00000)
    decide +kernel
  have prefix1536 : (List.range' 0 1536).foldl step zero32 = (FP.Value.ofBits .fp32 0x4bc00000) := by
    rw [foldl_interval_append 0 1280 256, prefix1280]
    change (List.range' 1280 256).foldl step (FP.Value.ofBits .fp32 0x4ba00000) = (FP.Value.ofBits .fp32 0x4bc00000)
    decide +kernel
  have prefix1792 : (List.range' 0 1792).foldl step zero32 = (FP.Value.ofBits .fp32 0x4be00000) := by
    rw [foldl_interval_append 0 1536 256, prefix1536]
    change (List.range' 1536 256).foldl step (FP.Value.ofBits .fp32 0x4bc00000) = (FP.Value.ofBits .fp32 0x4be00000)
    decide +kernel
  have prefix2048 : (List.range' 0 2048).foldl step zero32 = totalSquare := by
    rw [foldl_interval_append 0 1792 256, prefix1792]
    change (List.range' 1792 256).foldl step (FP.Value.ofBits .fp32 0x4be00000) = totalSquare
    decide +kernel
  exact prefix2048

theorem weight_outputs (candidate : Bool) :
    FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue
      (if candidate then VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph.asHalf weight32 else weight32) one32) =
        expected candidate := by
  cases candidate <;> decide +kernel

theorem rsqrt_word (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .rsqrt (value32 square) = value32 invRMS := by
  simp [model, value32, VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value32,
    VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.value32,
    VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.value32]

#axiomsClean reciprocal_sqrt_exact
#axiomsClean square_rational
#axiomsClean reciprocal_rational
#axiomsClean input_widens
#axiomsClean input_square
#axiomsClean width_divide
#axiomsClean epsilon_rounds_away
#axiomsClean normalized_one
#axiomsClean columns_sum
#axiomsClean weight_outputs
#axiomsClean rsqrt_word
end
end VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.SourceGraph

