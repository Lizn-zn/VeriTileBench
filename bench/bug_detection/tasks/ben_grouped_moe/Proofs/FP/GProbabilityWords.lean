import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GProbabilityTrace
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GScalar

/-! The routing weights in the backend that rounds to nearest. The selected
scores are `1` (expert 5) and five times `1/2`, which sum to `7/2`. The original
normalises and scales in fp32 and rounds once to bf16: `207/256` for slot 0 and
`207/512` for the other slots. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false

/-- The bf16 routing weight of a slot. -/
def weightReal (slot : Nat) : ℝ := if slot = 0 then 207 / 256 else 207 / 512

def weight16 (slot : Nat) : Ext := Ext.fin (weightReal slot)

/-- The sum of the selected scores. -/
theorem top_sum : ∑ k : Fin 6, topReal k.val = 7 / 2 := by
  simp [Fin.sum_univ_succ, topReal]; norm_num

/-- A weight before its only rounding. -/
def exactWeight (slot : Nat) : ℝ := topReal slot / ((∑ k : Fin 6, topReal k.val) + 0.00000000000000000001) * 2.826

theorem exact_weight (slot : Nat) : nearestIn f8 (exactWeight slot) = Ext.fin (weightReal slot) := by
  by_cases first : slot = 0
  · have value : exactWeight slot = 1 / (7 / 2 + 0.00000000000000000001) * 2.826 := by
      rw [exactWeight, top_sum]; simp [topReal, first]
    have two : (2 : ℝ) ^ (-8 : ℤ) = 1 / 256 := by norm_num
    have h := near8_at (-1) 207 (x := exactWeight slot) (by norm_num) (by norm_num)
      (by rw [value]; norm_num) (by rw [value]; norm_num)
      (by rw [value, show ((-1 : ℤ) - 7) = -8 by norm_num, two, abs_lt]; constructor <;> norm_num)
    rw [h, show ((-1 : ℤ) - 7) = -8 by norm_num, two]; simp [weightReal, first]; norm_num
  · have value : exactWeight slot = 1 / 2 / (7 / 2 + 0.00000000000000000001) * 2.826 := by
      rw [exactWeight, top_sum]; simp [topReal, first]
    have two : (2 : ℝ) ^ (-9 : ℤ) = 1 / 512 := by norm_num
    have h := near8_at (-2) 207 (x := exactWeight slot) (by norm_num) (by norm_num)
      (by rw [value]; norm_num) (by rw [value]; norm_num)
      (by rw [value, show ((-2 : ℤ) - 7) = -9 by norm_num, two, abs_lt]; constructor <;> norm_num)
    rw [h, show ((-2 : ℤ) - 7) = -9 by norm_num, two]; simp [weightReal, first]; norm_num

theorem top_kept (slot : Nat) : nearestIn f24 (topReal slot) = Ext.fin (topReal slot) := by
  unfold topReal
  split_ifs
  · exact one24
  · exact near24 1 (-1) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

theorem constant_top (rest : Algebra Ext) (s : State Ext) (routed : Routed s.mem 6) :
    topValues rest s.mem=fun i=>Ext.fin (topReal i.2.1.val) := by
  funext i
  unfold topValues topValuesWith
  rw [routed.score i.1 i.2.1.val i.2.1.isLt,read_word]
  exact (back_load _).trans (top_kept _)

theorem probability_word (rest : Algebra Ext) (s : State Ext)
    (routed : Routed s.mem 6) (i : TileIndex [16,6]) :
    normalizedWeight rest Bool.false s.mem i = value16 (weight16 i.2.1.val) := by
  have top : topValuesWith (profile rest) s.mem = fun i => Ext.fin (topReal i.2.1.val) := constant_top rest s routed
  have total : back.reduceSum p32 (shape := [16,6]) 1 Bool.true (fun i => Ext.fin (topReal i.2.1.val))
      (i.1, 0, PUnit.unit) = Ext.fin (∑ k : Fin 6, topReal k.val) :=
    sum_row _ _ _ fun _ => rfl
  have positive : (∑ k : Fin 6, topReal k.val) + 0.00000000000000000001 ≠ 0 := by
    rw [top_sum]; norm_num
  unfold normalizedWeight normalizedWeightWith narrowProbability scaledProbability normalizeTop
  rw [top]
  simp only [Bool.false_eq_true, if_false, total, back_literal, back_add, back_div _ _ positive,
    back_mul, back_cast16]
  exact exact_weight i.2.1.val

theorem zero_literal (rest : Algebra Ext) :
    (profile rest).literal none .real 0=value32 zero32 :=
  (back_literal_none 0).trans (nearestIn_zero _)

theorem zero_tile (rest : Algebra Ext) (i : TileIndex [16,2048]) : zerosTile rest i=value16 zero16 := by
  simp only [zerosTile,zerosWith]
  rw [zero_literal, back_cast16, nearestIn_zero]

end
end VeriTile.Triton.FP.GroupedMoE.OnG
