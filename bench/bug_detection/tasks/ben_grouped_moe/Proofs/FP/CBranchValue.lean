import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CBranchFacts
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GExpertStep

/-! The value the width-16 branch writes to `out[0]` on the sample input.
The candidate visits experts `0, …, 5` in order, so `out[0]` goes
`0 → 2^-8 → 2^-7 → 2^-7 → 2^-7 → 2^-7 → 129/128`: the small contributions are
added before the large one and survive, where the original adds expert 5 first
and loses them to round-to-even. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 6300000
set_option linter.unusedSimpArgs false

/-- `out[0]` of the candidate after experts `0, …, n-1`. -/
def candReal (n : Nat) : ℝ := if n = 0 then 0 else if n = 1 then 1 / 256 else if n < 6 then 1 / 128 else 129 / 128

theorem cand_kept (n : Nat) : nearestIn f8 (candReal n) = Ext.fin (candReal n) := by
  unfold candReal
  split_ifs
  · exact nearestIn_zero _
  · exact near8 1 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact near8 1 (-7) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact near8 129 (-7) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

theorem pick_slot (expert : Nat) (inside : expert < 6) : pick (slotOf expert) = expert :=
  (pick_iff (slotOf expert) expert (by unfold slotOf; split <;> omega)).mpr ⟨inside, rfl⟩

theorem cand_step (expert : Nat) (inside : expert < 6) :
    nearestIn f8 (candReal expert + contribution (slotOf expert)) = Ext.fin (candReal (expert+1)) := by
  interval_cases expert
  · have v : candReal 0 + contribution (slotOf 0) = candReal 1 := by norm_num [candReal, contribution, slotOf]
    rw [v]; exact cand_kept 1
  · have v : candReal 1 + contribution (slotOf 1) = candReal 2 := by norm_num [candReal, contribution, slotOf]
    rw [v]; exact cand_kept 2
  · have v : candReal 2 + contribution (slotOf 2) = candReal 3 := by norm_num [candReal, contribution, slotOf]
    rw [v]; exact cand_kept 3
  · have v : candReal 3 + contribution (slotOf 3) = candReal 4 := by norm_num [candReal, contribution, slotOf]
    rw [v]; exact cand_kept 4
  · have v : candReal 4 + contribution (slotOf 4) = candReal 5 := by norm_num [candReal, contribution, slotOf]
    rw [v]; exact cand_kept 5
  · have v : candReal 5 + contribution (slotOf 5) = candReal 6 := by norm_num [candReal, contribution, slotOf]
    rw [v]; exact cand_kept 6

theorem dot_row (rest : Algebra Ext) {m k c : Nat} (x : Values Ext .bf16 [m,k+1])
    (w : Values Ext .bf16 [k+1,c]) (r : Fin m) (j : Fin c) (a b : ℝ)
    (hx : ∀ i : Fin (k+1), x (r,i,PUnit.unit) = singleWord (Ext.fin a) i.val)
    (hm : ∀ i : Fin (k+1), w (i,j,PUnit.unit) = singleWord (Ext.fin b) i.val)
    (r24 : nearestIn f24 (a * b) = Ext.fin (a * b)) :
    dotOutput rest x w (r,j,PUnit.unit) = nearestIn f8 (a * b) := by
  have h := dot16_first rest x w r j (fun i => if i.val = 0 then a else 0) (fun i => if i.val = 0 then b else 0)
    (fun i => (hx i).trans (single_fin a _)) (fun i => (hm i).trans (single_fin b _))
    (by simpa using r24) (by intro t; simp)
  simp only [Fin.val_zero, if_true] at h
  unfold dotOutput
  rw [h, back_cast16]

theorem branch_x (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i) (i : Fin 2048) :
    branchInput mem (0,i,PUnit.unit)=singleWord (Ext.fin 1) i.val := by
  have lane : (0 : Fin 16).val*2048+i.val=i.val := by simp
  have small : i.val%2048=i.val := Nat.mod_eq_of_lt i.isLt
  simp only [branchInput,offset_linear mem tokens,lane,sample.token,read_word,xWord,small,singleWord]

theorem branch_first (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (zone : RegionName)
    (sample : SampleMemory mem) (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i)
    (atInput : ∀ off, mem zone off=Cell.mk .bf16 (value16 (gateWord off)))
    (expert : Nat) (j : Fin 640) :
    dotOutput rest (branchInput mem) (gateInput mem zone expert) (0,j,PUnit.unit)=
      Ext.fin (if j.val=0 then 1 else 0) := by
  have h := dot_row rest (k := 2047) (branchInput mem) (gateInput mem zone expert) 0 j 1
    (if j.val=0 then 1 else 0) (branch_x mem sample tokens)
    (fun i => (gate_sparse mem zone atInput expert i j).trans (by rw [choose_fin]))
    (by rw [one_mul]; exact keep_choice f24 (j.val=0) 1 one24)
  rw [one_mul, keep_choice f8 (j.val=0) 1 one8] at h
  exact h

theorem branch_activation_sparse (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i)
    (expert : Nat) (j : Fin 640) :
    branchActivation rest mem expert (0,j,PUnit.unit)=singleWord (Ext.fin unit) j.val := by
  unfold branchActivation
  rw [branch_first rest mem "gate" sample tokens sample.gate, branch_first rest mem "up" sample tokens sample.up,
    activation_pair, single_fin]

theorem branch_word (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i) (expert : Nat) :
    branchValue rest mem expert (0,0,PUnit.unit)=Ext.fin (yReal expert) := by
  have h := dot_row rest (k := 639) (branchActivation rest mem expert) (downInput mem expert)
    0 (0 : Fin 2048) unit (downReal expert)
    (branch_activation_sparse rest mem sample tokens expert)
    (fun j => down_sparse mem sample expert j)
    (product_kept expert)
  unfold branchValue
  rw [h, y_round]

theorem branch_lane (rest : Algebra Ext) (expert : Nat) (inside : expert < 6)
    (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i)
    (weights : ∀ i<16, mem "packed_weight" i=Cell.mk .bf16 (packedWord expert))
    (previous : mem "out" 0=Cell.mk .bf16 (Ext.fin (candReal expert))) :
    branchOutput rest mem expert (0,0,PUnit.unit)=Ext.fin (candReal (expert+1)) := by
  have slotInside : slotOf expert < 6 := by unfold slotOf; split <;> omega
  have w : branchWeights mem (0,0,PUnit.unit)=Ext.fin (weightReal (slotOf expert)) := by
    simp only [branchWeights]
    rw [show (0 : Fin 16).val=0 from rfl, weights 0 (by norm_num), read_word]
    rfl
  unfold branchOutput
  simp only [offset_zero mem tokens, previous, read_word, w, branch_word rest mem sample tokens]
  have y : yReal expert = yReal (pick (slotOf expert)) := by rw [pick_slot expert inside]
  rw [y, back_mul16s, weighted_value (slotOf expert) slotInside, back_cast16,
    contribution_kept, back_add16s, cand_step expert inside, back_cast16, cand_kept]

end
end VeriTile.Triton.FP.GroupedMoE.OnG
