import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.Concrete
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem scores_max (fill : Bool) :
    (List.finRange 16).foldl (fun acc j=>FP.MaximumExact.maximumValue acc (scoreWord fill j)) inf32=zero32 := by
  rw [List.finRange_succ_eq_map 15,List.foldl_cons]
  change ((List.finRange 15).map Fin.succ).foldl _ (FP.MaximumExact.maximumValue inf32 zero32)=zero32
  rw [max_inf_zero]
  apply fold_fixed
  intro j member
  obtain ⟨k,_,rfl⟩ := List.mem_map.mp member
  have nonzero : k.succ.val≠0 := by simp
  cases fill <;> by_cases second : k.succ.val=1
  all_goals simp only [scoreWord,nonzero,second,Nat.one_ne_zero,Bool.false_eq_true,↓reduceIte,max_zero_inf,max_zero_nan]

def eWord (fill : Bool) (j : Fin 16) : FP.Value .fp32 :=
  if j.val=0 then one32 else if fill then zero32 else if j.val=1 then nan32 else zero32

theorem exponent_at (rest : Algebra Carrier) (fill : Bool) (j : Fin 16) :
    FP.ExponentialExact.tlExp (expResidual rest) (FP.sub .ieeeValue (scoreWord fill j) zero32)=eWord fill j := by
  cases fill <;> by_cases first : j.val=0 <;> by_cases second : j.val=1
  all_goals simp [scoreWord,eWord,first,second,zero_sub_zero,inf_sub_zero,sub_nan,exp_zero,exp_inf,exp_nan]

theorem exponent_sum (fill : Bool) :
    (List.finRange 16).foldl (fun acc j=>FP.add .ieeeValue acc (eWord fill j)) zero32=
      (if fill then one32 else nan32) := by
  cases fill
  · rw [List.finRange_succ_eq_map 15,List.finRange_succ_eq_map 14,List.map_cons,List.foldl_cons,List.foldl_cons]
    change (((List.finRange 14).map Fin.succ).map Fin.succ).foldl _
      (FP.add .ieeeValue (FP.add .ieeeValue zero32 one32) nan32)=nan32
    rw [zero_add_one,nan_add]
    apply fold_fixed
    intro k member
    exact add_nan _
  · rw [List.finRange_succ_eq_map 15,List.foldl_cons]
    change ((List.finRange 15).map Fin.succ).foldl _ (FP.add .ieeeValue zero32 one32)=one32
    rw [zero_add_one]
    apply fold_fixed
    intro j member
    obtain ⟨k,_,rfl⟩ := List.mem_map.mp member
    have nonzero : k.succ.val≠0 := by simp
    simp only [eWord,nonzero,↓reduceIte,one_add_zero]

def pWord (fill : Bool) (j : Fin 16) : FP.Value .bf16 :=
  if fill then (if j.val=0 then one16 else zero16) else nan16

theorem divide_at (fill : Bool) (j : Fin 16) :
    FP.cast .bf16 .ieeeValue (FP.div .ieeeValue (eWord fill j) (if fill then one32 else nan32))=pWord fill j := by
  cases fill <;> by_cases first : j.val=0
  all_goals simp [pWord,eWord,first,div_nan,one_div_one,zero_div_one,narrow_nan,narrow_one,narrow_zero]

theorem dot_nan_ones (width : Nat) : wordDot (width+1) (fun _=>nan16) (fun _=>one16)=nan32 := by
  simp only [wordDot,widen_nan,widen_one,mul_nan]
  rw [List.finRange_succ_eq_map width,List.foldl_cons,nan_add]
  apply fold_fixed
  intro k member
  exact add_nan _

theorem final_dot (fill : Bool) : wordDot 16 (pWord fill) (fun _=>one16)=
    (if fill then one32 else nan32) := by
  cases fill
  · simpa only [pWord,↓reduceIte] using dot_nan_ones 15
  · simpa only [pWord,↓reduceIte] using dot_indicator 15
#axiomsClean scores_max
#axiomsClean exponent_at
#axiomsClean exponent_sum
#axiomsClean divide_at
#axiomsClean dot_nan_ones
#axiomsClean final_dot
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
