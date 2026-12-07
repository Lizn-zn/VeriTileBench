import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.Profile
namespace VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph
open VeriTile.Bench.Lemmas.CausalMaskAttention VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def half32 : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3f000000
def half16 : FP.Value .bf16 := FP.Value.ofBits .bf16 0x3f00
def two32 : FP.Value .fp32 := FP.Value.ofBits .fp32 0x40000000

def limit (future : Bool) : Nat := if future then 1 else 0
def scoreWord (future : Bool) (j : Fin 16) : FP.Value .fp32 := if j.val≤limit future then zero32 else inf32
def eWord (future : Bool) (j : Fin 16) : FP.Value .fp32 := if j.val≤limit future then one32 else zero32
def totalWord (future : Bool) : FP.Value .fp32 := if future then two32 else one32
def resultWord32 (future : Bool) : FP.Value .fp32 := if future then half32 else one32
def resultWord16 (future : Bool) : FP.Value .bf16 := if future then half16 else one16
def pWord (future : Bool) (j : Fin 16) : FP.Value .bf16 := if j.val≤limit future then resultWord16 future else zero16
def vWord (j : Fin 16) : FP.Value .bf16 := if j.val=0 then one16 else zero16

theorem one_add_one : FP.add .ieeeValue one32 one32=two32 := by decide +kernel
theorem two_add_zero : FP.add .ieeeValue two32 zero32=two32 := by decide +kernel
theorem half_add_zero : FP.add .ieeeValue half32 zero32=half32 := by decide +kernel
theorem zero_add_half : FP.add .ieeeValue zero32 half32=half32 := by decide +kernel
theorem zero_div_two : FP.div .ieeeValue zero32 two32=zero32 := by decide +kernel
theorem one_div_two : FP.div .ieeeValue one32 two32=half32 := by decide +kernel
theorem narrow_half : FP.cast .bf16 .ieeeValue half32=half16 := by decide +kernel
theorem widen_half : FP.cast .fp32 .ieeeValue half16=half32 := by decide +kernel
theorem half_mul_one : FP.mul .ieeeValue half32 one32=half32 := by decide +kernel
theorem half_mul_zero : FP.mul .ieeeValue half32 zero32=zero32 := by decide +kernel
theorem one_mul_zero : FP.mul .ieeeValue one32 zero32=zero32 := by decide +kernel

theorem scores_max (future : Bool) :
    (List.finRange 16).foldl (fun acc j=>FP.MaximumExact.maximumValue acc (scoreWord future j)) inf32=zero32 := by
  rw [List.finRange_succ_eq_map 15,List.foldl_cons]
  have first : scoreWord future (0 : Fin 16)=zero32 := by simp [scoreWord]
  rw [first,max_inf_zero]
  apply fold_fixed
  intro j member
  unfold scoreWord
  split
  · exact max_zero_zero
  · exact max_zero_inf

theorem exponent_at (rest : Algebra Carrier) (future : Bool) (j : Fin 16) :
    FP.ExponentialExact.tlExp (expResidual rest) (FP.sub .ieeeValue (scoreWord future j) zero32)=eWord future j := by
  unfold scoreWord eWord
  by_cases active : j.val≤limit future
  all_goals simp only [active,↓reduceIte,zero_sub_zero,inf_sub_zero,exp_zero,exp_inf]

theorem exponent_sum (future : Bool) :
    (List.finRange 16).foldl (fun acc j=>FP.add .ieeeValue acc (eWord future j)) zero32=totalWord future := by
  cases future
  · rw [List.finRange_succ_eq_map 15,List.foldl_cons]
    change ((List.finRange 15).map Fin.succ).foldl _ (FP.add .ieeeValue zero32 one32)=one32
    rw [zero_add_one]
    apply fold_fixed
    intro j member
    obtain ⟨k,_,rfl⟩ := List.mem_map.mp member
    have inactive : ¬ k.succ.val≤0 := by simp
    simp only [eWord,limit,Bool.false_eq_true,↓reduceIte,inactive,one_add_zero]
  · rw [List.finRange_succ_eq_map 15,List.finRange_succ_eq_map 14,List.map_cons,List.foldl_cons,List.foldl_cons]
    change (((List.finRange 14).map Fin.succ).map Fin.succ).foldl _
      (FP.add .ieeeValue (FP.add .ieeeValue zero32 one32) one32)=two32
    rw [zero_add_one,one_add_one]
    apply fold_fixed
    intro j member
    obtain ⟨k,hk,rfl⟩ := List.mem_map.mp member
    obtain ⟨l,_,rfl⟩ := List.mem_map.mp hk
    have inactive : ¬ l.succ.succ.val≤1 := by simp
    simp only [eWord,limit,↓reduceIte,inactive,two_add_zero]

theorem divide_at (future : Bool) (j : Fin 16) :
    FP.cast .bf16 .ieeeValue (FP.div .ieeeValue (eWord future j) (totalWord future))=pWord future j := by
  cases future <;> by_cases active : j.val≤limit Bool.false <;> by_cases next : j.val≤limit Bool.true
  all_goals simp only [eWord,pWord,totalWord,resultWord16,active,next,Bool.false_eq_true,↓reduceIte,
    one_div_one,zero_div_one,one_div_two,zero_div_two,narrow_one,narrow_zero,narrow_half]

theorem product_at (future : Bool) (j : Fin 16) :
    FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (pWord future j)) (FP.cast .fp32 .ieeeValue (vWord j))=
      if j.val=0 then resultWord32 future else zero32 := by
  by_cases first : j.val=0
  · cases future <;> simp [pWord,vWord,limit,first,resultWord16,resultWord32,widen_one,widen_half,product_one,half_mul_one]
  · cases future <;> by_cases active : j.val≤1
    all_goals simp [pWord,vWord,limit,first,active,resultWord16,resultWord32,widen_one,widen_half,widen_zero,
      product_zero,half_mul_zero,one_mul_zero]

theorem final_dot (future : Bool) : wordDot 16 (pWord future) vWord=resultWord32 future := by
  simp only [wordDot,product_at]
  rw [List.finRange_succ_eq_map 15,List.foldl_cons]
  change ((List.finRange 15).map Fin.succ).foldl _ (FP.add .ieeeValue zero32 (resultWord32 future))=resultWord32 future
  have first : FP.add .ieeeValue zero32 (resultWord32 future)=resultWord32 future := by
    cases future <;> simp only [resultWord32,Bool.false_eq_true,↓reduceIte,zero_add_one,zero_add_half]
  rw [first]
  apply fold_fixed
  intro j member
  obtain ⟨k,_,rfl⟩ := List.mem_map.mp member
  have nonzero : k.succ.val≠0 := by simp
  simp only [nonzero,↓reduceIte]
  cases future <;> simp only [resultWord32,Bool.false_eq_true,↓reduceIte,one_add_zero,half_add_zero]
#axiomsClean one_add_one
#axiomsClean half_mul_zero
#axiomsClean scores_max
#axiomsClean exponent_at
#axiomsClean exponent_sum
#axiomsClean divide_at
#axiomsClean product_at
#axiomsClean final_dot
end
end VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph
