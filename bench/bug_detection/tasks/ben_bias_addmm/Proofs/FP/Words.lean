import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.bug_detection.tasks.ben_bias_addmm.IO
import bench.bug_detection.tasks.ben_bias_addmm.Kernels
import bench.support.FP.Lemmas.BiasAddmm.Words
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_bias_addmm.SourceGraph
open VeriTile.Bench.Lemmas.BiasAddmm VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

def xWord : FP.Value .bf16 := FP.Value.ofBits .bf16 0x3f81
def wWord : FP.Value .bf16 := FP.Value.ofBits .bf16 0x3f7f
def biasWord : FP.Value .bf16 := FP.Value.ofBits .bf16 0x3b80
def productWord : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3f807f00
def biasedWord : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3f80ff00
def oneWord : FP.Value .bf16 := FP.Value.ofBits .bf16 0x3f80
def nextWord : FP.Value .bf16 := FP.Value.ofBits .bf16 0x3f81

theorem product_exact : FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue xWord)
    (FP.cast .fp32 .ieeeValue wWord)=productWord := by decide +kernel
theorem seed_exact : FP.add .ieeeValue (FP.cast .fp32 .ieeeValue biasWord) productWord=biasedWord := by decide +kernel
theorem zero_product : FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (FP.Value.zero .bf16))
    (FP.cast .fp32 .ieeeValue (FP.Value.zero .bf16))=FP.Value.zero .fp32 := by decide +kernel
theorem original_round : FP.add .ieeeValue (FP.cast .bf16 .ieeeValue productWord) biasWord=oneWord := by decide +kernel
theorem candidate_round : FP.cast .bf16 .ieeeValue biasedWord=nextWord := by decide +kernel
theorem add_zero_product : FP.add .ieeeValue productWord (FP.Value.zero .fp32)=productWord := by decide +kernel
theorem add_zero_biased : FP.add .ieeeValue biasedWord (FP.Value.zero .fp32)=biasedWord := by decide +kernel
theorem add_product_zero : FP.add .ieeeValue (FP.Value.zero .fp32) productWord=productWord := by decide +kernel

def term (k : Fin 2048) : FP.Value .fp32 := if k.val=0 then productWord else FP.Value.zero .fp32
def accumulate (seed : FP.Value .fp32) : FP.Value .fp32 :=
  (List.finRange 2048).foldl (fun a k=>FP.add .ieeeValue a (term k)) seed

theorem accumulate_zero : accumulate (FP.Value.zero .fp32)=productWord := by
  unfold accumulate
  rw [List.finRange_succ_eq_map 2047,List.foldl_cons]
  change ((List.finRange 2047).map Fin.succ).foldl
    (fun a k=>FP.add .ieeeValue a (term k))
    (FP.add .ieeeValue (FP.Value.zero .fp32) productWord)=productWord
  rw [add_product_zero]
  apply fold_fixed
  intro k member
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp member
  simp [term,add_zero_product]

theorem accumulate_bias : accumulate (FP.cast .fp32 .ieeeValue biasWord)=biasedWord := by
  unfold accumulate
  rw [List.finRange_succ_eq_map 2047,List.foldl_cons]
  change ((List.finRange 2047).map Fin.succ).foldl
    (fun a k=>FP.add .ieeeValue a (term k))
    (FP.add .ieeeValue (FP.cast .fp32 .ieeeValue biasWord) productWord)=biasedWord
  rw [seed_exact]
  apply fold_fixed
  intro k member
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp member
  simp [term,add_zero_biased]

#axiomsClean product_exact
#axiomsClean seed_exact
#axiomsClean zero_product
#axiomsClean original_round
#axiomsClean candidate_round
#axiomsClean add_zero_product
#axiomsClean add_zero_biased
#axiomsClean add_product_zero
#axiomsClean accumulate_zero
#axiomsClean accumulate_bias
end
end VeriTile.Bench.BugDetection.ben_bias_addmm.SourceGraph

