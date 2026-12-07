import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot16)
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 6300000
set_option linter.unusedSimpArgs false

theorem sparse_dot (n : Nat) (a b : FP.Value .bf16) (out : FP.Value .fp32)
    (first : FP.add .ieeeValue zero32
      (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue a) (FP.cast .fp32 .ieeeValue b))=out)
    (keep : FP.add .ieeeValue out zero32=out) :
    wordDot (n+1) (fun j=>singleWord a j.val) (fun j=>singleWord b j.val)=out := by
  unfold wordDot
  rw [List.finRange_succ,List.foldl_cons]
  have h : FP.add .ieeeValue zero32
      (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (singleWord a (0 : Fin (n+1)).val))
        (FP.cast .fp32 .ieeeValue (singleWord b (0 : Fin (n+1)).val)))=out := by
    simpa only [Fin.val_zero,singleWord,if_pos rfl,if_true] using first
  rw [h,List.foldl_map]
  apply fold_fixed
  intro j _
  simp only [singleWord,Fin.val_succ,Nat.succ_ne_zero,if_false,widen_zero,product_zero,keep]

theorem x_sparse (mem : RegionName → Nat → Cell Carrier) (sample : SampleMemory mem) (token : Nat) (i : Fin 2048) :
    tokenInput mem token (0,i,PUnit.unit)=value16 (singleWord one16 i.val) := by
  have pos := i.isLt
  have lane : (token*2048+i.val)%2048=i.val := by omega
  simp only [tokenInput,sample.token,read_word,xWord,lane,singleWord]

theorem gate_sparse (mem : RegionName → Nat → Cell Carrier) (zone : RegionName) (sampleWord : FP.Value .bf16)
    (atInput : ∀ off, mem zone off=Cell.mk .bf16 (value16 (singleWord sampleWord off)))
    (slot : Nat) (i : Fin 2048) (j : Fin 640) :
    gateInput mem zone slot (i,j,PUnit.unit)=
      value16 (singleWord (if slot=0 ∧ j.val=0 then sampleWord else zero16) i.val) := by
  have index : (slot*1310720+j.val*2048+i.val=0) ↔ (slot=0 ∧ j.val=0) ∧ i.val=0 := by omega
  simp only [gateInput,atInput,read_word,singleWord,index]
  by_cases h : i.val=0 <;> simp [h]

theorem exact_dot_output (rest : Algebra Carrier) (x : Values Carrier .bf16 [1,2048])
    (matrix : Values Carrier .bf16 [2048,640]) (j : Fin 640) (bits : FP.Value .bf16)
    (xWordAt : ∀ i : Fin 2048, x (0,i,PUnit.unit)=value16 (singleWord one16 i.val))
    (weights : ∀ i : Fin 2048, matrix (i,j,PUnit.unit)=value16 (singleWord bits i.val))
    (exactWord : wordDot 2048 (fun i=>singleWord one16 i.val) (fun i=>singleWord bits i.val)=
      FP.cast .fp32 .ieeeValue bits)
    (back : FP.cast .bf16 .ieeeValue (FP.cast .fp32 .ieeeValue bits)=bits) :
    dotOutput rest x matrix (0,j,PUnit.unit)=value16 bits := by
  have actual := (ordered_words rest x matrix (0 : Fin 1) j
    (fun i=>singleWord one16 i.val) (fun i=>singleWord bits i.val) xWordAt weights).trans
    (congrArg value32 exactWord)
  have proven : dot16 rest x matrix (0,j,PUnit.unit)=value32 (FP.cast .fp32 .ieeeValue bits) := actual
  unfold dotOutput
  rw [proven]
  exact congrArg value16 back

theorem gate_value (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (token slot : Nat) (j : Fin 640) :
    dotOutput rest (tokenInput mem token) (gateInput mem "gate" slot) (0,j,PUnit.unit)=
      value16 (if slot=0 ∧ j.val=0 then tiny16 else zero16) := by
  refine exact_dot_output rest _ _ j _ (x_sparse mem sample token)
    (fun i=>gate_sparse mem "gate" tiny16 sample.gate slot i j) ?_ ?_
  · by_cases h : slot=0 ∧ j.val=0
    · simp only [if_pos h]
      exact sparse_dot 2047 _ _ _ (by decide +kernel) (by decide +kernel)
    · simp only [if_neg h]
      exact sparse_dot 2047 _ _ _ (by decide +kernel) (by decide +kernel)
  · by_cases h : slot=0 ∧ j.val=0 <;> simp only [h,if_true,if_false] <;> decide +kernel

theorem up_value (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (token slot : Nat) (j : Fin 640) :
    dotOutput rest (tokenInput mem token) (gateInput mem "up" slot) (0,j,PUnit.unit)=
      value16 (if slot=0 ∧ j.val=0 then big16 else zero16) := by
  refine exact_dot_output rest _ _ j _ (x_sparse mem sample token)
    (fun i=>gate_sparse mem "up" big16 sample.up slot i j) ?_ ?_
  · by_cases h : slot=0 ∧ j.val=0
    · simp only [if_pos h]
      exact sparse_dot 2047 _ _ _ (by decide +kernel) (by decide +kernel)
    · simp only [if_neg h]
      exact sparse_dot 2047 _ _ _ (by decide +kernel) (by decide +kernel)
  · by_cases h : slot=0 ∧ j.val=0 <;> simp only [h,if_true,if_false] <;> decide +kernel

theorem silu_word (rest : Algebra Carrier) (active : Bool) :
    siluValue rest (value16 (if active then tiny16 else zero16))=
      value16 (if active then FP.Value.ofBits .bf16 0x3000 else zero16) := by
  have cast (x : FP.Value .bf16) :
      (profile rest).cast p32 .bf16 .real (value16 x)=value32 (FP.cast .fp32 .ieeeValue x) := rfl
  have mul (a b : FP.Value .fp32) :
      (profile rest).binary p32 .real .mul (value32 a) (value32 b)=value32 (FP.mul .ieeeValue a b) := rfl
  have narrow (a : FP.Value .fp32) :
      (profile rest).cast none .real .bf16 (value32 a)=value16 (FP.cast .bf16 .ieeeValue a) := rfl
  cases active
  · simp only [Bool.false_eq_true,if_false,siluValue,cast,widen_zero,sigmoid_zero,mul,narrow]
    exact congrArg value16 (by decide +kernel)
  · simp only [if_pos rfl,if_true,siluValue,cast,tiny_widen,sigmoid_tiny,mul,narrow]
    exact congrArg value16 (by decide +kernel)

theorem activation_word (rest : Algebra Carrier) (active : Bool) :
    activationValue rest (value16 (if active then tiny16 else zero16)) (value16 (if active then big16 else zero16))=
      value16 (if active then half16 else zero16) := by
  have cast (a : Carrier) : (profile rest).cast none .bf16 .bf16 a=a := rfl
  have mul (a b : FP.Value .bf16) :
      (profile rest).binary p32 .bf16 .mul (value16 a) (value16 b)=value16 (FP.mul .ieeeValue a b) := rfl
  simp only [activationValue,silu_word,mul,cast]
  cases active <;> exact congrArg value16 (by decide +kernel)

theorem activation_sparse (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) (sample : SampleMemory mem)
    (token slot : Nat) (j : Fin 640) :
    expertActivation rest mem token slot (0,j,PUnit.unit)=value16 (singleWord (if slot=0 then half16 else zero16) j.val) := by
  unfold expertActivation
  rw [gate_value rest mem sample,up_value rest mem sample]
  by_cases active : slot=0 ∧ j.val=0
  · simp only [if_pos active,singleWord,if_pos active.1,if_pos active.2]
    exact activation_word rest Bool.true
  · have noContribution : singleWord (if slot=0 then half16 else zero16) j.val=zero16 := by
      rcases eq_or_ne slot 0 with eq|ne
      · have nz : j.val≠0 := fun hj=>active ⟨eq,hj⟩
        simp only [singleWord,nz,if_false]
      · simp [singleWord,ne]
    rw [if_neg active,if_neg active,noContribution]
    exact activation_word rest Bool.false

theorem down_sparse (mem : RegionName → Nat → Cell Carrier) (sample : SampleMemory mem)
    (slot : Nat) (j : Fin 640) :
    downInput mem slot (j,0,PUnit.unit)=value16 (singleWord (if slot=0 then two16 else zero16) j.val) := by
  have index : slot*1310720+(0 : Fin 2048).val*640+j.val=0 ↔ slot=0 ∧ j.val=0 := by
    have zero : (0 : Fin 2048).val=0 := rfl
    rw [zero,Nat.zero_mul,Nat.add_zero]
    omega
  simp only [downInput,sample.down,read_word,singleWord,index]
  by_cases active : j.val=0 <;> simp [active]

theorem expert_word (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) (sample : SampleMemory mem)
    (token slot : Nat) :
    expertValue rest mem token slot (0,0,PUnit.unit)=value16 (if slot=0 then one16 else zero16) := by
  have state : dot16 rest (expertActivation rest mem token slot) (downInput mem slot) (0,0,PUnit.unit)=
      value32 (wordDot 640
        (fun j=>singleWord (if slot=0 then half16 else zero16) j.val)
        (fun j=>singleWord (if slot=0 then two16 else zero16) j.val)) :=
    ordered_words rest _ _ (0:Fin 1) (0:Fin 2048) _ _ (activation_sparse rest mem sample token slot) (down_sparse mem sample slot)
  unfold expertValue dotOutput
  rw [state]
  have h : FP.cast .bf16 .ieeeValue (wordDot 640
        (fun j=>singleWord (if slot=0 then half16 else zero16) j.val)
        (fun j=>singleWord (if slot=0 then two16 else zero16) j.val))=(if slot=0 then one16 else zero16) := by
    by_cases first : slot=0
    · simp only [first,if_true]
      rw [sparse_dot 639 half16 two16 one32 (by decide +kernel) one_add_zero]
      exact narrow_one
    · simp only [first,if_false]
      rw [sparse_dot 639 zero16 zero16 zero32 (by decide +kernel) zero_add_zero]
      exact narrow_zero
  exact congrArg value16 h

#axiomsClean expert_word
end
end VeriTile.Triton.FP.MoETopKRenorm

