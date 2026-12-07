import bench.support.FP.Lemmas.MoEAuxGradient.SigmoidBounds
import bench.support.FP.PortTable

namespace VeriTile.Bench.PretrainKernels.local_masked_moe_global_aux_dx.CounterexampleWords

open VeriTile Triton

noncomputable section

/-- The two row patterns use certified sigmoid inputs 0, -4 and -32. -/
def shifted (row : Nat) : Bool := decide (row = 4 ∨ row = 9 ∨ row = 26 ∨ row = 29)

def logitWord (row expert : Nat) : Nat :=
  if shifted row then
    if expert = 2 ∨ expert = 3 then 0xc080 else 0xc200
  else if expert < 2 then 0 else 0xc200

def sigmoidBits (row expert : Nat) : Nat :=
  if shifted row then
    if expert = 2 ∨ expert = 3 then 0x3c9357d1 else 0x28642328
  else if expert < 2 then 0x3f000000 else 0x28642328

theorem sigmoid_certificate (row expert : Nat) :
    (logitWord row expert * 65536, sigmoidBits row expert) ∈
      VeriTile.Bench.Lemmas.MoEAuxGradient.GradientWitness.sigmoidTable := by
  by_cases h : shifted row = Bool.true
  · by_cases e : expert = 2 ∨ expert = 3 <;> simp [logitWord, sigmoidBits, h, e] <;>
      kernel_decide
  · by_cases e : expert < 2 <;> simp [logitWord, sigmoidBits, h, e] <;>
      kernel_decide

def lengths (candidateGroup : Bool) : List Nat :=
  if candidateGroup then [5, 2, 0, 1] else [1, 3, 0, 6]

def active (candidateGroup : Bool) (row : Nat) : Bool :=
  decide (row % 8 < (lengths candidateGroup).getD (row / 8 % 4) 0)

def selected (row expert : Nat) : Bool :=
  if shifted row then decide (expert = 2 ∨ expert = 3) else decide (expert < 2)

def count (group : Bool) (expert : Nat) : Nat :=
  (List.range 32).countP (fun row => active group row && selected row expert)

def counts (expert : Nat) : Nat := count Bool.false expert + count Bool.true expert

theorem token_counts :
    (List.range 32).countP (active Bool.false) = 10 ∧
    (List.range 32).countP (active Bool.true) = 8 := by kernel_decide

theorem combined_expert_counts (expert : Fin 16) :
    counts expert.val = ([13, 13, 5, 5] : List Nat).getD expert.val 0 := by
  fin_cases expert <;> kernel_decide

abbrev F32 := FP.Value .fp32

def fp32 (x : Rat) : F32 := FP.round .fp32 .ieeeValue x

def sigmoid (row expert : Nat) : F32 := FP.Value.ofBits .fp32 (sigmoidBits row expert)

def sum16 (value : Nat → F32) : F32 :=
  (List.range 16).foldl (fun acc i => FP.add .ieeeValue acc (value i)) (FP.Value.zero .fp32)

/-- The source keeps this multiply after its two separately rounded divisions. -/
def originalWeight (expert : Nat) : F32 :=
  FP.mul .ieeeValue (FP.div .ieeeValue (fp32 (counts expert : Nat)) (fp32 2)) (fp32 (8 / 9))

def candidateWeight (expert : Nat) : F32 := fp32 (counts expert : Nat)

def coefficient (candidate : Bool) (expert : Nat) : F32 :=
  if candidate then FP.mul .ieeeValue (FP.mul .ieeeValue (fp32 (1 / 288)) (fp32 (52 / 25)))
    (candidateWeight expert)
  else FP.mul .ieeeValue (FP.mul .ieeeValue (fp32 (1 / 128)) (fp32 (52 / 25)))
    (originalWeight expert)

/-- Evaluate the last gradient chain at group-two row 4, expert 2. -/
def gradient (candidate : Bool) : FP.Value .bf16 :=
  let row := 4
  let p := sigmoid row
  let denominator := FP.add .ieeeValue (sum16 p) (fp32 (1 / 100000000000000000000))
  let rowCoeff := coefficient candidate
  let negativeTerm := fun expert =>
    FP.mul .ieeeValue (rowCoeff expert).neg
      (FP.div .ieeeValue (FP.div .ieeeValue (p expert) denominator) denominator)
  let direct := FP.div .ieeeValue (rowCoeff 2) denominator
  let both := FP.add .ieeeValue direct (sum16 negativeTerm)
  FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue (FP.mul .ieeeValue both (p 2))
    (FP.sub .ieeeValue (fp32 1) (p 2)))

theorem witness_row_active : active Bool.true 4 = Bool.true := by kernel_decide

theorem gradient_words :
    gradient Bool.false = FP.Value.ofBits .bf16 0x0000 ∧
      gradient Bool.true = FP.Value.ofBits .bf16 0x3111 := by
  kernel_decide

#axiomsClean sigmoid_certificate
#axiomsClean token_counts
#axiomsClean combined_expert_counts
#axiomsClean witness_row_active
#axiomsClean gradient_words

end
end VeriTile.Bench.PretrainKernels.local_masked_moe_global_aux_dx.CounterexampleWords
