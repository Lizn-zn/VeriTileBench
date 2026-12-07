import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSNorm.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import Mathlib.Tactic.Linarith
import bench.support.FP.PortTable

namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier value16 value32 one16 one32 zero32 fold_fixed)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000

def large16 := FP.Value.ofBits .bf16 0x4580
def large32 := FP.Value.ofBits .fp32 0x45800000
def largeSquare := FP.Value.ofBits .fp32 0x4b800000
def weightWord := FP.Value.ofBits .fp32 0x3d060000

def sample (col : Nat) : FP.Value .bf16 := if col=0 then large16 else one16
def inputWord (col : Nat) : FP.Value .fp32 := if col=0 then large32 else one32
def squareWord (col : Nat) : FP.Value .fp32 := if col=0 then largeSquare else one32

def originalTotal := largeSquare
def candidateTotal := FP.Value.ofBits .fp32 0x4b800380
def smallChunk := FP.Value.ofBits .fp32 0x43800000

def variance (candidate : Bool) :=
  if candidate then FP.Value.ofBits .fp32 0x46000380 else FP.Value.ofBits .fp32 0x46000000

def reciprocal (candidate : Bool) :=
  if candidate then FP.Value.ofBits .fp32 0x3c35027a else FP.Value.ofBits .fp32 0x3c3504f3

def outputWord (candidate : Bool) :=
  if candidate then FP.Value.ofBits .bf16 0x3fbd else FP.Value.ofBits .bf16 0x3fbe

def total (candidate : Bool) := if candidate then candidateTotal else originalTotal

def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.model rest
  {base with unary := fun p op a => match op with
    | .rsqrt => if a.2=variance Bool.false then value32 (reciprocal Bool.false)
      else if a.2=variance Bool.true then value32 (reciprocal Bool.true)
      else base.unary p op a
    | _ => base.unary p op a }

theorem widen_word (col : Nat) : FP.cast .fp32 .ieeeValue (sample col) = inputWord col := by
  unfold sample inputWord
  split <;> kernel_decide

theorem square_word (col : Nat) :
    FP.mul .ieeeValue (inputWord col) (inputWord col) = squareWord col := by
  unfold inputWord squareWord
  split <;> kernel_decide

theorem tie_rounded (seed : FP.Value .fp32) (h : seed = largeSquare) : FP.add .ieeeValue seed one32 = largeSquare := by
  subst seed
  kernel_decide

theorem first_part (n : Nat) :
    (List.finRange (n+1)).foldl (fun acc j => FP.add .ieeeValue acc (squareWord j.val)) zero32 = largeSquare := by
  rw [List.finRange_succ_eq_map n,List.foldl_cons]
  have first : FP.add .ieeeValue zero32 (squareWord 0)=largeSquare := by kernel_decide
  change ((List.finRange n).map Fin.succ).foldl (fun acc j=>FP.add .ieeeValue acc (squareWord j.val))
    (FP.add .ieeeValue zero32 (squareWord 0)) = largeSquare
  rw [first]
  apply fold_fixed
  intro k member
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp member
  rw [show squareWord j.succ.val = one32 by simp [squareWord]]
  exact tie_rounded _ rfl

theorem repeated_small :
    (List.finRange 256).foldl (fun acc _=>FP.add .ieeeValue acc one32) zero32 = smallChunk := by
  kernel_decide

theorem chunk_word (q : Nat) :
    (List.finRange 256).foldl
      (fun acc j=>FP.add .ieeeValue acc (squareWord (q*256+j.val))) zero32 =
      (if q=0 then largeSquare else smallChunk) := by
  by_cases h : q=0
  · subst q
    simpa only [Nat.zero_mul,Nat.zero_add,if_pos rfl] using first_part 255
  · simp only [if_neg h]
    have cols (j : Fin 256) : squareWord (q*256+j.val) = one32 := by
      simp only [squareWord,if_neg (by omega : q*256+j.val≠0)]
    simp only [cols]
    exact repeated_small

theorem reverse_order_sum :
    (List.finRange 8).foldl (fun acc j => FP.add .ieeeValue acc
      (if 8-1-j.val=0 then largeSquare else smallChunk)) zero32 = candidateTotal := by
  kernel_decide

theorem divide_width (candidate : Bool) :
    FP.div .ieeeValue (total candidate) VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.width32 = variance candidate := by
  cases candidate <;> kernel_decide

theorem epsilon_rounds (candidate : Bool) :
    FP.add .ieeeValue (variance candidate) VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.eps32 = variance candidate := by
  cases candidate <;> kernel_decide

theorem rounded_output (candidate : Bool) :
    FP.cast .bf16 .ieeeValue
      (FP.mul .ieeeValue weightWord (FP.mul .ieeeValue large32 (reciprocal candidate))) = outputWord candidate := by
  cases candidate <;> kernel_decide

theorem sqrt_midpoints (v lo hi : ℝ) (positive : 0<v) (lo_nonneg : 0≤lo) (hi_nonneg : 0≤hi)
    (lower : lo^2*v<1) (upper : 1<hi^2*v) :
    lo < 1/Real.sqrt v ∧ 1/Real.sqrt v < hi := by
  have root := Real.sqrt_pos.2 positive
  have square := Real.sq_sqrt positive.le
  have hl : (lo*Real.sqrt v)^2<1 := by rwa [mul_pow,square]
  have hu : (1 : ℝ)<(hi*Real.sqrt v)^2 := by rwa [mul_pow,square]
  have lo' := (sq_lt_sq₀ (mul_nonneg lo_nonneg root.le) (by norm_num : (0 : ℝ)≤1)).1 (by simpa using hl)
  have hi' := (sq_lt_sq₀ (by norm_num : (0 : ℝ)≤1) (mul_nonneg hi_nonneg root.le)).1 (by simpa using hu)
  exact ⟨(lt_div_iff₀ root).2 lo',(div_lt_iff₀ root).2 hi'⟩

theorem original_variance_bits : (variance Bool.false).toRat? = some 8192 := by kernel_decide
theorem original_reciprocal_bits : (reciprocal Bool.false).toRat? = some (11863283/1073741824) := by kernel_decide
theorem original_reciprocal_bounds : (23726565/2147483648) < (1:ℝ)/Real.sqrt 8192 ∧
    (1:ℝ)/Real.sqrt 8192 < (23726567/2147483648) := by
  apply sqrt_midpoints <;> norm_num

theorem candidate_variance_bits : (variance Bool.true).toRat? = some (65543/8) := by kernel_decide
theorem candidate_reciprocal_bits : (reciprocal Bool.true).toRat? = some (5931325/536870912) := by kernel_decide
theorem candidate_reciprocal_bounds : (23725299/2147483648) < (1:ℝ)/Real.sqrt (65543/8) ∧
    (1:ℝ)/Real.sqrt (65543/8) < (23725301/2147483648) := by
  apply sqrt_midpoints <;> norm_num

#axiomsClean first_part
#axiomsClean chunk_word
#axiomsClean reverse_order_sum
#axiomsClean rounded_output
#axiomsClean original_reciprocal_bounds
#axiomsClean candidate_reciprocal_bounds
end
end VeriTile.Triton.FP.ChunkedReduction
