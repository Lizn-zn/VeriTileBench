import bench.bug_detection.tasks.attn_future_leak.Proofs.FP.GenericFrames
import bench.bug_detection.tasks.attn_future_leak.Proofs.FP.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MaskFill.IEEEFacts
namespace VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph
open VeriTile.Bench.Lemmas.CausalMaskAttention VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def dotOracle (rest : Algebra Carrier) : Generic.DotOracle :=
  fun a b=>VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
    (dotScalar rest) .bf16 .bf16 [] a b

theorem dot_support (rest : Algebra Carrier) : Generic.DotSupport (model rest) (dotOracle rest) := by
  intro p m k n a b
  exact dot_supported rest p a b

theorem original_instance : VeriTile.Bench.BugDetection.attn_future_leak.Kernels.original=
    Generic.source Bool.false 16 16 128 := by rfl
theorem candidate_instance : VeriTile.Bench.BugDetection.attn_future_leak.Kernels.candidate=
    Generic.source Bool.true 16 16 128 := by rfl

theorem qk_dot (rest : Algebra Carrier) (col : Fin 16) :
    dotOracle rest (Generic.qValues witnessState.mem 16 128 0) (Generic.kValues witnessState.mem 16 128 0)
      ((0 : Fin 16),col,PUnit.unit)=value32 zero32 := by
  have left : ∀ k : Fin 128, Generic.qValues witnessState.mem 16 128 0 ((0 : Fin 16),k,PUnit.unit)=value16 zero16 := by
    intro k
    simpa only [Generic.qValues,Nat.zero_mul,Nat.zero_add] using q_zero (0 : Fin 16) k
  have right : ∀ k : Fin 128, Generic.kValues witnessState.mem 16 128 0 (k,col,PUnit.unit)=value16 zero16 := by
    intro k
    simpa only [Generic.kValues,Nat.zero_mul,Nat.zero_add] using key_zero col k
  have graph:=ordered_words rest (Generic.qValues witnessState.mem 16 128 0) (Generic.kValues witnessState.mem 16 128 0)
    (0 : Fin 16) col (fun _=>zero16) (fun _=>zero16) left right
  exact graph.trans (congrArg value32 (dot_zero 128))

@[simp] theorem value16_first (x : FP.Value .bf16) : (value16 x).1=x := rfl
@[simp] theorem value32_second (x : FP.Value .fp32) : (value32 x).2=x := rfl
theorem neg_inf (rest : Algebra Carrier) : (model rest).negInf=value32 inf32 := rfl
alias zero_add_inf := VeriTile.Bench.Lemmas.MaskFill.zero_add_inf

theorem scores_zero (rest : Algebra Carrier) (fill : Bool) (j : Fin 16) :
    Generic.scores (model rest) (dotOracle rest) (dot_support rest) fill witnessState.mem 16 128 0
      ((0 : Fin 16),j,PUnit.unit)=value32 (scoreWord fill j) := by
  have scaleSame : Generic.scale (model rest) (dotOracle rest) (dot_support rest)=VeriTile.Bench.Lemmas.MaskFill.SourceGraph.scale rest := rfl
  have graph:=qk_dot rest j
  simp only [Generic.scores,Generic.dotValues,graph]
  rw [scaleSame]
  have zeroScaled :
      (model rest).binary (some .fp32) .real .mul
        ((model rest).cast (some .fp32) .bf16 .real
          ((model rest).cast none .fp32 .bf16 (value32 zero32)))
        (VeriTile.Bench.Lemmas.MaskFill.SourceGraph.scale rest) = value32 zero32 := by
    rw [scale_exact]
    change value32 (FP.mul .ieeeValue
      (FP.cast .fp32 .ieeeValue (FP.cast .bf16 .ieeeValue zero32)) scaleWord) = _
    exact congrArg value32 (by decide +kernel)
  rw [zeroScaled, literal_zero, neg_inf]
  have row : (0 : Fin 16).val = 0 := rfl
  simp only [row, Nat.zero_add]
  change (model rest).cast (some .fp32) .real .real
    ((model rest).binary (some .fp32) .real .add (value32 zero32)
      (if limit fill < j.val then value32 inf32 else value32 zero32)) = _
  by_cases visible : j.val ≤ limit fill
  · have inside : ¬ limit fill < j.val := Nat.not_lt.mpr visible
    simp only [inside, if_false, scoreWord, visible, if_true]
    change value32 (FP.add .ieeeValue zero32 zero32) = _
    exact congrArg value32 zero_add_zero
  · have outside : limit fill < j.val := Nat.lt_of_not_ge visible
    simp only [outside, if_true, scoreWord, visible, if_false]
    change value32 (FP.add .ieeeValue zero32 inf32) = _
    exact congrArg value32 zero_add_inf
#axiomsClean dot_support
#axiomsClean original_instance
#axiomsClean candidate_instance
#axiomsClean qk_dot
#axiomsClean value16_first
#axiomsClean value32_second
#axiomsClean neg_inf
#axiomsClean zero_add_inf
#axiomsClean scores_zero
end
end VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph
