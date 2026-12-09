import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.GenericFrames
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.Profile
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.WitnessValues
import bench.support.FP.Lemmas.MaskFill.IEEEFacts
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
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

theorem original_instance : VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.Kernels.original=
    Generic.source Bool.false 16 16 128 := by rfl
theorem candidate_instance : VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.Kernels.candidate=
    Generic.source Bool.true 16 16 128 := by rfl

theorem qk_dot (rest : Algebra Carrier) (col : Fin 16) :
    dotOracle rest (Generic.qValues witnessState.mem 16 128 0) (Generic.kValues witnessState.mem 16 128 0)
      ((0 : Fin 16),col,PUnit.unit)=value32 (if col.val=1 then nan32 else zero32) := by
  have left : ∀ k : Fin 128, Generic.qValues witnessState.mem 16 128 0 ((0 : Fin 16),k,PUnit.unit)=value16 zero16 := by
    intro k
    simpa only [Generic.qValues,Nat.zero_mul,Nat.zero_add] using q_zero (0 : Fin 16) k
  have right : ∀ k : Fin 128, Generic.kValues witnessState.mem 16 128 0 (k,col,PUnit.unit)=value16 (if col.val=1 then nan16 else zero16) := by
    intro k
    simpa only [Generic.kValues,Nat.zero_mul,Nat.zero_add] using key_at col k
  have graph:=ordered_words rest (Generic.qValues witnessState.mem 16 128 0) (Generic.kValues witnessState.mem 16 128 0)
    (0 : Fin 16) col (fun _=>zero16) (fun _=>if col.val=1 then nan16 else zero16) left right
  have numeric : wordDot 128 (fun _=>zero16) (fun _=>if col.val=1 then nan16 else zero16)=
      (if col.val=1 then nan32 else zero32) := by
    by_cases selected : col.val=1
    · simpa only [selected,↓reduceIte] using dot_nan 127
    · simpa only [selected,↓reduceIte] using dot_zero 128
  exact graph.trans (congrArg value32 numeric)

@[simp] theorem value16_first (x : FP.Value .bf16) : (value16 x).1=x := rfl
@[simp] theorem value32_second (x : FP.Value .fp32) : (value32 x).2=x := rfl
theorem neg_inf (rest : Algebra Carrier) : (model rest).negInf=value32 inf32 := rfl
alias zero_add_inf := VeriTile.Bench.Lemmas.MaskFill.zero_add_inf

def scoreWord (fill : Bool) (j : Fin 16) : FP.Value .fp32 :=
  if j.val=0 then zero32 else if fill then inf32 else if j.val=1 then nan32 else inf32

theorem scores_zero (rest : Algebra Carrier) (fill : Bool) (j : Fin 16) :
    Generic.scores (model rest) (dotOracle rest) (dot_support rest) fill witnessState.mem 16 128 0
      ((0 : Fin 16),j,PUnit.unit)=value32 (scoreWord fill j) := by
  have scaleSame : Generic.scale (model rest) (dotOracle rest) (dot_support rest)=scale rest := rfl
  have graph := qk_dot rest j
  simp only [Generic.scores,Generic.dotValues,graph]
  cases fill <;> by_cases first : j.val=0 <;> by_cases second : j.val=1
  all_goals try omega
  all_goals have positive : (0<j.val) ↔ j.val≠0 := Nat.pos_iff_ne_zero
  all_goals simp [Generic.scores,Generic.dotValues,qk_dot,scaleSame,scale_exact,scoreWord,first,second,positive,
    cast_real,cast_dot,cast_widen,add_value,mul_value,neg_inf,literal_zero,
    Fin.lt_def,value16_first,value32_second,narrow_zero,narrow_nan,widen_zero,widen_nan,scale_product_zero,
    zero_add_zero,zero_add_inf,mul_nan,add_nan]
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
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
