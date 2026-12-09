import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.Words

namespace VeriTile.Bench.BugDetection.attn_softcap_missing.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

abbrev Carrier := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value16
abbrev value32 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value32

def capWord : FP.Value .fp32 := FP.Value.ofBits .fp32 0x42480000
def plusInf32 : FP.Value .fp32 := FP.Value.infinity .fp32
def big16 : FP.Value .bf16 := FP.Value.ofBits .bf16 0x7180

/-- The strict software special values used by the actual tanh in the
softcap graph. Remaining finite values retain the supplied primitive. -/
def tanhSpecial (fallback : FP.Value .fp32 → FP.Value .fp32) (x : FP.Value .fp32) :
    FP.Value .fp32 :=
  match x.decode with
  | .nan .. => FP.Value.qNaN .fp32
  | .infinity negative => if negative then FP.Value.neg one32 else one32
  | .finite _ magnitude => if magnitude = 0 then x else fallback x

def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.model rest
  {base with
    literal := fun p d x => if x = 50 then value32 capWord else base.literal p d x
    unary := fun p op a => match op with
      | .tanh => value32 (tanhSpecial (fun x => (rest.unary p .tanh (value32 x)).2) a.2)
      | _ => base.unary p op a}

abbrev dot_supported := @VeriTile.Bench.Lemmas.MaskFill.SourceGraph.dot_supported

theorem literal_cap (rest : Algebra Carrier) : (model rest).literal (some .fp32) .real 50 = value32 capWord := by
  simp [model]

theorem tanh_positive_inf (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .tanh (value32 plusInf32) = value32 one32 := by
  rfl

theorem tanh_positive_zero (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .tanh (value32 zero32) = value32 zero32 := by
  change value32 (tanhSpecial (fun x => (rest.unary (some .fp32) .tanh (value32 x)).2) zero32) = _
  have decoded : zero32.decode = .finite Bool.false 0 := by decide +kernel
  unfold tanhSpecial
  rw [decoded]
  simp

#axiomsClean literal_cap
#axiomsClean tanh_positive_inf
#axiomsClean tanh_positive_zero
end
end VeriTile.Bench.BugDetection.attn_softcap_missing.SourceGraph
