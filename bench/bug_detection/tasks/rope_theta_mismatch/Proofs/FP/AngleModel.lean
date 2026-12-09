import bench.support.FP.Lemmas.RotaryAngle.AngleSource
import bench.bug_detection.tasks.rope_theta_mismatch.Proofs.FP.Certificates
import bench.support.FP.Lemmas.RotaryPair.WitnessWords
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model

namespace VeriTile.Triton.FP.RotaryAngle
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (Carrier toSingle toDouble doubleRound lit)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 10000000

def powerWords (a b : FP.Decoded) : Option FP.Decoded :=
  if a=doubleRound 10000 ∧ b=doubleRound (-1/2) then some (doubleRound (1/100))
  else if a=doubleRound 1000000 ∧ b=doubleRound (-1/2) then some (doubleRound (1/1000))
  else if a=doubleRound 10000 ∧ b=doubleRound (-1/4) then some (doubleRound (1/10))
  else none

def trigWords (a : FP.Value .fp32) : Option (FP.Value .fp32 × FP.Value .fp32) :=
  if a=thetaLeftPhase then some (thetaLeftCos,thetaLeftSin)
  else if a=thetaRightPhase then some (thetaRightCos,thetaRightSin)
  else if a=frequencyLeftPhase then some (frequencyLeftCos,frequencyLeftSin)
  else if a=frequencyRightPhase then some (frequencyRightCos,frequencyRightSin)
  else if a=angleLeftPhase then some (angleLeftCos,angleLeftSin)
  else if a=angleRightPhase then some (angleRightCos,angleRightSin)
  else none

/-- Each new power and trigonometric result is certified at the exact
operand word. All other operations retain the shared rotary model.
The binary16 cast is represented exactly as its widened FP32 word. -/
def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := RotaryPair.model rest
  {base with
    literal := fun p d a => if a=1000000 then lit p 1000000 else base.literal p d a
    binary := fun p d op a b =>
      if op=.pow ∧ p=some .fp64 then
        ((powerWords (toDouble a) (toDouble b)).map Carrier.df).getD (base.binary p d op a b)
      else base.binary p d op a b
    unary := fun p op a =>
      match op with
      | .cos => ((trigWords (toSingle a)).map (fun w => Carrier.sf w.1)).getD (base.unary p op a)
      | .sin => ((trigWords (toSingle a)).map (fun w => Carrier.sf w.2)).getD (base.unary p op a)
      | _ => base.unary p op a
    cast := fun p src dst a =>
      if dst=.fp16 then .sf (VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph.asHalf (toSingle a))
      else base.cast p src dst a}

theorem cos_word (rest : Algebra Carrier) (phase cosine sine : FP.Value .fp32)
    (h : trigWords phase = some (cosine,sine)) :
    (model rest).unary (some .fp32) .cos (.sf phase) = .sf cosine := by
  change ((trigWords phase).map (fun w => Carrier.sf w.1)).getD
    ((RotaryPair.model rest).unary (some .fp32) .cos (.sf phase)) = _
  rw [h]
  rfl

theorem sin_word (rest : Algebra Carrier) (phase cosine sine : FP.Value .fp32)
    (h : trigWords phase = some (cosine,sine)) :
    (model rest).unary (some .fp32) .sin (.sf phase) = .sf sine := by
  change ((trigWords phase).map (fun w => Carrier.sf w.2)).getD
    ((RotaryPair.model rest).unary (some .fp32) .sin (.sf phase)) = _
  rw [h]
  rfl

#axiomsClean cos_word
#axiomsClean sin_word
end
end VeriTile.Triton.FP.RotaryAngle
