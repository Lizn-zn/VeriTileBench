import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.KernelReplay
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Witness
import bench.support.FP.Lemmas.MaskFill.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Choice
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.MatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.RouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.RouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.Score
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

theorem constant_top (rest : Algebra Carrier) (s : State Carrier) (routed : Routed s.mem 6) :
    topValues rest s.mem=fun _=>value32 half32 := by
  funext i
  unfold topValues topValuesWith
  rw [routed.score i.1 i.2.1.val i.2.1.isLt,read_word]
  rfl

theorem profile_add32 (rest : Algebra Carrier) (a b : FP.Value .fp32) :
    (profile rest).binary p32 .real .add (value32 a) (value32 b) = value32 (FP.add .ieeeValue a b) := rfl

theorem profile_div32 (rest : Algebra Carrier) (a b : FP.Value .fp32) :
    (profile rest).binary p32 .real .div (value32 a) (value32 b) = value32 (FP.div .ieeeValue a b) := rfl

theorem profile_mul32 (rest : Algebra Carrier) (a b : FP.Value .fp32) :
    (profile rest).binary p32 .real .mul (value32 a) (value32 b) = value32 (FP.mul .ieeeValue a b) := rfl

theorem profile_narrow (rest : Algebra Carrier) (v : FP.Value .fp32) :
    (profile rest).cast none .real .bf16 (value32 v) = value16 (FP.cast .bf16 .ieeeValue v) := rfl

theorem scale_literal (rest : Algebra Carrier) :
    (profile rest).literal p32 .real 2.826 = value32 scale32 := by
  change (if (2.826 : ℝ) = 2.826 then value32 scale32 else _) = _
  rw [if_pos rfl]

theorem epsilon_literal (rest : Algebra Carrier) :
    (profile rest).literal p32 .real 0.00000000000000000001 = value32 epsilon32 := by
  unfold profile
  simp only
  rw [if_neg (by norm_num), if_pos trivial]

theorem sum_of_six_halves :
    (List.finRange 6).foldl (fun a _ => FP.add .ieeeValue a half32) zero32 =
      FP.Value.ofBits .fp32 0x40400000 := by decide +kernel

theorem fold_constant_top (rest : Algebra Carrier) (i : TileIndex [16,6]) :
    (profile rest).reduceSum p32 (shape := [16,6]) 1 Bool.true (fun _ => value32 half32)
      (i.1, 0, PUnit.unit) = value32 (FP.Value.ofBits .fp32 0x40400000) := by
  change value32 ((List.finRange 6).foldl (fun a _ => FP.add .ieeeValue a half32) zero32) = _
  exact congrArg value32 sum_of_six_halves

theorem old_weight_formula :
    weight16 Bool.false = FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue
      (FP.div .ieeeValue half32 (FP.add .ieeeValue (FP.Value.ofBits .fp32 0x40400000) epsilon32)) scale32) := rfl

theorem new_weight_formula :
    weight16 Bool.true = FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue half32 scale32) := rfl

theorem original_operation (M : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (i : TileIndex [16,6]) (scores : topValuesWith M mem = fun _ => value32 half32) :
    normalizedWeightWith M Bool.false mem i =
      M.cast none .real .bf16 (M.binary p32 .real .mul
        (M.binary p32 .real .div (value32 half32)
          (M.binary p32 .real .add
            (M.reduceSum p32 (shape := [16,6]) 1 Bool.true (fun _ => value32 half32) (i.1,0,PUnit.unit))
            (M.literal p32 .real 0.00000000000000000001)))
        (M.literal p32 .real 2.826)) := by
  unfold normalizedWeightWith
  rw [scores]
  rfl

theorem candidate_operation (M : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (i : TileIndex [16,6]) (scores : topValuesWith M mem = fun _ => value32 half32) :
    normalizedWeightWith M Bool.true mem i =
      M.cast none .real .bf16 (M.binary p32 .real .mul (value32 half32) (M.literal p32 .real 2.826)) := by
  unfold normalizedWeightWith
  rw [scores]
  rfl

attribute [local irreducible] profile weight16 in
theorem scalar_output (rest : Algebra Carrier) (x : Carrier) (a : FP.Value .fp32)
    (input : x = value32 a) :
    (profile rest).cast none .real .bf16 ((profile rest).binary p32 .real .mul x
      ((profile rest).literal p32 .real 2.826)) =
      value16 (FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue a scale32)) := by
  have product := congrArg₂ ((profile rest).binary p32 .real .mul) input (scale_literal rest)
  have converted := congrArg ((profile rest).cast none .real .bf16)
    (product.trans (profile_mul32 rest a scale32))
  exact converted.trans (profile_narrow rest (FP.mul .ieeeValue a scale32))

attribute [local irreducible] profile weight16 in
theorem original_probability_word (rest : Algebra Carrier) (s : State Carrier)
    (routed : Routed s.mem 6) (i : TileIndex [16,6]) :
    normalizedWeight rest Bool.false s.mem i = value16 (weight16 Bool.false) := by
  let M := profile rest
  let sum := FP.Value.ofBits .fp32 0x40400000
  let denominator := FP.add .ieeeValue sum epsilon32
  let actualSum := M.reduceSum p32 (shape := [16,6]) 1 Bool.true (fun _ => value32 half32) (i.1,0,PUnit.unit)
  let actualDenominator := M.binary p32 .real .add actualSum (M.literal p32 .real 0.00000000000000000001)
  let quotient := M.binary p32 .real .div (value32 half32) actualDenominator
  have decoded := original_operation M s.mem i (constant_top rest s routed)
  have add : actualDenominator = value32 denominator :=
    (congrArg₂ (M.binary p32 .real .add) (fold_constant_top rest i) (epsilon_literal rest)).trans
      (profile_add32 rest sum epsilon32)
  have divide : quotient = value32 (FP.div .ieeeValue half32 denominator) :=
    (congrArg (M.binary p32 .real .div (value32 half32)) add).trans (profile_div32 rest half32 denominator)
  have result := scalar_output rest quotient (FP.div .ieeeValue half32 denominator) divide
  exact decoded.trans (result.trans (congrArg value16 old_weight_formula.symm))

attribute [local irreducible] profile weight16 in
theorem candidate_probability_word (rest : Algebra Carrier) (s : State Carrier)
    (routed : Routed s.mem 6) (i : TileIndex [16,6]) :
    normalizedWeight rest Bool.true s.mem i = value16 (weight16 Bool.true) := by
  have decoded := candidate_operation (profile rest) s.mem i (constant_top rest s routed)
  have result := scalar_output rest (value32 half32) half32 rfl
  exact decoded.trans (result.trans (congrArg value16 new_weight_formula.symm))

theorem probability_word (rest : Algebra Carrier) (candidate : Bool) (s : State Carrier)
    (routed : Routed s.mem 6) (i : TileIndex [16,6]) :
    normalizedWeight rest candidate s.mem i = value16 (weight16 candidate) := by
  cases candidate
  · exact original_probability_word rest s routed i
  · exact candidate_probability_word rest s routed i

theorem zero_literal (rest : Algebra Carrier) (precision : Option ComputeDType) :
    (profile rest).literal precision .real 0=value32 zero32 := by
  have h := literal_zero rest precision
  have corresponding : (VeriTile.Triton.FP.OnlineSoftmax.profile rest).literal precision .real 0=value32 zero32 := h
  unfold profile
  simp only
  rw [if_neg (by norm_num),if_neg (by norm_num),corresponding]

theorem zero_tile (rest : Algebra Carrier) (i : TileIndex [16,2048]) : zerosTile rest i=value16 zero16 := by
  have cast : (profile rest).cast none .real .bf16 (value32 zero32)=value16 zero16 :=
    congrArg value16 narrow_zero
  simp only [zerosTile,zerosWith,zero_literal,cast]

#axiomsClean probability_word
#axiomsClean zero_tile
end
end VeriTile.Triton.FP.MoETopKRenorm

