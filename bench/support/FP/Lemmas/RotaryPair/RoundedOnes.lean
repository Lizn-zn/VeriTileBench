import bench.support.FP.Rounded.Exact
import bench.support.FP.Lemmas.RotaryPair.RoundedGeneric
/-! RoPE on the all-ones input in the backend that never rounds. Every output
is `cos θ ± sin θ` for the angle `θ` of its row and column, or `1` outside the
rotated width. Shared by the RoPE counterexamples. -/
namespace VeriTile.Triton.FP.RotaryPair.Ones
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.RotaryPair
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- Every cell holds the bf16 value one. -/
def ones : State Ext where
  mem := fun _ _ => Cell.mk .bf16 (Ext.fin 1)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem input_one (r j : Nat) : Generic.inputAt ones r j = Ext.fin 1 := rfl

def sign (v : Variant) (j : Nat) : ℝ := if rotateFirst v j = Bool.true then -1 else 1

def theta (v : Variant) (sequence r j : Nat) : ℝ :=
  ((r % sequence + direction v : ℕ) : ℝ) * (10000.0 : ℝ) ^ (-2.0 * (channel v j : ℝ) / denominator v)

def value (v : Variant) (sequence r j : Nat) : ℝ :=
  if j < activeWidth v then
    1 * Real.cos (theta v sequence r j) + sign v j * Real.sin (theta v sequence r j)
  else 1

theorem scalar_ones (v : Variant) (sequence r j : Nat) :
    Generic.scalarResult back v sequence ones r j = Ext.fin (value v sequence r j) := by
  have ten : (0:ℝ) < 10000.0 := by norm_num
  have d128 : (128.0:ℝ) ≠ 0 := by norm_num
  have d32 : (32.0:ℝ) ≠ 0 := by norm_num
  cases v <;>
    simp only [Generic.scalarResult, Generic.phase, Generic.frequency, input_one, back_mul,
      back_div _ _ _ _ d128, back_div _ _ _ _ d32, back_pow _ _ _ _ ten, back_literal, back_cast,
      back_fromNat, back_neg, back_cos, back_sin, rotationHalf, denominator, direction, value, theta,
      sign, Bool.false_eq_true, if_true, if_false] <;>
    split_ifs <;> simp only [back_mul, back_add, back_cast]

theorem cell (v : Variant) (rows sequence : Nat) (row : Fin rows) (j : Fin 128) :
    (Generic.execution back v rows sequence ones).val.mem "out" (row.val*128+j.val) =
      Cell.mk .bf16 (Ext.fin (value v sequence row.val j.val)) := by
  have h := Generic.output_cell back v rows sequence ones (row,j,PUnit.unit)
  rw [scalar_ones] at h
  exact h

theorem cell_at (v : Variant) (rows sequence : Nat) (row : Fin rows) (j : Fin 128) (k : Nat)
    (hk : row.val*128+j.val = k) :
    (Generic.execution back v rows sequence ones).val.mem "out" k =
      Cell.mk .bf16 (Ext.fin (value v sequence row.val j.val)) := by
  subst hk; exact cell v rows sequence row j

theorem cells_ne {x y : ℝ} (h : x ≠ y) :
    mapCell id (Cell.mk .bf16 (Ext.fin x)) ≠ mapCell (α := Ext) id (Cell.mk .bf16 (Ext.fin y)) := by
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact h values

/-! ### The trigonometric facts the counterexamples use -/

theorem cos_add_sin_one : (1 : ℝ) < Real.cos 1 + Real.sin 1 := by
  have c := Real.cos_one_pos
  have s : 0 < Real.sin 1 := Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three])
  have sq := Real.sin_sq_add_cos_sq 1
  nlinarith [mul_pos c s]

theorem cos_sub_sin_lt {t : ℝ} (pos : 0 < t) (le : t ≤ 1) : Real.cos t - Real.sin t < 1 := by
  have s : 0 < Real.sin t := Real.sin_pos_of_pos_of_lt_pi pos (by linarith [Real.pi_gt_three])
  linarith [Real.cos_le_one t]

end
end VeriTile.Triton.FP.RotaryPair.Ones
