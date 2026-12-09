import bench.support.FP.Lemmas.RotaryPair.Execution
namespace VeriTile.Triton.FP.RotaryPair
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 12000000
set_option linter.unusedSimpArgs false

def channel (v : Variant) (j : Nat) : Nat :=
  match v with
  | .interleaved => j / 2
  | .partialWidth => j % 16
  | _ => j % 64

def rotateFirst (v : Variant) (j : Nat) : Bool :=
  match v with
  | .interleaved => decide (j % 2 = 0)
  | .partialWidth => decide (j < 16)
  | _ => decide (j < 64)

def rotationPeer (v : Variant) (j : Nat) : Nat :=
  match v with
  | .interleaved => if j % 2 = 0 then j + 1 else j - 1
  | .partialWidth => if j < 16 then j + 16 else j - 16
  | _ => if j < 64 then j + 64 else j - 64

def rotationHalf (v : Variant) : Bool :=
  match v with
  | .widened | .interleaved | .bfAngle => Bool.false
  | _ => Bool.true

def activeWidth (v : Variant) : Nat := match v with
  | .partialWidth => 32
  | _ => 128

def direction (v : Variant) : Nat := match v with
  | .shifted => 1
  | _ => 0

def denominator (v : Variant) : ℝ := match v with
  | .partialWidth => 32.0
  | _ => 128.0

def frequency (M : Algebra Carrier) (v : Variant) (j : Nat) : Carrier :=
  let p := some ComputeDType.fp64
  let exponent := M.binary p .real .div
    (M.binary p .real .mul (M.literal p .real (-2.0))
      (M.cast p .real .real (M.fromNat (some .fp32) (channel v j))))
    (M.literal p .real (denominator v))
  M.cast (some .fp32) .real .real (M.binary p .real .pow (M.literal p .real 10000.0) exponent)

def phase (M : Algebra Carrier) (v : Variant) (sequence r j : Nat) : Carrier :=
  let p := some ComputeDType.fp32
  let position := M.cast p .real .real (M.fromNat p (r % sequence + direction v))
  let angle := M.binary p .real .mul position (frequency M v j)
  match v with
  | .bfAngle => M.cast p .bf16 .real (M.cast p .real .bf16 angle)
  | _ => M.cast p .real .real (M.cast p .real .real angle)

def inputAt (s : State Carrier) (r j : Nat) : Carrier :=
  (s.mem "q" (r*128+j)).read .bf16

def scalarResult (M : Algebra Carrier) (v : Variant) (sequence : Nat) (s : State Carrier)
    (r j : Nat) : Carrier :=
  let p := some ComputeDType.fp32
  let theta := phase M v sequence r j
  let cos := M.unary p .cos theta
  let sin := M.unary p .sin theta
  let x := inputAt s r j
  let z := inputAt s r (rotationPeer v j)
  if j < activeWidth v then
    if rotationHalf v then
      let x := M.cast none .bf16 .bf16 x
      let z := M.cast none .bf16 .bf16 z
      let z := if rotateFirst v j then M.unary none (.neg .bf16) z else z
      M.cast none .bf16 .bf16
        (M.binary none .bf16 .add
          (M.binary none .bf16 .mul x (M.cast none .real .bf16 cos))
          (M.binary none .bf16 .mul z (M.cast none .real .bf16 sin)))
    else
      let x := M.cast p .bf16 .real x
      let z := M.cast p .bf16 .real z
      let z := if rotateFirst v j then M.unary p (.neg .real) z else z
      M.cast none .real .bf16
        (M.binary p .real .add
          (M.binary p .real .mul x (M.cast p .real .real cos))
          (M.binary p .real .mul z (M.cast p .real .real sin)))
  else x

theorem execution_mem (M : Algebra Carrier) (v : Variant) (rows sequence : Nat) (s : State Carrier) :
    (execution M v rows sequence s).val.mem =
      ((TileShape.allIndices [rows,128]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16
          (scalarResult M v sequence s i.1.val i.2.1.val))) s).mem := by
  have fullWidth (j : Fin 128) : j.val < 128 := j.isLt
  cases v <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  all_goals
    simp only [offset, scalarResult, rotationPeer, rotationHalf, rotateFirst, activeWidth, phase,
      channel, direction, denominator, frequency, inputAt, bop, ofFloat, toFloat, integralMod,
      integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply,
      Nat.add_zero, Bool.false_eq_true, decide_eq_true_eq, fullWidth, if_true, ↓reduceIte, id_eq]

theorem output_cell (M : Algebra Carrier) (v : Variant) (rows sequence : Nat) (s : State Carrier)
    (i : TileIndex [rows,128]) :
    (execution M v rows sequence s).val.mem "out" (offset i) =
      Cell.mk .bf16 (scalarResult M v sequence s i.1.val i.2.1.val) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows = TileShape.linearIndex [rows,128] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,128]

theorem output_at (M : Algebra Carrier) (v : Variant) (rows sequence : Nat) (s : State Carrier)
    (row : Fin rows) (j : Fin 128) :
    (execution M v rows sequence s).val.mem "out" (row.val*128+j.val) =
      Cell.mk .bf16 (scalarResult M v sequence s row.val j.val) :=
  output_cell M v rows sequence s (row,j,PUnit.unit)

theorem output_value (M : Algebra Carrier) (v : Variant) (rows sequence : Nat) (s : State Carrier)
    (row : Fin rows) (j : Fin 128) (off : Nat) (word : FP.Value .bf16)
    (address : row.val*128+j.val=off)
    (result : scalarResult M v sequence s row.val j.val = Carrier.bf word) :
    (execution M v rows sequence s).val.mem "out" off = Cell.mk .bf16 (.bf word) := by
  rw [← address, output_at, result]

theorem execution_witness (M : Algebra Carrier) (v : Variant) (rows sequence : Nat) (s : State Carrier)
    (row : Fin rows) (j : Fin 128) (off : Nat) (word : FP.Value .bf16)
    (address : row.val*128+j.val=off)
    (result : scalarResult M v sequence s row.val j.val = Carrier.bf word) :
    ∃ t, run M (source v rows sequence).surfaceBody s=some t ∧
      t.mem "out" off = Cell.mk .bf16 (.bf word) :=
  ⟨(execution M v rows sequence s).val,(execution M v rows sequence s).property,
    output_value M v rows sequence s row j off word address result⟩

#axiomsClean execution_witness
#axiomsClean output_value
#axiomsClean output_at
#axiomsClean execution_mem
#axiomsClean output_cell
end
end VeriTile.Triton.FP.RotaryPair
