import bench.support.FP.Lemmas.RotaryAngle.AngleExecution
import bench.bug_detection.tasks.rope_theta_mismatch.Proofs.FP.AngleModel
import bench.support.FP.Lemmas.RotaryPair.Output
import bench.support.FP.Lemmas.RotaryAngle.AngleOutput
set_option autoImplicit false
namespace VeriTile.Triton.FP.RotaryAngle
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (Carrier offset inputAt)
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 12000000
set_option linter.unusedSimpArgs false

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
end
end VeriTile.Triton.FP.RotaryAngle

