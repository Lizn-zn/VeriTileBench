import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrimitives
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 25000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false

/-- The reference backend only totalizes the dotTyped primitive. -/
def totalize (A : Algebra Ext) : Algebra Ext :=
  { A with dotTyped := fun p l rr o opts {_} {_} {_} {_} a b => some ((A.dotTyped p l rr o opts a b).getD (fun _=>defaultValue _)) }

theorem old_eq (r : Rounding) (plans : Plans) : old r plans = totalize (model r plans) := rfl

end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
