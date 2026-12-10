import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedTotalize
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 1000000
set_option maxRecDepth 30000

theorem offset_eval (A : Algebra Ext) (s : State Ext) (name : String) (d : Nat) :
    evalOp A none (.mul .nat .nil (.ref .nat [] name) (.constNat d)) s =
      evalOp (totalize A) none (.mul .nat .nil (.ref .nat [] name) (.constNat d)) s := by
  simp only [evalOp_unfold,numeric]

#axiomsClean offset_eval
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
