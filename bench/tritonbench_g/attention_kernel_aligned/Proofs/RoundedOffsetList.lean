import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedOffsetEval
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 1000000
set_option maxRecDepth 30000

theorem offset_list (A : Algebra Ext) (s : State Ext) (name : String) (d : Nat) :
    evalOffsets A none [.mul .nat .nil (.ref .nat [] name) (.constNat d),.constNat 0] s =
    evalOffsets (totalize A) none [.mul .nat .nil (.ref .nat [] name) (.constNat d),.constNat 0] s := by
  simp only [evalOffsets.eq_1,evalOffsets.eq_2,offset_eval A s name d]
  have e : evalOp A none (.constNat 0) s=evalOp (totalize A) none (.constNat 0) s := by
    simp only [evalOp_unfold]
  rw [e]

#axiomsClean offset_list
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
