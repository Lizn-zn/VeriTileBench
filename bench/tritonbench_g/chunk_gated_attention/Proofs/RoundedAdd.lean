import bench.tritonbench_g.chunk_gated_attention.Proofs.RoundedInnerShape
import bench.support.FP.Rounded.StrictLaunches
import bench.tritonbench_g.chunk_gated_attention.Proofs.HSourceFP
namespace VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ChunkGatedAttention
open VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.SourcePair
open VeriTile.Bench.TritonBenchG.ChunkGatedAttention
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def model := RoundedKernelPair.backend

theorem ext_add_comm (a b : Ext) : a.add b=b.add a := by
  cases a <;> cases b <;> simp [Ext.add,add_comm]

theorem commuted_op (r : Rounding) (plans : Plans) (m n : Nat) (s : State Ext) (a b : Op .real [m,n]) :
    FP.Structural.evalOp (model r plans) (some .fp32) (.add .real (.consSame (.consSame .nil)) a b) s =
      FP.Structural.evalOp (model r plans) (some .fp32) (.add .real (.consSame (.consSame .nil)) b a) s := by
  rw [evalOp_unfold,evalOp_unfold]
  change ((FP.Structural.evalOp (model r plans) (some .fp32) a s).bind fun va=>
      (FP.Structural.evalOp (model r plans) (some .fp32) b s).bind fun vb=>
      some (FP.Structural.bop ((model r plans).binary (some .fp32) .real .add) (.consSame (.consSame .nil)) va vb))=
    ((FP.Structural.evalOp (model r plans) (some .fp32) b s).bind fun vb=>
      (FP.Structural.evalOp (model r plans) (some .fp32) a s).bind fun va=>
      some (FP.Structural.bop ((model r plans).binary (some .fp32) .real .add) (.consSame (.consSame .nil)) vb va))
  cases ha : FP.Structural.evalOp (model r plans) (some .fp32) a s <;>
    cases hb : FP.Structural.evalOp (model r plans) (some .fp32) b s <;>
    simp only [Option.bind_none,Option.bind_some]
  congr 1
  funext i
  change r.apply _ (some .fp32) .real (Ext.add _ _) = r.apply _ (some .fp32) .real (Ext.add _ _)
  simp [Broadcast.leftIndex,Broadcast.rightIndex,ext_add_comm]


#axiomsClean commuted_op
end
end VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
