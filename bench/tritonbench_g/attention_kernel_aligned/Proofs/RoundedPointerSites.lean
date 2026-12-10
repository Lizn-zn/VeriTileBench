import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixSuffix
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedDynamicPointer
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 30000

theorem prefixHalf_at_8 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixHalf p)[8]'(by change 8<23;decide)) s=step (totalize A) ((prefixHalf p)[8]'(by change 8<23;decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixHalf p)[8]'(by change 8<23;decide)) s ↔
      Safety.stepSafe (totalize A) b ((prefixHalf p)[8]'(by change 8<23;decide)) s := by
  exact ptr_statement A s "Q_block_ptr" p.q "q_offset" "start_m" [p.length,p.head] [p.blockM,p.head] [p.qRowStride,p.qColStride] p.blockM

theorem prefixBfloat_at_8 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[8]'(by change 8<23;decide)) s=step (totalize A) ((prefixBfloat p)[8]'(by change 8<23;decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[8]'(by change 8<23;decide)) s ↔
      Safety.stepSafe (totalize A) b ((prefixBfloat p)[8]'(by change 8<23;decide)) s := by
  exact ptr_statement A s "Q_block_ptr" p.q "q_offset" "start_m" [p.length,p.head] [p.blockM,p.head] [p.qRowStride,p.qColStride] p.blockM

theorem suffixHalf_at_1 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((suffixHalf p)[1]'(by change 1<3;decide)) s=step (totalize A) ((suffixHalf p)[1]'(by change 1<3;decide)) s ∧
    ∀ b, Safety.stepSafe A b ((suffixHalf p)[1]'(by change 1<3;decide)) s ↔
      Safety.stepSafe (totalize A) b ((suffixHalf p)[1]'(by change 1<3;decide)) s := by
  exact ptr_statement A s "O_block_ptr" p.output "o_offset" "start_m" [p.length,p.head] [p.blockM,p.head] [p.outRowStride,p.outColStride] p.blockM

theorem suffixBfloat_at_1 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((suffixBfloat p)[1]'(by change 1<3;decide)) s=step (totalize A) ((suffixBfloat p)[1]'(by change 1<3;decide)) s ∧
    ∀ b, Safety.stepSafe A b ((suffixBfloat p)[1]'(by change 1<3;decide)) s ↔
      Safety.stepSafe (totalize A) b ((suffixBfloat p)[1]'(by change 1<3;decide)) s := by
  exact ptr_statement A s "O_block_ptr" p.output "o_offset" "start_m" [p.length,p.head] [p.blockM,p.head] [p.outRowStride,p.outColStride] p.blockM

#axiomsClean ptr_statement
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
