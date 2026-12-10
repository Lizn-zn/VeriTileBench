import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedPrefixSteps
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedSetupSteps
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedBodySteps
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedTailSteps
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedReference
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open FPSuccess SourcePointers
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

theorem condition_match (r : Rounding) (plans : Plans) (h : Host.Call) (c : Host.Config)
    (ha : h.aStorage=.fp32) (hb : h.bStorage=.fp32) (s : State Ext) :
    evalOp (model r plans) none (branch h c).condition s =
      evalOp (old r plans) none (branch h c).condition s := by
  cases hc : h.causal <;> cases hs : h.hasSeq
  all_goals simp [branch,Kernels.source,Host.Call.kernel,ha,hb,hc,hs,
    TypedSource.specialize,VeriTile.Bench.Repairs.BmmChunkFwd.Kernels.mainSource,
    VeriTile.Bench.Repairs.BmmChunkFwd._bmm_chunk_fwd_kernel_repairedKernel,Source.conditional?,Source.signedRange?,
    ComputeKernel.surfaceBody,evalOp_unfold,Option.bind,engine,Algebra.withDefaultPrecision,
    resolvePrecision,Ops.algebra,numeric,natLt,natLe,numericLt,numericLe,bop,old,actualOps]
  all_goals try rfl

theorem loop_match (r : Rounding) (plans : Plans) (h : Host.Call) (c : Host.Config)
    (ha : h.aStorage=.fp32) (hb : h.bStorage=.fp32) (stop : Int) (start : Int) (s : State Ext) :
    rangeInt (model r plans) "k" start stop 1 (parts h c).body s =
      rangeInt (old r plans) "k" start stop 1 (parts h c).body s := by
  induction start using (measure (fun i : Int => (stop-i).toNat)).wf.induction generalizing s with
  | h cur ih =>
    by_cases active : cur < stop
    · have less : (stop-(cur+1)).toNat < (stop-cur).toNat := by omega
      rw [rangeInt,rangeInt]
      simp only [Nat.one_ne_zero,if_false,active,if_true,body_match r plans h c ha hb]
      cases ran : run (old r plans) (parts h c).body (s.setReg "k" .int [] (fun _=>cur)) with
      | none=>rfl
      | some t=>exact ih (cur+1) less t
    · simp [rangeInt,active]
#axiomsClean condition_match
#axiomsClean loop_match
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
