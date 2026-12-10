import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedTotalize
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem cons_congr (A B : Algebra Ext) (st : ComputeStmt) (rest : List ComputeStmt)
    (he : ∀ s,step A st s=step B st s)
    (hs : ∀ b s,Safety.stepSafe A b st s ↔ Safety.stepSafe B b st s)
    (tail : BackendCongruent A B rest) : BackendCongruent A B (st::rest) := by
  intro s
  constructor
  · simp only [run,he]
    cases step B st s with
    | none=>rfl
    | some t=>exact (tail t).1
  · intro b
    rw [Safety.traceSafeList_cons,Safety.traceSafeList_cons,he,hs]
    apply and_congr_right
    intro _
    apply forall_congr'
    intro t
    exact imp_congr_right (fun _=>(tail t).2 b)

theorem nil_congr (A B : Algebra Ext) : BackendCongruent A B [] := by intro s; exact ⟨by simp [run],fun b=>by simp⟩
#axiomsClean cons_congr
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
