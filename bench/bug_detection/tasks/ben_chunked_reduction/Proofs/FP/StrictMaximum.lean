import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Witness
import VeriTile.Triton.Float.GuardedIO

namespace VeriTile.Bench.BugDetection.ben_chunked_reduction.StrictMaximum
open VeriTile Triton FP.Structural FP.Guarded
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier value32 zero32)
noncomputable section

/-- For the canonical pair encoding, the raw register (+1 BF16, +0 FP32)
cannot occur in a word state. Strict maximum certificates apply to word states. -/
theorem inconsistent_register (M : Algebra Carrier)
    (encoded : ∀ w : FP.Value .fp32, M.fp32Bits ⟨w.bits⟩ = value32 w)
    (s : State Carrier) :
    ¬ WordState M (s.setReg "a" .real [] (fun _ => (FP.ScalarOpsLaws.one .bf16, zero32))) := by
  intro hs
  have hr := hs.regs .real [] "a" _ (State.setReg_same ..) PUnit.unit
  obtain ⟨w, hw⟩ := hr _ (List.mem_singleton_self _)
  rw [encoded] at hw
  have hw32 : w = zero32 := congrArg Prod.snd hw
  subst w
  exact (by decide +kernel : value32 zero32 ≠ (FP.ScalarOpsLaws.one .bf16, zero32)) hw

#axiomsClean inconsistent_register
end
end VeriTile.Bench.BugDetection.ben_chunked_reduction.StrictMaximum
