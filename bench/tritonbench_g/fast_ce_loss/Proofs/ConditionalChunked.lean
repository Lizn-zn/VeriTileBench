import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedChunked
import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedPair
import bench.tritonbench_g.fast_ce_loss.Proofs.IOBinding
import bench.support.FP.Rounded.StrictLaunches

/-! Conditionally prove the unchanged public chunked-forward problem under the positive reduction width. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelExecution PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 25000

private def chunkProgram (p : Parameters) (row chunk : Nat) : LaunchProgram :=
  programOf (PublicIO.forwardInvocation Exact.back p row chunk Bool.true)

theorem chunked_equivalence_of_positive (p : Parameters) (row chunk : Nat) (positive : 0<p.block) (R : Rules) :
    equivalenceProblemChunked p row chunk R := by
  apply RoundedKernelPair.of_one_program R.assumptions
    (originalChunked p row chunk) (candidateChunked p row chunk) rfl
    (gp:=chunkProgram p row chunk) (gq:=chunkProgram p row chunk) rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  let start := ((chunkProgram p row chunk).on (KernelSource.chunked p) M).initial initial
  have hbound : (PublicIO.forwardIO Exact.back id id p row chunk Bool.true Bool.true).InBounds bounds vals := bounded
  have hbinding : (PublicIO.forwardIO Exact.back id id p row chunk Bool.true Bool.true).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have ht : label p start=forwardLabel p Bool.true vals := PublicIO.forward_label Exact.back p row chunk Bool.true Bool.true vals initial hbinding
  have safe : TraceSafe M bounds (KernelSource.chunked p) start := by
    apply ActualChunked.chunked_safe M bounds p start positive
    · exact bounded.2.1 (0:Fin 3) PUnit.unit trivial
    · intro lane active
      change row*p.logitsStride+(chunk*p.block+lane.val)<bounds p.logits
      exact PublicIO.forward_tile_bounds Exact.back p row chunk Bool.true Bool.true vals bounds hbound lane active
    · intro first active
      have h := hbound.2.1 (2 : Fin 3) PUnit.unit
        ⟨Or.inr first,by rwa [ht] at active⟩
      change row*p.logitsStride+(forwardLabel p Bool.true vals).toNat<bounds p.logits at h
      change row*p.logitsStride+(label p start).toNat<bounds p.logits
      rwa [ht]
    · intro first
      exact bounded.2.2.1 (1:Fin 2) PUnit.unit (Or.inr first)
    · exact bounded.2.2.1 (0:Fin 2) PUnit.unit trivial
  obtain ⟨final,ran,oldFrame⟩ := ActualChunked.chunked_complete M p start positive
  have frame : (IO.FP.io p (.chunked row chunk)).Frame vals initial final := by
    intro r o outside
    exact oldFrame r o (fun first=>outside.1 (1:Fin 2) PUnit.unit (Or.inr first)) (outside.1 (0:Fin 2) PUnit.unit trivial)
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(chunkProgram p row chunk).on (KernelSource.chunked p) M] initial
    rw [scheduleSafe_singleton]; exact safe
  · change ScheduleSafe bounds [(chunkProgram p row chunk).on (SourceEquivalence.chunkedProgram Bool.true p).kernel M] initial
    rw [scheduleSafe_singleton]; exact ((ActualPair.chunked_congr M p start).2 bounds).mp safe
  · change runSchedule [(chunkProgram p row chunk).on (KernelSource.chunked p) M] initial=some final
    rw [runSchedule_singleton]; exact ran
  · change runSchedule [(chunkProgram p row chunk).on (SourceEquivalence.chunkedProgram Bool.true p).kernel M] initial=some final
    rw [runSchedule_singleton]; exact (ActualPair.chunked_congr M p start).1.symm.trans ran
  · intro o j active; rfl

#axiomsClean chunked_equivalence_of_positive
end
end VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
