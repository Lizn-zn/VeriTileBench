import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedForward
import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedPair
import bench.tritonbench_g.fast_ce_loss.Proofs.IOBinding
import bench.support.FP.Rounded.StrictLaunches

/-! The existing public forward problem under the explicit positive block condition. Not an unconditional public headline. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelExecution PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 25000

private def forwProgram (p : Parameters) (row : Nat) : LaunchProgram :=
  programOf (PublicIO.forwardInvocation Exact.back p row 0 Bool.false)

theorem forward_equivalence_of_positive (p : Parameters) (row : Nat) (positive : 0<p.block) (R : Rules) :
    equivalenceProblemForward p row R := by
  apply RoundedKernelPair.of_one_program R.assumptions
    (originalForward p row) (candidateForward p row) rfl
    (gp:=forwProgram p row) (gq:=forwProgram p row) rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  let start := ((forwProgram p row).on (KernelSource.forward p) M).initial initial
  have hbound : (PublicIO.forwardIO Exact.back id id p row 0 Bool.false Bool.true).InBounds bounds vals := bounded
  have hbinding : (PublicIO.forwardIO Exact.back id id p row 0 Bool.false Bool.true).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have ht : label p start=forwardLabel p Bool.true vals := PublicIO.forward_label Exact.back p row 0 Bool.false Bool.true vals initial hbinding
  have safe : TraceSafe M bounds (KernelSource.forward p) start := by
    apply ActualForward.forward_safe M bounds p start positive
    · exact bounded.2.1 (0:Fin 3) PUnit.unit trivial
    · intro lane active
      change row*p.logitsStride+lane.val < bounds p.logits
      simpa using PublicIO.forward_tile_bounds Exact.back p row 0 Bool.false Bool.true vals bounds hbound lane (by simpa using active)
    · intro active
      have h := hbound.2.1 (2 : Fin 3) PUnit.unit
        ⟨Or.inl rfl,by rwa [ht] at active⟩
      change row*p.logitsStride+(forwardLabel p Bool.true vals).toNat < bounds p.logits at h
      change row*p.logitsStride+(label p start).toNat < bounds p.logits
      rwa [ht]
    · exact bounded.2.2.1 (1:Fin 2) PUnit.unit (Or.inl rfl)
    · exact bounded.2.2.1 (0:Fin 2) PUnit.unit trivial
  obtain ⟨final,ran,oldFrame⟩ := ActualForward.forward_complete M p start positive
  have frame : (IO.FP.io p (.forward row)).Frame vals initial final := by
    intro r o outside
    exact oldFrame r o (outside.1 (1:Fin 2) PUnit.unit (Or.inl rfl)) (outside.1 (0:Fin 2) PUnit.unit trivial)
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(forwProgram p row).on (KernelSource.forward p) M] initial
    rw [scheduleSafe_singleton]; exact safe
  · change ScheduleSafe bounds [(forwProgram p row).on (SourceEquivalence.forwardProgram Bool.true p).kernel M] initial
    rw [scheduleSafe_singleton]; exact ((ActualPair.forward_congr M p start).2 bounds).mp safe
  · change runSchedule [(forwProgram p row).on (KernelSource.forward p) M] initial=some final
    rw [runSchedule_singleton]; exact ran
  · change runSchedule [(forwProgram p row).on (SourceEquivalence.forwardProgram Bool.true p).kernel M] initial=some final
    rw [runSchedule_singleton]; exact (ActualPair.forward_congr M p start).1.symm.trans ran
  · intro o j active; rfl

#axiomsClean forward_equivalence_of_positive
end
end VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
