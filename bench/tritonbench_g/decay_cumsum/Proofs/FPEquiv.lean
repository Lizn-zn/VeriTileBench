import bench.tritonbench_g.decay_cumsum.Proofs.RoundedWitness
import bench.tritonbench_g.decay_cumsum.Proofs.RoundedBridge
import bench.tritonbench_g.decay_cumsum.Proofs.RoundedCandidate
import bench.support.FP.Rounded.StrictLaunches

namespace VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open Geometry
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000

private def program (kind : Kind) (h : Call) (p : Phase) (prog : Program h p) (scale : ℝ) : LaunchProgram :=
  programOf (DecayIO.launch Exact.back kind h p prog scale)

specification equivalence (kind : Kind) (h : Call) (p : Phase) (prog : Program h p) (scale : ℝ)
    (R : Rules) : original kind h p prog scale ≡[R] candidate kind h p prog scale := by
  apply RoundedKernelPair.of_one_program_on R (p:=original kind h p prog scale)
    (q:=candidate kind h p prog scale) rfl
    (gp:=program kind h p prog scale) (gq:=program kind h p prog scale) rfl rfl
    (fun A=>∃ r plans,A=model r plans) (fun r plans=>⟨r,plans,rfl⟩)
  intro A good allowed vals pre bounds bounded s cells
  obtain ⟨rnd,plans,rfl⟩:=good
  let A:=model rnd plans
  let gp:=program kind h p prog scale
  let k:=Kernels.source kind h p scale
  let k':=Kernels.indexCommuted kind h p scale
  let old:=DecayIO.launch A kind h p prog scale
  let left:=gp.on k A
  let right:=gp.on k' A
  have input : (DecayIO.io A kind h p prog scale).InputBinding vals s :=
    cells.toInputBinding
  have adm : p∈phases h := pre.1
  obtain ⟨t,ran,_,frame⟩ := DecayIO.source_run A kind h p adm prog scale vals s input
  have oldSafe := DecayIO.schedule_safe A kind h p adm prog scale vals bounds bounded s
  change runSchedule [old] s=some t at ran
  rw [runSchedule_singleton] at ran
  change ScheduleSafe bounds [old] s at oldSafe
  rw [scheduleSafe_singleton] at oldSafe
  have same := source_compatible rnd plans kind h p scale (left.initial s)
  have runLeft : left.run s=some t := same.1.trans ran
  have runRight : right.run s=some t :=
    (same_execution A kind h p scale (left.initial s)).symm.trans runLeft
  have safeLeft : left.Safe bounds s := (same.2 bounds).mpr oldSafe
  have safeRight : right.Safe bounds s := (same_safety A kind h p scale bounds _).mp safeLeft
  refine ⟨?_,?_,t,t,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [left] s
    rwa [scheduleSafe_singleton]
  · change ScheduleSafe bounds [right] s
    rwa [scheduleSafe_singleton]
  · change runSchedule [left] s=some t
    rwa [runSchedule_singleton]
  · change runSchedule [right] s=some t
    rwa [runSchedule_singleton]
  · unfold ProgramIO.OutputsEqual
    intro o j active
    rfl

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
