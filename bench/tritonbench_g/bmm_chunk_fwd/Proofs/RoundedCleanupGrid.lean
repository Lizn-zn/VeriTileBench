import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedCleanup
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedIO
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface BmmIO.Native
noncomputable section
open Classical
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

abbrev CPID (p : Parameters) := Cleanup.PID (parameters p)
def cleanPrg (p : Parameters) (pid : CPID p) : LaunchProgram :=
  {clearRegisters:=Bool.true,pids:=pid.toPids,numPids:=some ((parameters p).grid Cleanup.config).toNumPids}
def cleanKernel (p : Parameters) : ComputeKernel :=
  Kernels.clearUpperKernel p.Out p.shape.chunk (p.shape.chunks*p.shape.groups)
def cleanInv (M : Algebra Ext) (p : Parameters) (pid : CPID p) : Invocation Ext :=
  (cleanPrg p pid).on (cleanKernel p) M

private theorem clean_schedule (r : Rounding) (plans : Plans) (p : Parameters)
    (ids : List (CPID p)) (s : State Ext) :
    runSchedule (ids.map (cleanInv (model r plans) p)) s =
      CleanupSource.schedule (model r plans) (.fin 0) (parameters p) ids s := by
  induction ids generalizing s with
  | nil=>rfl
  | cons i rest ih=>
    change (exec (model r plans) (cleanKernel p) (CleanupSource.atIndex (parameters p) s i)).bind _ =
      (exec (engine (CleanupSource.algebra (model r plans) (.fin 0))) (cleanKernel p) (CleanupSource.atIndex (parameters p) s i)).bind _
    unfold cleanKernel
    rw [cleanup_match]
    cases h : exec (engine (CleanupSource.algebra (model r plans) (.fin 0)))
      (Kernels.clearUpperKernel p.Out p.shape.chunk (p.shape.chunks*p.shape.groups)) (CleanupSource.atIndex (parameters p) s i)
    · rfl
    · exact ih _

theorem clean_run (r : Rounding) (plans : Plans) (p : Parameters) (ids : List (CPID p))
    (perm : ids.Perm (Finset.univ.toList : List (CPID p))) (s : State Ext) :
    ∃ t,runSchedule (ids.map (cleanInv (model r plans) p)) s=some t ∧
      ∀ q o,t.mem q o=if q=p.Out ∧ Cleanup.Upper (parameters p) o then .mk .fp32 (.fin 0) else s.mem q o := by
  obtain ⟨t,ran,mem⟩:=CleanupSource.successful_schedule (model r plans) (.fin 0) (parameters p) ids s
  refine ⟨t,(clean_schedule r plans p ids s).trans ran,?_⟩
  intro q o
  rw [mem,CleanupSource.fold_at]
  have regionOut : (parameters p).Out = p.Out := rfl
  rw [regionOut]
  have hm : o∈ids.flatMap (CleanupSource.addresses (parameters p)) ↔ Cleanup.Upper (parameters p) o := by
    rw [←Cleanup.image,←CleanupSource.addresses_eq]
    simp only [List.mem_flatMap,perm.mem_iff]
  by_cases hr : q=p.Out
  · by_cases hu : Cleanup.Upper (parameters p) o
    · simp only [hr,hu,and_self,if_true]
      exact Cleanup.fold_read _ _ _ _ (hm.mpr hu)
    · simp only [hr,hu,and_false,if_true,if_false]
      exact Cleanup.fold_frame _ _ _ _ (fun h=>hu (hm.mp h))
  · simp [hr,parameters]

theorem upper_bound (p : Parameters) (o : Nat) (ho : Cleanup.Upper (parameters p) o) : o < p.shape.outputSize := by
  obtain ⟨pid,i,j,act,rfl⟩ := (Cleanup.member _ _).mp ((Cleanup.image _ _).mpr ho)
  exact Cleanup.offset_bound _ _ _ _ act

theorem clean_safe (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (vals : (IO.FP.io p c).Inputs) (bounds : RegionName→Nat) (hb : (IO.FP.io p c).InBounds bounds vals)
    (pid : CPID p) (s : State Ext) : (cleanInv (model r plans) p pid).Safe bounds s := by
  exact actual_cleanup_safe r plans p pid bounds
    (fun off hu=>hb.2.1 (3:Fin 4) (⟨off,upper_bound p off hu⟩,()) trivial) s

#axiomsClean clean_run
#axiomsClean clean_safe
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
