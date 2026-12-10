import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedIO
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface SourcePointers BmmIO.Native
noncomputable section
open Classical
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def mainValue (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (initial : State Ext) (pid : PID p c) (region : RegionName) (off : Nat) : Cell Ext :=
  if h : ∃ i,activeLane p c pid i ∧ off=offset p c pid i then
    laneCell r plans p c pid initial (Classical.choose h)
  else .mk .fp32 (.fin 0)

private theorem local_run (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (nonempty : p.shape.outputSize≠0) (initial : State Ext) (sep : DisjointReads p c)
    (pid : PID p c) (s : State Ext) (hs : ReadStable p c initial s) :
    ∃ t,(inv (model r plans) p c pid).run s=some t ∧ ReadStable p c initial t ∧
      (∀ q o,writes p c pid q o → t.mem q o=mainValue r plans p c initial pid q o) ∧
      (∀ q o,¬writes p c pid q o → t.mem q o=s.mem q o) := by
  obtain ⟨t,ran,outputs,frame⟩:=local_post r plans p c pid s
  refine ⟨t,ran,preserve_reads p c sep pid s t initial hs frame,?_,frame⟩
  intro q o hw
  obtain ⟨rfl,i,hi,he⟩:=hw
  have hex : ∃ j,activeLane p c pid j ∧ o=offset p c pid j := ⟨i,hi,he⟩
  rw [mainValue,dif_pos hex]
  have hcell : t.mem p.Out o = laneCell r plans p c pid s i := (congrArg (t.mem p.Out) he).trans (outputs i hi)
  rw [hcell]
  have chosen:=Classical.choose_spec hex
  have eq := unique_lane p c pid i (Classical.choose hex) hi chosen.1 (he.symm.trans chosen.2)
  rw [←eq]
  exact congrArg (Cell.mk .fp32) (output_stable r plans p c nonempty pid hi.1 initial s hs i)

theorem main_run (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (nonempty : p.shape.outputSize≠0) (initial : State Ext) (sep : DisjointReads p c)
    (ids : List (PID p c)) :
    ∃ t,runSchedule (ids.map (inv (model r plans) p c)) initial=some t ∧
      (∀ pid∈ids,∀ q o,writes p c pid q o→t.mem q o=mainValue r plans p c initial pid q o) ∧
      (∀ q o,(∀ pid∈ids,¬writes p c pid q o)→t.mem q o=initial.mem q o) := by
  obtain ⟨t,ran,stable,outputs,frame⟩ := schedule_writes (inv (model r plans) p c)
    (fun _=>True) (ReadStable p c initial) (writes p c) (mainValue r plans p c initial)
    (fun a b _ _ q o ha hb=>by rw [unique_owner p c a b q o ha hb])
    (fun pid _ s hs=>local_run r plans p c nonempty initial sep pid s hs)
    ids (fun _ _=>trivial) initial (readStable_refl p c initial)
  exact ⟨t,ran,outputs,frame⟩

theorem main_equal (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (s a b : State Ext) (as bs : List (PID p c)) (perm : as.Perm bs)
    (ao : ∀ pid∈as,∀ q o,writes p c pid q o→a.mem q o=mainValue r plans p c s pid q o)
    (bo : ∀ pid∈bs,∀ q o,writes p c pid q o→b.mem q o=mainValue r plans p c s pid q o)
    (af : ∀ q o,(∀ pid∈as,¬writes p c pid q o)→a.mem q o=s.mem q o)
    (bf : ∀ q o,(∀ pid∈bs,¬writes p c pid q o)→b.mem q o=s.mem q o) : a.mem=b.mem := by
  funext q o
  by_cases hit : ∃ pid∈as,writes p c pid q o
  · obtain ⟨pid,ha,hw⟩:=hit
    exact (ao pid ha q o hw).trans (bo pid (perm.mem_iff.mp ha) q o hw).symm
  · have fa : ∀ pid∈as,¬writes p c pid q o := fun pid mem hw=>hit ⟨pid,mem,hw⟩
    have fb : ∀ pid∈bs,¬writes p c pid q o := fun pid mem hw=>fa pid (perm.mem_iff.mpr mem) hw
    exact (af q o fa).trans (bf q o fb).symm

def candidateInv (M : Algebra Ext) (p : Parameters) (c : Host.Config) (pid : PID p c) : Invocation Ext :=
  (prg p c pid).on (Kernels.indexCommutedKernel (parameters p) c) M

theorem schedules_same (M : Algebra Ext) (p : Parameters) (c : Host.Config) (ids : List (PID p c)) (s : State Ext) :
    runSchedule (ids.map (inv M p c)) s=runSchedule (ids.map (candidateInv M p c)) s ∧
    ∀ bounds,ScheduleSafe bounds (ids.map (inv M p c)) s ↔ ScheduleSafe bounds (ids.map (candidateInv M p c)) s :=
  schedule_congruence (inv M p c) (candidateInv M p c)
    (fun i t=>(same_source M (parameters p) c ((inv M p c i).initial t)).1)
    (fun i t b=>(same_source M (parameters p) c ((inv M p c i).initial t)).2 b) ids s

theorem map_safe {ι : Type} (ids : List ι) (job : ι→Invocation Ext) (bounds : RegionName→Nat)
    (safe : ∀ i s,(job i).Safe bounds s) (s : State Ext) : ScheduleSafe bounds (ids.map job) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons i rest ih=>exact ⟨safe i s,fun t _=>ih t⟩

#axiomsClean main_run
#axiomsClean main_equal
#axiomsClean schedules_same
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
