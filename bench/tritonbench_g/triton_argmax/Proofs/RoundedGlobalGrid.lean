import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalCompleteSafety
import bench.support.FP.Rounded.ScheduleWrites
import bench.support.FP.Rounded.LaunchPermutation
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000

def kern (g : GlobalCall) (cand : Bool) := if cand then shifted g else first g

def firstJob (rd : Rounding) (plans : Plans) (g : GlobalCall) (cand : Bool) (pid : Nat) : Invocation Ext :=
  JITIO.firstLaunch (GModel rd plans) (kern g cand) g.config.size 0 pid

def pg (g : GlobalCall) (pid : Nat) : LaunchProgram :=
  let inv:=JITIO.firstLaunch Exact.back (first g) g.config.size 0 pid
  programOf inv inv.arguments

def pg₂ (g : GlobalCall) : LaunchProgram :=
  let inv:=JITIO.secondLaunch Exact.back (second g) g.config.blocks
  programOf inv inv.arguments

def stageTwo (rd : Rounding) (plans : Plans) (g : GlobalCall) : Invocation Ext :=
  JITIO.secondLaunch (GModel rd plans) (second g) g.config.blocks

theorem serial_global (rd : Rounding) (plans : Plans) (g : GlobalCall) (cand : Bool) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization (stages (kern g cand) (second g) g.config) xs) :
    ∃ work : List Nat, work.Perm (List.range g.config.blocks) ∧ runs xs rd plans=work.map (firstJob rd plans g cand)++[stageTwo rd plans g] := by
  have hh : Serialization [⟨kern g cand,(List.range g.config.blocks).map (pg g)⟩,⟨second g,[pg₂ g]⟩] xs := by
    simpa [stages,KernelLaunch.ofInvocations,pg,pg₂,List.map_map,Function.comp_def,programOf,JITIO.firstLaunch,JITIO.secondLaunch,JITIO.atProgram,JITIO.unchanged] using h
  obtain ⟨ps,tail,perm,ht,eq⟩:=(serialization_cons_iff _ _ _).mp hh
  have tailEq : tail=[(second g,pg₂ g)] := RoundedKernelPair.serialization_one_program _ _ _ |>.mp ht
  let work:=ps.map fun j=>j.pids 0
  have workPerm : work.Perm (List.range g.config.blocks) := by
    have e:=perm.map (fun j=>j.pids 0)
    simpa [work,pg,programOf,JITIO.firstLaunch,JITIO.atProgram,List.map_map,Function.comp_def] using e
  have psEq : ps=work.map (pg g) := by
    symm
    unfold work
    rw [List.map_map]
    calc
      _ = ps.map id := List.map_congr_left (by
        intro j hj
        obtain ⟨i,hi,rfl⟩:=List.mem_map.mp (perm.subset hj)
        rfl)
      _ = ps := List.map_id _
  refine ⟨work,workPerm,?_⟩
  rw [runs_eq_runsOn,eq,tailEq,psEq]
  simp [runsOn,List.map_append,List.map_map,Function.comp_def,firstJob,stageTwo,pg,pg₂,programOf,LaunchProgram.on,JITIO.firstLaunch,JITIO.secondLaunch,JITIO.atProgram,JITIO.unchanged]

def initialAt (s : State Ext) (pid : Nat) : State Ext := {s with pids:=fun ax=>if ax=0 then pid else s.pids ax}
def writes (pid : Nat) (reg : RegionName) (off : Nat) : Prop := (reg=BoundSource.V ∨ reg=Region.cast BoundSource.I) ∧ off=pid

def snapshot (rd : Rounding) (plans : Plans) (g : GlobalCall) (hp : 0<g.config.block) (before : State Ext) (pid : Nat) :=
  firstWritten rd plans g (initialAt before pid) hp

theorem first_memory_eq (rd : Rounding) (plans : Plans) (g : GlobalCall) (hp : 0<g.config.block) (s before : State Ext)
    (pid : Nat) (same : s.mem BoundSource.X=before.mem BoundSource.X) :
    ∀ reg off,writes pid reg off → (snapshot rd plans g hp s pid).mem reg off=(snapshot rd plans g hp before pid).mem reg off := by
  have equalIndex : firstIndex rd plans (initialAt s pid) BoundSource.X g.config.size g.config.block 0 hp=
      firstIndex rd plans (initialAt before pid) BoundSource.X g.config.size g.config.block 0 hp := by
    have eq : loadGlobal rd plans (initialAt s pid) BoundSource.X g.config.size g.config.block ((initialAt s pid).pids 0+0)=
        loadGlobal rd plans (initialAt before pid) BoundSource.X g.config.size g.config.block ((initialAt before pid).pids 0+0) := by
      funext lane
      simp [loadGlobal,initialAt,same]
    unfold firstIndex
    rw [eq]
    simp [initialAt]
  have equalValue : loadedValue rd plans (initialAt s pid) BoundSource.X g.config.size g.config.block 0 hp=
      loadedValue rd plans (initialAt before pid) BoundSource.X g.config.size g.config.block 0 hp := by
    unfold loadedValue
    rw [equalIndex]
    simp [initialAt,same]
  intro reg off hit
  rcases hit with ⟨rfl|rfl,rfl⟩
  all_goals simp only [snapshot,firstWritten,equalIndex,equalValue]
  all_goals simp [initialAt,State.write,BoundSource.V,BoundSource.I,Region.cast]

lemma snapshot_frame (rd : Rounding) (plans : Plans) (g : GlobalCall) (hp : 0<g.config.block) (s : State Ext) (pid : Nat)
    (reg : RegionName) (off : Nat) (outside : ¬writes pid reg off) : (snapshot rd plans g hp s pid).mem reg off=s.mem reg off := by
  unfold writes at outside
  simp [snapshot,firstWritten,initialAt,State.write]
  split
  · rename_i h; exact False.elim (outside ⟨Or.inr h.1,h.2⟩)
  · split
    · rename_i h; exact False.elim (outside ⟨Or.inl h.1,h.2⟩)
    · rfl

theorem local_execution (rd : Rounding) (plans : Plans) (g : GlobalCall) (cand : Bool) (hp : 0<g.config.block)
    (pid : Nat) (active : pid*g.config.block<g.config.size) (s before : State Ext)
    (bounded : boundedInput before g.config.size) (same : s.mem BoundSource.X=before.mem BoundSource.X) :
    ∃ t,(firstJob rd plans g cand pid).run s=some t ∧
      t.mem BoundSource.X=before.mem BoundSource.X ∧
      (∀ reg off,writes pid reg off →t.mem reg off=(snapshot rd plans g hp before pid).mem reg off) ∧
      (∀ reg off,¬writes pid reg off → t.mem reg off=s.mem reg off) := by
  let init:=initialAt s pid
  have valid : boundedInput init g.config.size := by simpa [init,initialAt,boundedInput,same] using bounded
  obtain ⟨t,ran,mem⟩:=first_run rd plans g init hp (by simpa [init,initialAt] using active) valid
  have mm : t.mem=(snapshot rd plans g hp s pid).mem := mem
  have frame : ∀ reg off,¬writes pid reg off→ t.mem reg off=s.mem reg off := by intro reg off outside;rw [mm];exact snapshot_frame _ _ _ _ _ _ _ _ outside
  refine ⟨t,?_,?_,?_,frame⟩
  · unfold firstJob Invocation.run
    rw [JITIO.firstLaunch_initial,JITIO.atProgram_initial]
    change exec (GModel rd plans) (kern g cand) (JITStage1.arguments init g.config.size 0)=some t
    cases cand
    · exact ran
    · exact (same_first g _ _).1.symm.trans ran
  · funext off
    rw [frame _ _ (by simp [writes,BoundSource.X,BoundSource.V,BoundSource.I,Region.cast]),same]
  · intro reg off h
    rw [mm]
    exact first_memory_eq rd plans g hp s before pid same reg off h

theorem grid_exec (rd : Rounding) (plans : Plans) (g : GlobalCall) (cand : Bool) (hp : 0<g.config.block)
    (work : List Nat) (valid : ∀ pid∈work,pid*g.config.block<g.config.size) (s : State Ext)
    (bounded : boundedInput s g.config.size) :
    ∃ t,runSchedule (work.map (firstJob rd plans g cand)) s=some t ∧
      (∀ pid∈work,∀ reg off,writes pid reg off→t.mem reg off=(snapshot rd plans g hp s pid).mem reg off) ∧
      (∀ reg off,(∀ pid∈work,¬writes pid reg off)→t.mem reg off=s.mem reg off) := by
  obtain ⟨t,ran,_,values,frame⟩ := schedule_writes (firstJob rd plans g cand)
    (fun pid=>pid*g.config.block<g.config.size) (fun state=>state.mem BoundSource.X=s.mem BoundSource.X) writes
    (fun pid reg off=>(snapshot rd plans g hp s pid).mem reg off)
    (by intro i j hi hj reg off wi wj; have eq:=wi.2.symm.trans wj.2; subst j;rfl)
    (fun pid act curr same=>local_execution rd plans g cand hp pid act curr s bounded same) work valid s rfl
  exact ⟨t,ran,values,frame⟩

#axiomsClean serial_global
#axiomsClean grid_exec
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
