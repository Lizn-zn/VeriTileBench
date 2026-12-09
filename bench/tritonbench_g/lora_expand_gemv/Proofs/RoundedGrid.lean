import bench.tritonbench_g.lora_expand_gemv.Proofs.RoundedExecution
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.StrictLaunches

namespace VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.Actual
open VeriTile Triton FP.Structural FPValue RoundedExt
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def program (g : Geometry) (q : Nat) : LaunchProgram :=
  {clearRegisters:=Bool.true
   pids:=fun ax=>if ax=0 then q%g.N else if ax=1 then q/g.N else 0
   numPids:=some (fun ax=>if ax=0 then g.N else if ax=1 then g.B else 1)}

def inv (p : Ports Ext) (g : Geometry) (q : Nat) : Invocation Ext :=
  (program g q).on (source .singleHalf .single g.parameters) p.model

def candidateInv (p : Ports Ext) (g : Geometry) (q : Nat) : Invocation Ext :=
  (program g q).on (unitSplitSource g.parameters) p.model

def entry (p : Ports Ext) (g : Geometry) (q : Nat) (s : State Ext) : State Ext :=
  (inv p g q).initial s

@[simp] theorem entry_mem (p : Ports Ext) (g : Geometry) (q : Nat) (s : State Ext) :
    (entry p g q s).mem=s.mem := rfl
@[simp] theorem entry_pid0 (p : Ports Ext) (g : Geometry) (q : Nat) (s : State Ext) :
    (entry p g q s).pids 0=q%g.N := rfl
@[simp] theorem entry_pid1 (p : Ports Ext) (g : Geometry) (q : Nat) (s : State Ext) :
    (entry p g q s).pids 1=q/g.N := rfl

def outOffset (g : Geometry) (q : Nat) := yoff g (q/g.N) (q%g.N)

def cell (p : Ports Ext) (g : Geometry) (q : Nat) (s : State Ext) : Cell Ext :=
  if (s.mem "I" (q/g.N)).read .int=-1 then s.mem "Y" (outOffset g q)
  else .mk .real (value p g (entry p g q s))

def StepMemory (p : Ports Ext) (g : Geometry) (q : Nat) (s : State Ext) : RegionName→Nat→Cell Ext :=
  (s.write "Y" (outOffset g q) (cell p g q s)).mem

def Metadata (g : Geometry) (raw : Nat→Int) (s : State Ext) : Prop :=
  ∀ b,b<g.B→(s.mem "I" b).read .int=logicalIndex g raw b

theorem step_source (p : Ports Ext) (g : Geometry) (raw : Nat→Int) (v : Valid g raw)
    (q : Nat) (hq : q<g.count) (s : State Ext) (metadata : Metadata g raw s) :
    ∃ t,(inv p g q).run s=some t ∧ t.mem=StepMemory p g q s := by
  have hc:=coordinates g q hq
  have positive : 0<g.N:=by omega
  let start:=entry p g q s
  have valid : (start.mem "I" (start.pids 1)).read .int=-1 ∨
      0≤(start.mem "I" (start.pids 1)).read .int := by
    change (s.mem "I" (q/g.N)).read .int=-1 ∨ 0≤(s.mem "I" (q/g.N)).read .int
    rw [metadata _ hc.2]
    rcases v.ids _ hc.2 with e|e
    · exact .inl e
    · exact .inr e.1
  obtain ⟨t,ran,mem⟩:=source_complete p g start positive valid
  refine ⟨t,ran,?_⟩
  rw [mem]
  simp only [memory,show start.mem=s.mem from rfl,show start.pids 1=q/g.N from rfl,show start.pids 0=q%g.N from rfl]
  by_cases skipped : (s.mem "I" (q/g.N)).read .int=-1
  · change (if (s.mem "I" (q/g.N)).read .int=-1 then s.mem else _) = _
    rw [if_pos skipped]
    funext r o
    by_cases h : r="Y" ∧ o=outOffset g q
    · rcases h with ⟨rfl,rfl⟩
      simp [StepMemory,cell,skipped,State.write]
    · simp [StepMemory,cell,skipped,State.write,h]
  · change (if (s.mem "I" (q/g.N)).read .int=-1 then s.mem else _) =_
    simp [StepMemory,cell,skipped,outOffset,State.write,show start.mem=s.mem from rfl]
    rfl

theorem step_metadata (p : Ports Ext) (g : Geometry) (raw : Nat→Int) (q : Nat) (s t : State Ext)
    (same : t.mem=StepMemory p g q s) (metadata : Metadata g raw s) : Metadata g raw t := by
  intro b hb
  simp [same,StepMemory,State.write,metadata b hb]

theorem step_other_cell (p : Ports Ext) (g : Geometry) (q k : Nat) (s t : State Ext)
    (same : t.mem=StepMemory p g q s) (different : outOffset g k≠outOffset g q) :
    cell p g k t=cell p g k s := by
  have hi : ∀ n,t.mem "I" n=s.mem "I" n := by intro n; simp [same,StepMemory,State.write]
  have hx : ∀ n,t.mem "X" n=s.mem "X" n := by intro n; simp [same,StepMemory,State.write]
  have hw : ∀ n,t.mem "W" n=s.mem "W" n := by intro n; simp [same,StepMemory,State.write]
  have hy : t.mem "Y" (outOffset g k)=s.mem "Y" (outOffset g k) := by
    simp [same,StepMemory,State.write,different]
  have vt : value p g (entry p g k t)=value p g (entry p g k s) := by
    unfold value
    have prod : products p g (entry p g k t)=products p g (entry p g k s) := by
      funext i
      unfold products inputValue weightValue
      simp only [entry_mem,entry_pid0,entry_pid1,hi,hx,hw]
    rw [prod]
    have each : (entry p g k t).mem "Y" (yoff g ((entry p g k t).pids 1) ((entry p g k t).pids 0))=
      (entry p g k s).mem "Y" (yoff g ((entry p g k s).pids 1) ((entry p g k s).pids 0)):=by simpa [outOffset] using hy
    rw [each]
  simp [cell,hi,hy,vt]

/-- Each invocation owns one output cell. This holds for all independent
permutations, even when ADD_INPUTS reads the previous output or -1 skips. -/
theorem grid_execution (p : Ports Ext) (g : Geometry) (raw : Nat→Int) (v : Valid g raw)
    (ids : List Nat) (inside : ∀ q∈ids,q<g.count)
    (unique : ids.Pairwise (fun q k=>outOffset g q≠outOffset g k))
    (s : State Ext) (metadata : Metadata g raw s) :
    ∃ t,runSchedule (ids.map (inv p g)) s=some t ∧
       (∀ q∈ids,t.mem "Y" (outOffset g q)=cell p g q s) ∧
       (∀ r o,(r≠"Y" ∨ ∀ q∈ids,o≠outOffset g q)→t.mem r o=s.mem r o) := by
  induction ids generalizing s with
  | nil => exact ⟨s,rfl,by simp,fun _ _ _=>rfl⟩
  | cons q qs ih =>
    obtain ⟨different,un⟩ := List.pairwise_cons.mp unique
    obtain ⟨mid,ran,hm⟩:=step_source p g raw v q (inside q (by simp)) s metadata
    obtain ⟨t,rr,values,frame⟩:=ih (fun k hk=>inside k (by simp [hk])) un mid
        (step_metadata p g raw q s mid hm metadata)
    refine ⟨t,?_,?_,?_⟩
    · simpa only [List.map_cons,runSchedule,ran,Option.bind_some] using rr
    · intro k hk
      rcases List.mem_cons.mp hk with eq|later
      · subst k
        rw [frame "Y" (outOffset g q) (.inr different)]
        simp [hm,StepMemory,State.write]
      · rw [values k later]
        exact step_other_cell p g q k s mid hm (Ne.symm (different k later))
    · intro r o outside
      rw [frame r o (outside.imp id (fun h k hk=>h k (by simp [hk])))]
      rcases outside with other|miss
      · simp [hm,StepMemory,State.write,other]
      · simp [hm,StepMemory,State.write,miss q (by simp)]

theorem serial (g : Geometry) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [RoundedFP.launch k g] xs) :
    ∃ ids : List Nat,ids.Perm (List.range g.count) ∧ xs=ids.map (fun q=>(k,program g q)) := by
  exact serialization_mapped k (List.range g.count) (program g)
    (fun p=>p.pids 1*g.N+p.pids 0) (fun q=>by
      change q/g.N*g.N+q%g.N=q
      simpa [Nat.mul_comm] using Nat.div_add_mod q g.N) xs
    (by simpa [RoundedFP.launch,program] using h)

#axiomsClean grid_execution
#axiomsClean serial
end
end VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.Actual
