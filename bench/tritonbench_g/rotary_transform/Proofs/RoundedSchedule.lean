import bench.tritonbench_g.rotary_transform.Proofs.RoundedLocal
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.RotaryTransformTileChecked.Actual
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RotaryTransform
open ProgramModel (MetadataBinding pid)
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000


def program (c : Config) (pid : Program) : LaunchProgram :=
  {pids:=fun ax=>if ax=0 then pid.1 else if ax=1 then pid.2.1 else pid.2.2
   numPids:=some (fun ax=>if ax=0 then c.shape.rowBlocks else if ax=1 then c.shape.batches else c.shape.heads)}

def job (M : Algebra Ext) (c : Config) (cu64 off64 : Bool) (pid : Program) : Invocation Ext :=
  (program c pid).on (TypedExecution.kernel c.shape cu64 off64) M

def writes (c : Config) (w : Work) (r : RegionName) (o : Nat) : Prop :=
  r=KernelAlgebra.regionName c.shape.output ∧ (o=c.cell w Bool.false ∨ o=c.cell w Bool.true)

theorem program_data (c : Config) (valid : c.Valid) (M : Algebra Ext) (pid : Program)
    (legal : pid∈programs c) (cu64 off64 : Bool) (s : State Ext) (md : MetadataBinding c s) :
    ∃ t, (job M c cu64 off64 pid).run s=some t ∧ MetadataBinding c t ∧
      (∀ r o, (∀ w∈programWork c pid, ¬writes c w r o) → t.mem r o=s.mem r o) ∧
      (∀ w∈programWork c pid,∀ odd, t.mem (KernelAlgebra.regionName c.shape.output) (c.cell w odd)=
        Cell.mk .real (component (pairValues c (ops M) w (view M s)) odd)) := by
  let entry := (job M c cu64 off64 pid).initial s
  have entryMD : MetadataBinding c entry := ⟨md.cumulative,md.offsets⟩
  have b : entry.pids 1<c.shape.batches := List.mem_range.mp (List.mem_product.mp (List.mem_product.mp legal).2).1
  have h : entry.pids 2<c.shape.heads := List.mem_range.mp (List.mem_product.mp (List.mem_product.mp legal).2).2
  have hp : ProgramModel.pid entry=pid := by cases pid; rfl
  let t := TypedExecution.resultState M c.shape entry
  have ran : (job M c cu64 off64 pid).run s=some t :=
    TypedExecution.execution_result M c.shape cu64 off64 entry
  have mem : t.mem=(result c.shape M entry).mem := by
    have got := memory_result M c.shape cu64 off64 entry
    rw [TypedExecution.execution_result] at got
    exact Option.some.inj got
  have frame : ∀ r o,(∀ w∈programWork c pid, ¬writes c w r o) → t.mem r o=s.mem r o := by
    intro r o outside
    rw [mem]
    by_cases reg : r=KernelAlgebra.regionName c.shape.output
    · subst r
      apply result_frame c valid M entry entryMD b h
      intro w hw written
      exact outside w (by rwa [hp] at hw) ⟨rfl,written.2⟩
    · exact result_other c.shape M entry r o reg
  have other (r : RegionName) (o : Nat) (hr : r≠KernelAlgebra.regionName c.shape.output) :=
    frame r o (fun _ _ hw=> hr hw.1)
  refine ⟨t,ran,⟨?_,?_⟩,frame,?_⟩
  · intro hv i hi
    rw [other "cu" i (by cases k:c.shape.inplace <;> simp [Shape.output,KernelAlgebra.regionName,k])]
    exact md.cumulative hv i hi
  · intro ht i hi
    rw [other "offsets" i (by cases k:c.shape.inplace <;> simp [Shape.output,KernelAlgebra.regionName,k])]
    exact md.offsets ht i hi
  · intro w hw odd
    rw [mem]
    have member : w∈programWork c (ProgramModel.pid entry) := by rwa [hp]
    exact result_work c valid M entry entryMD b h w member odd

theorem disjoint (c : Config) (valid : c.Valid) (v w : Work)
    (hv : c.Active v) (hw : c.Active w) (ne : v≠w) (odd : Bool) :
    ¬writes c v (KernelAlgebra.regionName c.shape.output) (c.cell w odd) := by
  intro hit
  exact disjoint_cell c valid v w hv hw ne odd ⟨rfl,hit.2⟩

theorem preserves (c : Config) (valid : c.Valid) (M : Algebra Ext) (p : Program)
    (w : Work) (hw : c.Active w) (ne : w∉programWork c p) (s t : State Ext)
    (frame : ∀ r o,(∀ v∈programWork c p,¬writes c v r o) → t.mem r o=s.mem r o) :
    pairValues c (ops M) w (view M t)=pairValues c (ops M) w (view M s) := by
  have hx (odd : Bool) : t.mem "x" (c.cell w odd)=s.mem "x" (c.cell w odd) := by
    apply frame
    intro v hv hit
    have av : c.Active v := of_decide_eq_true (List.mem_filter.mp hv).2
    exact disjoint_cell c valid v w av hw (fun eq=>ne (eq ▸ hv)) odd ⟨rfl,hit.2⟩
  have hco : t.mem "cos" (c.coeff w)=s.mem "cos" (c.coeff w) := by
    apply frame
    intro v hv hit
    have h := hit.1
    cases k:c.shape.inplace <;> simp [Shape.output,KernelAlgebra.regionName,k] at h
  have hsi : t.mem "sin" (c.coeff w)=s.mem "sin" (c.coeff w) := by
    apply frame
    intro v hv hit
    have h := hit.1
    cases k:c.shape.inplace <;> simp [Shape.output,KernelAlgebra.regionName,k] at h
  simp only [pairValues,view,KernelAlgebra.memory,KernelAlgebra.regionName,hx,hco,hsi]

theorem complete (M : Algebra Ext) (c : Config) (valid : c.Valid) (cu64 off64 : Bool)
    (ids : List Program) (legal : ∀ i∈ids, i∈programs c)
    (unique : (ids.flatMap (programWork c)).Nodup) (initial : State Ext) (md : MetadataBinding c initial) :
    ∃ final, runSchedule (ids.map (job M c cu64 off64)) initial=some final ∧
      (∀ r o,(∀ w∈ids.flatMap (programWork c), ¬writes c w r o) → final.mem r o=initial.mem r o) ∧
      (∀ w∈ids.flatMap (programWork c),∀ odd,
        final.mem (KernelAlgebra.regionName c.shape.output) (c.cell w odd)=
          Cell.mk .real (component (pairValues c (ops M) w (view M initial)) odd)) := by
  induction ids generalizing initial with
  | nil => exact ⟨initial,rfl,by intros; rfl,by simp⟩
  | cons p ids ih =>
    simp only [List.flatMap_cons] at unique ⊢
    obtain ⟨t,ran,mt,frameT,readT⟩ := program_data c valid M p (legal p (by simp)) cu64 off64 initial md
    have uniq := List.nodup_append.mp unique
    obtain ⟨u,rest,frameU,readU⟩ := ih (fun p h=>legal p (by simp [h])) uniq.2.1 t mt
    refine ⟨u,by simp only [List.map_cons,runSchedule,ran,Option.bind_some,rest],?_,?_⟩
    · intro r o outside
      exact (frameU r o (fun v hv=>outside v (List.mem_append_right _ hv))).trans
        (frameT r o (fun v hv=>outside v (List.mem_append_left _ hv)))
    · intro w hw odd
      rcases List.mem_append.mp hw with hw|hw
      · have activeW : c.Active w := of_decide_eq_true (List.mem_filter.mp hw).2
        rw [frameU _ _ (fun v hv=>disjoint c valid v w
          (by obtain ⟨pid,_,hv⟩:=List.mem_flatMap.mp hv; exact of_decide_eq_true (List.mem_filter.mp hv).2)
          activeW (fun eq=>uniq.2.2 w hw v hv eq.symm) odd)]
        exact readT w hw odd
      · have activeW : c.Active w := by
          obtain ⟨pid,_,hm⟩:=List.mem_flatMap.mp hw
          exact of_decide_eq_true (List.mem_filter.mp hm).2
        rw [readU w hw odd,preserves c valid M p w activeW (fun hm=>uniq.2.2 w hm w hw rfl) initial t frameT]

#axiomsClean program_data
#axiomsClean complete
end
end VeriTile.Bench.Repairs.RotaryTransformTileChecked.Actual
