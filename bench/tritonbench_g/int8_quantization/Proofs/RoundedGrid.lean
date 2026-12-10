import bench.tritonbench_g.int8_quantization.Proofs.RoundedSafety
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def prg (w : Schedule.Program) : LaunchProgram := {pids:=fun _=>w.pid,setPids:=fun ax=>ax==0}
def kernel (candidate : Bool) (p : Parameters) (w : Schedule.Program) : ComputeKernel :=
  if candidate then _per_block_int8_repaired_candidateKernel (Grid.parameters p w)
  else _per_block_int8_repairedKernel (Grid.parameters p w)
def invocation (A : Algebra Ext) (candidate : Bool) (p : Parameters) (w : Schedule.Program) : Invocation Ext :=
  (prg w).on (kernel candidate p w) A

private theorem invocation_initial (A : Algebra Ext) (cand : Bool) (p : Parameters) (w : Schedule.Program) (s : State Ext) :
    (invocation A cand p w).initial s = Grid.atProgram s w := by
  simp [invocation,prg,LaunchProgram.on,Invocation.initial,bindRegisters,Grid.atProgram]

private theorem serial_chunks (p : Parameters) (candidate : Bool) (ids : List Schedule.Program)
    (xs : List (ComputeKernel×LaunchProgram))
    (hs : Serialization (ids.map fun w=>⟨kernel candidate p w,[prg w]⟩) xs) :
    xs=ids.map (fun w=>(kernel candidate p w,prg w)) := by
  induction ids generalizing xs with
  | nil=>exact (serialization_nil_iff _).mp hs
  | cons w rest ih=>
    obtain ⟨ps,tail,hp,ht,eq⟩:=(serialization_cons_iff _ _ _).mp hs
    have hp' : ps.Perm [prg w]:=hp
    have same:=List.perm_singleton.mp hp'
    rw [same,ih _ ht] at eq
    exact eq

private theorem schedule_run (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (p : Parameters) (positive : 0 < p.width) (candidate : Bool)
    (ids : List Schedule.Program) (s : State Ext) :
    runSchedule (ids.map (invocation (model r plans) candidate p)) s =
      Grid.execute (model r plans) (ops r plans) p ids s := by
  induction ids generalizing s with
  | nil=>rfl
  | cons w rest ih=>
    simp only [List.map_cons, runSchedule, Invocation.run, invocation_initial,Grid.execute]
    change (exec (model r plans) (kernel candidate p w) (Grid.atProgram s w)).bind _=
      (exec (old r plans) (_per_block_int8_repairedKernel (Grid.parameters p w)) (Grid.atProgram s w)).bind _
    have h : 0 < (Grid.parameters p w).width:=positive
    have oldRun:=Revision002.source_run (model r plans) (ops r plans) (Grid.parameters p w) h (Grid.atProgram s w)
    change exec (old r plans) (_per_block_int8_repairedKernel (Grid.parameters p w)) (Grid.atProgram s w) = _ at oldRun
    rw [oldRun]
    cases candidate
    · change (exec (model r plans) (_per_block_int8_repairedKernel (Grid.parameters p w)) (Grid.atProgram s w)).bind _=_
      rw [original_run r plans ok _ h]
      exact ih _
    · change (exec (model r plans) (_per_block_int8_repaired_candidateKernel (Grid.parameters p w)) (Grid.atProgram s w)).bind _=_
      rw [candidate_run r plans ok _ h]
      exact ih _

private theorem inv_safe (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (p : Parameters) (positive : 0 < p.width) (candidate : Bool)
    (vals : (IO.FP.io p).Inputs) (bounds : RegionName→Nat) (hb : (IO.FP.io p).InBounds bounds vals)
    (w : Schedule.Program) (hw : w.index < QuantizationIO.count p) (s : State Ext) :
    (invocation (model r plans) candidate p w).Safe bounds s := by
  have input : ∀ i,Model.active (Grid.parameters p w) (Grid.atProgram s w) i →
      Model.offset (Grid.parameters p w) (Grid.atProgram s w) i < bounds xRegion := by
    intro i hi
    exact hb.2.1 (0:Fin 1) (⟨w.index,hw⟩,i.1,PUnit.unit) hi
  have output : ∀ i,Model.active (Grid.parameters p w) (Grid.atProgram s w) i →
      Model.offset (Grid.parameters p w) (Grid.atProgram s w) i < bounds outRegion := by
    intro i hi
    exact hb.2.2.1 (0:Fin 2) (⟨w.index,hw⟩,i.1,PUnit.unit) hi
  have scale : Model.group (Grid.parameters p w) (Grid.atProgram s w) < bounds scaleRegion :=
    hb.2.2.1 (1:Fin 2) (⟨w.index,hw⟩,PUnit.unit) trivial
  unfold Invocation.Safe
  rw [invocation_initial]
  cases candidate
  · exact source_safe r plans ok (Grid.parameters p w) positive (Grid.atProgram s w) bounds input output scale
  · exact candidate_safe r plans ok (Grid.parameters p w) positive (Grid.atProgram s w) bounds input output scale

private theorem schedule_safe (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (p : Parameters) (positive : 0 < p.width) (candidate : Bool)
    (vals : (IO.FP.io p).Inputs) (bounds : RegionName→Nat) (hb : (IO.FP.io p).InBounds bounds vals)
    (ids : List Schedule.Program) (hs : ∀ w∈ids,w.index < QuantizationIO.count p) (s : State Ext) :
    ScheduleSafe bounds (ids.map (invocation (model r plans) candidate p)) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons w rest ih=>exact ⟨inv_safe r plans ok p positive candidate vals bounds hb w (hs w (by simp)) s,
      fun t _=>ih (fun j hj=>hs j (List.mem_cons_of_mem _ hj)) t⟩

theorem complete (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_equivalent R (p:=original p) (q:=candidate p) rfl
  intro r ok plans vals adm std bounds inb s cells xs hx ys hy
  let ids:=Schedule.programs 0 (QuantizationIO.count p)
  have hx' : Serialization (ids.map fun w=>⟨kernel Bool.false p w,[prg w]⟩) xs:=hx
  have hy' : Serialization (ids.map fun w=>⟨kernel Bool.true p w,[prg w]⟩) ys:=hy
  have sx:=serial_chunks p Bool.false ids xs hx'
  have sy:=serial_chunks p Bool.true ids ys hy'
  have al : runs xs r plans=ids.map (invocation (model r plans) Bool.false p) := by
    rw [runs_eq_runsOn,sx];simp [runsOn,List.map_map,Function.comp_def,invocation]
  have br : runs ys r plans=ids.map (invocation (model r plans) Bool.true p) := by
    rw [runs_eq_runsOn,sy];simp [runsOn,List.map_map,Function.comp_def,invocation]
  rw [al,br]
  have mem (w : Schedule.Program) (hw : w∈ids) : w.index < QuantizationIO.count p := by
    simpa using (Schedule.program_bounds 0 (QuantizationIO.count p) w hw).2.2
  obtain ⟨final,ran,_,_,frame⟩:=RawKernel.complete (model r plans) (ops r plans) p adm.1 adm.2 s
  have rr : Grid.execute (model r plans) (ops r plans) p ids s=some final:=ran
  have hf : (IO.FP.io p).Frame vals s final:=QuantizationIO.frame (model r plans) (ops r plans) p vals s final frame
  exact ⟨schedule_safe r plans ok p adm.1 Bool.false vals bounds inb ids mem s,
    schedule_safe r plans ok p adm.1 Bool.true vals bounds inb ids mem s,
    final,final,(schedule_run r plans ok p adm.1 Bool.false ids s).trans rr,
    (schedule_run r plans ok p adm.1 Bool.true ids s).trans rr,
    fun _ _ _=>rfl,hf,hf⟩
#axiomsClean complete
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
