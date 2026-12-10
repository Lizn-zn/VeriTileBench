import bench.tritonbench_g.attention_fwd_triton3.Proofs.RoundedConnection
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton3
open Host
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 30000

def prg (c : Call) (i : GridIndex c.grid) : LaunchProgram :=
  { clearRegisters := Bool.true, pids := i.toPids, numPids := some c.grid.toNumPids }

theorem original_schedule (r : Rounding) (plans : Plans) (c : Call) (ids : List (GridIndex c.grid))
    (s : State Ext) :
    runSchedule (ids.map (fun i=>(prg c i).on (Kernels.source (ScaleBinding.template c)) (model r plans))) s =
      Reference.Composition.schedule (actualOps r plans).algebra
        (Reference.launched (ScaleBinding.template c)) c.grid ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons i ids ih =>
    change (exec (model r plans) (Kernels.source (ScaleBinding.template c))
        (Reference.Composition.prepare c.grid i s)).bind _ =
      (exec (old r plans) (Kernels.source (ScaleBinding.template c))
        (Reference.Composition.prepare c.grid i s)).bind _
    rw [original_run]
    cases h : exec (old r plans) (Kernels.source (ScaleBinding.template c))
        (Reference.Composition.prepare c.grid i s)
    · rfl
    · exact ih _

theorem candidate_schedule (r : Rounding) (plans : Plans) (c : Call) (ids : List (GridIndex c.grid))
    (s : State Ext) :
    runSchedule (ids.map (fun i=>(prg c i).on (Kernels.keyMaskCSE (ScaleBinding.template c)) (model r plans))) s =
      Reference.Composition.schedule (actualOps r plans).algebra
        (KeyMaskCSE.launched (ScaleBinding.template c)) c.grid ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons i ids ih =>
    change (exec (model r plans) (Kernels.keyMaskCSE (ScaleBinding.template c))
        (Reference.Composition.prepare c.grid i s)).bind _ =
      (exec (old r plans) (Kernels.keyMaskCSE (ScaleBinding.template c))
        (Reference.Composition.prepare c.grid i s)).bind _
    rw [candidate_run]
    cases h : exec (old r plans) (Kernels.keyMaskCSE (ScaleBinding.template c))
        (Reference.Composition.prepare c.grid i s)
    · rfl
    · exact ih _

/-- The old recurrence compares arbitrary identical job orders for the actual
rounded backend. This does not supply independence between different orders. -/
theorem same_order (r : Rounding) (plans : Plans) (c : Call) (positive : 0<c.BN)
    (ids : List (GridIndex c.grid)) (s : State Ext) :
    ∃ a b,
    runSchedule (ids.map (fun i=>(prg c i).on (Kernels.source (ScaleBinding.template c)) (model r plans))) s=some a ∧
    runSchedule (ids.map (fun i=>(prg c i).on (Kernels.keyMaskCSE (ScaleBinding.template c)) (model r plans))) s=some b ∧
    a.mem=b.mem := by
  obtain ⟨a,ar,am⟩ := Reference.complete_schedule (ScaleBinding.template c) (actualOps r plans) positive ids s
  obtain ⟨b,br,bm⟩ := KeyMaskCSE.complete_schedule (ScaleBinding.template c) (actualOps r plans) positive ids s
  exact ⟨a,b,(original_schedule r plans c ids s).trans ar,
    (candidate_schedule r plans c ids s).trans br,am.trans bm.symm⟩

theorem no_strong_refutation (c : Call) : ¬ ((original c).pair (candidate c)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨ps,perm,eq⟩ := (serialization_launch
    (launch (Kernels.source (ScaleBinding.template c)) c) xs).mp hxs
  change ps.Perm ((Reference.Composition.allPrograms c.grid).map (prg c)) at perm
  have h : (fun x y=>x.Perm (List.map (prg c) y)) ps (Reference.Composition.allPrograms c.grid) := perm
  rw [←List.eq_map_comp_perm] at h
  obtain ⟨ids,hps,hids⟩ := h
  let ys := ps.map fun p=>(Kernels.keyMaskCSE (ScaleBinding.template c),p)
  have hy : Serialization ((candidate c).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩ := rest ys hy
  obtain ⟨a',b',ar',br',same⟩ := same_order r plans c adm ids s
  rw [runs_eq_runsOn,eq,hps] at ar
  rw [runs_eq_runsOn] at br
  simp only [ys,hps,runsOn,List.map_map,Function.comp_def] at ar br
  change runSchedule (ids.map (fun i=>(prg c i).on (Kernels.source (ScaleBinding.template c)) (model r plans))) s=some a at ar
  change runSchedule (ids.map (fun i=>(prg c i).on (Kernels.keyMaskCSE (ScaleBinding.template c)) (model r plans))) s=some b at br
  have ea : a=a' := Option.some.inj (ar.symm.trans ar')
  have eb : b=b' := Option.some.inj (br.symm.trans br')
  subst a
  subst b
  apply ne
  unfold outputCell
  rw [same]
#axiomsClean same_order
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
