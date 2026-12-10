import bench.tritonbench_g.attention_kernel.Proofs.RoundedConnection
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source Whole Machine Whole002
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def prg (p : Parameters) (pid : Whole.Program) : LaunchProgram :=
  {clearRegisters:=Bool.true,pids:=ids pid,numPids:=some (dimensions (grid p))}
private def inv (M : Algebra Ext) (k : ComputeKernel) (p : Parameters) (pid : Whole.Program) : Invocation Ext :=
  (prg p pid).on k M

private theorem serial (p : Parameters) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (hx : Serialization [launch k p] xs) :
    ∃ work : List Whole.Program,work.Perm (programs (grid p)) ∧ xs=work.map (fun pid=>(k,prg p pid)) := by
  apply serialization_mapped k (programs (grid p)) (prg p) (fun g => (g.pids 0,g.pids 1,g.pids 2))
    (fun pid => by rcases pid with ⟨a,b,c⟩;rfl)
  exact hx

private theorem model_match (r : Rounding) (slots : CastSlots r) (plans : Plans) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv (model r plans) (Source.kernel p) p)) s =
      runSchedule (work.map (IO.job (adapted r plans) (actualDot r plans) p)) s := by
  induction work generalizing s with
  | nil=>rfl
  | cons pid tail ih=>
    change (exec (model r plans) (Source.kernel p) (start (grid p) pid s)).bind _ =
      (exec (engine (withDot (adapted r plans) (actualDot r plans))) (Source.kernel p) (start (grid p) pid s)).bind _
    rw [source_run_with_slots r slots plans p]
    cases h : exec (engine (withDot (adapted r plans) (actualDot r plans))) (Source.kernel p)
        (start (grid p) pid s) <;> simp [Option.bind,ih]

private theorem same (M : Algebra Ext) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv M (Source.kernel p) p)) s=runSchedule (work.map (inv M (Pair.kernel p) p)) s ∧
    ∀ bounds,ScheduleSafe bounds (work.map (inv M (Source.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (inv M (Pair.kernel p) p)) s :=
  schedule_congruence (inv M (Source.kernel p) p) (inv M (Pair.kernel p) p)
    (fun pid t=>(Pair.kernel_run M p (start (grid p) pid t)).symm)
    (fun pid t bounds=>(Pair.kernel_safe M p bounds (start (grid p) pid t)).symm) work s

private theorem frame (p : Parameters) (vals : (IO.FP.io p).Inputs) (s t : State Ext)
    (hf : ∀ r off,Physical.Exterior p r off → t.mem r off=s.mem r off) : (IO.FP.io p).Frame vals s t := by
  intro reg off outside
  apply hf reg off
  by_cases eq : reg=p.Out
  · right
    intro b hb h hh n hn d hd
    have miss := outside.1 (0 : Fin 1) (⟨b,hb⟩,⟨h,hh⟩,⟨n,hn⟩,⟨d,hd⟩,()) trivial
    exact miss.resolve_left (fun ne=>ne eq)
  · exact Or.inl eq

/-- Under explicit narrow-slot agreement, the actual full grid executes
successfully in both independent serializations with equal output cells and
exterior frames. This lemma deliberately does not assert the trace-safety
conjunct, which is a separate remaining migration obligation. -/
theorem conditional_outputs (p : Parameters) (r : Rounding) (slots : CastSlots r) (plans : Plans)
    (vals : (IO.FP.io p).Inputs) (adm : IO.FP.admissible p vals) (s : State Ext)
    (xs ys : List (ComputeKernel×LaunchProgram))
    (hxs : Serialization ((original p).launches vals) xs)
    (hys : Serialization ((candidate p).launches vals) ys) :
    ∃ a b,runSchedule (runs xs r plans) s=some a ∧ runSchedule (runs ys r plans) s=some b ∧
      (∀ o j,(IO.FP.io p).outputMask o vals j → outputCell (IO.FP.io p) vals o j a=outputCell (IO.FP.io p) vals o j b) ∧
      (IO.FP.io p).Frame vals s a ∧ (IO.FP.io p).Frame vals s b := by
  obtain ⟨⟨bases,dom⟩,hbm,sep⟩:=adm
  obtain ⟨left,lp,le⟩:=serial p (Source.kernel p) xs hxs
  obtain ⟨right,rp,re⟩:=serial p (Pair.kernel p) ys hys
  let A:=adapted r plans
  let D:=actualDot r plans
  have lh : runs xs r plans=left.map (inv (model r plans) (Source.kernel p) p) := by
    rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rh : runs ys r plans=right.map (inv (model r plans) (Pair.kernel p) p) := by
    rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,inv]
  rw [lh,rh]
  have lm:=model_match r slots plans p left s
  have rm:=model_match r slots plans p right s
  have peer:=same (model r plans) p right s
  obtain ⟨a,ar,aval,af⟩:=RawKernel.complete A D p hbm dom.launch sep s left lp.symm
  obtain ⟨b,br,bval,bf⟩:=RawKernel.complete A D p hbm dom.launch sep s right rp.symm
  refine ⟨a,b,
    lm.trans ((IOGridSafety.schedule A D p left s).trans ar),
    peer.1.symm.trans (rm.trans ((IOGridSafety.schedule A D p right s).trans br)),?_,frame p vals s a af,frame p vals s b bf⟩
  intro o j act
  have ho : o=(0 : Fin 1) := Fin.eq_zero o
  subst o
  change mapCell id (a.mem p.Out (logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val))=
    mapCell id (b.mem p.Out (logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val))
  rw [aval _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt,
    bval _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt]

/-- The original and the query-early source match in the same actual ordering
on every rounded backend, excluding a strong successful-output refutation
independently of the above sufficient migration condition. -/
theorem no_strong_refutation (p : Parameters) : ¬ ((original p).pair (candidate p)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨work,perm,eq⟩:=serial p (Source.kernel p) xs hxs
  let ys:=work.map fun pid=>(Pair.kernel p,prg p pid)
  have hy : Serialization ((candidate p).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨work.map (prg p),perm.map _,?_⟩
    simp only [ys,List.map_map,Function.comp_def]
    rfl
  obtain ⟨_,b,br,o,j,act,ne⟩:=rest ys hy
  have same := (same (model r plans) p work s).1
  rw [runs_eq_runsOn,eq] at ar
  rw [runs_eq_runsOn] at br
  simp only [runsOn,List.map_map,Function.comp_def,inv,ys] at ar br
  change runSchedule (work.map (inv (model r plans) (Source.kernel p) p)) s=some a at ar
  change runSchedule (work.map (inv (model r plans) (Pair.kernel p) p)) s=some b at br
  rw [ar,br] at same
  cases same
  exact ne rfl

#axiomsClean conditional_outputs
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
