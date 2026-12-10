import bench.tritonbench_g.quantize_kv_transform.Proofs.RoundedConnection
import bench.tritonbench_g.quantize_kv_transform.Proofs.RoundedConversionFailure
import bench.support.FP.Rounded.LaunchPermutation

namespace VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelGrid KernelGridResult
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def ports (r : Rounding) (plans : Plans) : Ports where
  model := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
  equal := Ext.eq
  cv := fun a => match a with
    | .fin x =>
      let z : ℤ := if 0≤x then ⌊x⌋ else ⌈x⌉
      if -(2:ℤ)^7≤z ∧ z<(2:ℤ)^7 then some z else none
    | _=>none
  eq_support := rfl
  cv_support := rfl

theorem defined_preserved (x : Ports) (p : Parameters) (initial s : State Ext)
    (hs : SameInputs initial s) (pid : Nat) :
    Defined x p (atProgram s pid) ↔ Defined x p (atProgram initial pid) := by
  have hl : KernelResult.loaded x.model p (atProgram s pid) =
      KernelResult.loaded x.model p (atProgram initial pid) := by
    funext i
    simp [KernelResult.loaded, atProgram, hs.1]
  simp only [Defined,quotient,KernelResult.denominator,KernelResult.scale,KernelResult.maximum,hl]

private def program (p : Parameters) (pid : Nat) : LaunchProgram :=
  programOf (IO.launch Exact.back p pid)

private theorem serial (p : Parameters) (count : Nat) (k : ComputeKernel)
    (xs : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (IO.schedule Exact.back p (List.range count))] xs) :
    ∃ ls : List Nat, ls.Perm (List.range count) ∧ xs=ls.map (fun pid=>(k,program p pid)) := by
  exact serialization_mapped k (List.range count) (program p)
    (fun g=>g.pids 0) (fun i=>rfl) xs
    (by simpa [KernelLaunch.ofInvocations,IO.schedule,program,List.map_map] using h)

private def inv (M : Algebra Ext) (p : Parameters) (pid : Nat) : Invocation Ext :=
  (program p pid).on (_fwd_kernel_destindex_copy_quantize_kvKernel p) M
private def cand (M : Algebra Ext) (p : Parameters) (pid : Nat) : Invocation Ext :=
  (program p pid).on (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) M

private theorem inv_initial (M : Algebra Ext) (p : Parameters) (pid : Nat) (s : State Ext) :
    (inv M p pid).initial s = atProgram s pid :=
  PublicIO.launch_initial M p pid s

private theorem cand_initial (M : Algebra Ext) (p : Parameters) (pid : Nat) (s : State Ext) :
    (cand M p pid).initial s = atProgram s pid :=
  inv_initial M p pid s

theorem actual_schedule (x : Ports) (p : Parameters) (hw : 0<p.width)
    (initial s : State Ext) (hs : SameInputs initial s)
    (count : Nat) (dest : Nat→Nat)
    (metadata0 : ∀ pid, pid<count → (initial.mem "destination" pid).read .int=(dest pid:Int))
    (order : List Nat) (valid : ∀ pid∈order,pid<count)
    (defined : ∀ pid, pid<count → Defined x p (atProgram initial pid))
    (bounds : RegionName→Nat) :
    runSchedule (order.map (inv x.model p)) s =
      some (finalState x.model x.convert x.equal p hw order s) ∧
    runSchedule (order.map (cand x.model p)) s =
      some (finalState x.model x.convert x.equal p hw order s) ∧
    (ScheduleSafe bounds (order.map (inv x.model p)) s ↔
      ScheduleSafe bounds (order.map (inv x.adapted p)) s) ∧
    (ScheduleSafe bounds (order.map (cand x.model p)) s ↔
      ScheduleSafe bounds (order.map (inv x.adapted p)) s) := by
  induction order generalizing s with
  | nil => simp [runSchedule,finalState,ScheduleSafe]
  | cons pid tail ih =>
    have hp := valid pid (by simp)
    have hd := (defined_preserved x p initial s hs pid).mpr (defined pid hp)
    let next := advance x.model x.convert x.equal p hw s pid
    have hn := advance_inputs x.model x.convert x.equal p hw initial s hs pid (dest pid) (metadata0 pid hp)
    have he : (inv x.adapted p pid).run s = some next := by
      rw [Invocation.run,inv_initial]
      exact (KernelExecution.execution x.model x.convert x.equal p (atProgram s pid) hw).property
    have ho : (inv x.model p pid).run s = some next := by
      rw [Invocation.run,inv_initial]
      change exec x.model (_fwd_kernel_destindex_copy_quantize_kvKernel p) (atProgram s pid) = some next
      rw [source_run x p _ hw hd]
      exact (KernelExecution.execution x.model x.convert x.equal p (atProgram s pid) hw).property
    have hc : (cand x.model p pid).run s = some next := by
      rw [Invocation.run,cand_initial]
      change exec x.model (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) (atProgram s pid) = some next
      rw [candidate_run x p _ hw hd, Ports.adapted, Pair.kernel_run x.model x.convert x.equal p _ hw]
      exact (KernelExecution.execution x.model x.convert x.equal p (atProgram s pid) hw).property
    have hso : (inv x.model p pid).Safe bounds s ↔ (inv x.adapted p pid).Safe bounds s := by
      simpa only [Invocation.Safe,inv_initial] using source_safe x p (atProgram s pid) hw hd bounds
    have hsc : (cand x.model p pid).Safe bounds s ↔ (inv x.adapted p pid).Safe bounds s := by
      simpa only [Invocation.Safe,cand_initial,inv_initial] using
        (candidate_safe x p (atProgram s pid) hw hd bounds).trans
          (Pair.kernel_safe x.model x.convert x.equal p _ hw bounds)
    have rest := ih next hn (fun q hq=>valid q (by simp [hq]))
    simp only [List.map_cons,runSchedule,finalState,ho,hc,Option.bind_some,ScheduleSafe,
      he,hso,hsc,Option.some.injEq,forall_eq,forall_eq',rest.1,rest.2.1,rest.2.2.1,rest.2.2.2]
    try simp only [next, and_self, iff_self]

#axiomsClean actual_schedule

/-- Extra numeric obligation, not assumed by the public problem. Every
actual tile quotient, including masked-store lanes, must convert to signed8. -/
def ConversionDomain (p : Parameters) (count : Nat) : Prop :=
  ∀ r, AdmitsTable r → ∀ plans vals, IO.FP.admissible p count vals →
    StandardInputs (IO.FP.io p count) vals →
    ∀ s, (IO.FP.io p count).InputCells vals s →
    ∀ pid, pid<count → Defined (ports r plans) p (atProgram s pid)

theorem equivalence_of_defined (p : Parameters) (count : Nat) (R : Rules)
    (domain : ConversionDomain p count) : original p count ≡[R] candidate p count := by
  apply RoundedKernelPair.of_equivalent R (p := original p count) (q := candidate p count) rfl
  intro r ok plans vals adm std bounds inside initial cells xs hxs ys hys
  let x := ports r plans
  have hw := adm.1
  have heads := adm.2.1
  have cols := adm.2.2.1
  have destDomain := adm.2.2.2
  have binding : (IO.quantizeIO x.adapted p count []).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have metadata := PublicIO.destination_binding x.adapted p count [] vals destDomain initial binding
  have defined := domain r ok plans vals adm std initial cells
  obtain ⟨l,lp,le⟩ := serial p count (_fwd_kernel_destindex_copy_quantize_kvKernel p) xs hxs
  obtain ⟨rr,rp,re⟩ := serial p count (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) ys hys
  have ls : runs xs r plans=l.map (inv x.model p) := by
    rw [runs_eq_runsOn,le]
    simp [runsOn,List.map_map,Function.comp_def,inv,x,ports]
  have rs : runs ys r plans=rr.map (cand x.model p) := by
    rw [runs_eq_runsOn,re]
    simp [runsOn,List.map_map,Function.comp_def,cand,x,ports]
  have valid (order : List Nat) (perm : order.Perm (List.range count)) :
      ∀ pid∈order,pid<count := fun pid hp=>List.mem_range.mp (perm.mem_iff.mp hp)
  have hactual (order : List Nat) (perm : order.Perm (List.range count)) :=
    actual_schedule x p hw initial initial ⟨fun _=>rfl,fun _=>rfl⟩ count (IO.destination vals)
      metadata order (valid order perm) defined bounds
  have adaptedSafe (order : List Nat) (perm : order.Perm (List.range count)) :
      ScheduleSafe bounds (order.map (inv x.adapted p)) initial := by
    exact PublicIO.safe x.model x.convert x.equal p hw count order perm vals destDomain
      bounds inside initial binding
  let final (order : List Nat) := finalState x.model x.convert x.equal p hw order initial
  have frame (order : List Nat) (perm : order.Perm (List.range count)) :
      (IO.FP.io p count).Frame vals initial (final order) := by
    intro r o outside
    apply final_frame x.model x.convert x.equal p hw initial count (IO.destination vals)
      metadata order (valid order perm) r o _ _ initial ⟨fun _=>rfl,fun _=>rfl⟩
    · by_cases same : r="output"
      · right
        intro t h c ht hh hc
        exact (outside.1 (0 : Fin 2) (⟨t, ht⟩, ⟨h, hh⟩, ⟨c, hc⟩, ()) trivial).resolve_left
          (not_not.mpr same)
      · exact Or.inl same
    · by_cases same : r="scale"
      · right
        intro t h ht hh
        exact (outside.1 (1 : Fin 2) (⟨t, ht⟩, ⟨h, hh⟩, ()) trivial).resolve_left
          (not_not.mpr same)
      · exact Or.inl same
  refine ⟨?_,?_,final l,final rr,?_,?_,?_,frame l lp,frame rr rp⟩
  · rw [ls]
    exact (hactual l lp).2.2.1.mpr (adaptedSafe l lp)
  · rw [rs]
    exact (hactual rr rp).2.2.2.mpr (adaptedSafe rr rp)
  · rw [ls]
    exact (hactual l lp).1
  · rw [rs]
    exact (hactual rr rp).2.1
  · intro o
    refine Fin.cases ?_ (Fin.cases ?_ (fun i=>i.elim0)) o
    · intro j active
      let i : TileIndex [p.height,p.width] :=
        (⟨j.2.1.val,lt_of_lt_of_le j.2.1.isLt heads⟩,⟨j.2.2.1.val,lt_of_lt_of_le j.2.2.1.isLt cols⟩,())
      have hi : KernelResult.active p i := ⟨j.2.1.isLt,j.2.2.1.isLt⟩
      have hlo := final_code x.model x.convert x.equal p hw initial count (IO.destination vals) metadata destDomain.2
        l (valid l lp) (lp.nodup_iff.mpr List.nodup_range) j.1.val (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) i hi
      have hro := final_code x.model x.convert x.equal p hw initial count (IO.destination vals) metadata destDomain.2
        rr (valid rr rp) (rp.nodup_iff.mpr List.nodup_range) j.1.val (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) i hi
      change mapCell id ((final l).mem "output" (KernelResult.codeOffset p (IO.destination vals j.1.val) i.1.val i.2.1.val)) =
        mapCell id ((final rr).mem "output" (KernelResult.codeOffset p (IO.destination vals j.1.val) i.1.val i.2.1.val))
      rw [hlo,hro]
    · intro j active
      let i : TileIndex [p.height,1] := (⟨j.2.1.val,lt_of_lt_of_le j.2.1.isLt heads⟩,0,())
      have hi : i.1.val<p.heads := j.2.1.isLt
      have hlo := final_scale x.model x.convert x.equal p hw initial count (IO.destination vals) metadata destDomain.2
        l (valid l lp) (lp.nodup_iff.mpr List.nodup_range) j.1.val (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) i hi
      have hro := final_scale x.model x.convert x.equal p hw initial count (IO.destination vals) metadata destDomain.2
        rr (valid rr rp) (rp.nodup_iff.mpr List.nodup_range) j.1.val (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) i hi
      change mapCell id ((final l).mem "scale" (KernelResult.scaleOffset p (IO.destination vals j.1.val) i.1.val)) =
        mapCell id ((final rr).mem "scale" (KernelResult.scaleOffset p (IO.destination vals j.1.val) i.1.val))
      rw [hlo,hro]


theorem same_execution (x : Ports) (p : Parameters) (hw : 0<p.width) (s : State Ext) :
    exec x.model (_fwd_kernel_destindex_copy_quantize_kvKernel p) s =
      exec x.model (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) s := by
  by_cases hd : Defined x p s
  · rw [source_run x p s hw hd, candidate_run x p s hw hd]
    exact (Pair.kernel_run x.model x.convert x.equal p s hw).symm
  · rw [source_none x p s hw hd, candidate_none x p s hw hd]

theorem same_schedule (x : Ports) (p : Parameters) (hw : 0<p.width) (ids : List Nat)
    (s : State Ext) :
    runSchedule (ids.map (inv x.model p)) s=runSchedule (ids.map (cand x.model p)) s := by
  induction ids generalizing s with
  | nil=>rfl
  | cons pid ids ih =>
    have eq : (inv x.model p pid).run s=(cand x.model p pid).run s := by
      rw [Invocation.run,Invocation.run,inv_initial,cand_initial]
      exact same_execution x p hw (atProgram s pid)
    simp only [List.map_cons,runSchedule,eq]
    cases h:(cand x.model p pid).run s with
    | none=>rfl
    | some t=>exact ih t

/-- A successful original serialization can be reproduced by the candidate.
Undefined conversion does not supply a strong refutation. -/
theorem no_strong_refutation (p : Parameters) (count : Nat) :
    ¬ ((original p count).pair (candidate p count)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=h
  obtain ⟨ids,perm,le⟩:=serial p count (_fwd_kernel_destindex_copy_quantize_kvKernel p) xs hxs
  let ys := ids.map (fun pid=>(_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p,program p pid))
  have hy : Serialization ((candidate p count).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ids.map (program p),?_,?_⟩
    · simpa [candidate,KernelLaunch.ofInvocations,IO.schedule,List.map_map,Function.comp_def,program] using perm.map (program p)
    · simp [ys,List.map_map,Function.comp_def,KernelLaunch.ofInvocations]
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have eq : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,le]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact same_schedule (ports r plans) p adm.1 ids s
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean same_execution
#axiomsClean same_schedule
#axiomsClean no_strong_refutation
#axiomsClean equivalence_of_defined
end
end VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
