import bench.tritonbench_g.relu_strided_buffer.FPEquiv
import bench.tritonbench_g.relu_strided_buffer.Proofs.LegacyFPEquiv
import bench.tritonbench_g.relu_strided_buffer.Proofs.PublicIO
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.LaunchPermutation


/-! Reuse the legacy opaque-carrier execution and frame proof and extend
its listed-order grid to arbitrary independent serializations. -/
namespace VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open TritonBenchG.ReluStridedBuffer SignedView StructuralTile StructuralGrid StructuralControl StructuralHost
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 30000

private theorem ordered_tiles (x y : SignedView.View) (n : Nat) (ids : List Nat)
    (perm : ids.Perm (List.range (Raw.arguments x y n).C)) :
    (ids.flatMap (idsPerProgram (Raw.arguments x y n))).Perm (cappedTileIds n (HostPlan.block n)) := by
  have h := perm.flatMap (fun pid _ => List.Perm.refl (idsPerProgram (Raw.arguments x y n) pid))
  change List.Perm _ (sourceTileIds (Raw.arguments x y n)) at h
  have eq : sourceTileIds (Raw.arguments x y n)=cappedTileIds n (HostPlan.block n) := by
    change (List.range (CappedGrid.numCTAs n (HostPlan.block n))).flatMap
      (fun pid => idsPerProgram (Raw.arguments x y n) pid) = _
    by_cases hone : CappedGrid.tilesPerCTA n (HostPlan.block n)=1
    · simp [idsPerProgram,Raw.arguments,hone,cappedTileIds]
    · simp [idsPerProgram,Raw.arguments,hone,cappedTileIds]
  rw [eq] at h
  exact h

private theorem ordered_execution (M : Algebra Ext) (cmp : Ext→Ext→Bool)
    (hc : M.compareLt none .fp32=some cmp) (folded : Bool)
    (x y : SignedView.View) (n cap : Nat) (positive : 0<n)
    (valid : y.Valid n cap) (stride : y.stride≠0) (separate : SignedGrid.FootprintsDisjoint x y n)
    (ids : List Nat) (perm : ids.Perm (List.range (Raw.arguments x y n).C)) (s : State Ext) :
    ∃ t,runSchedule (ids.map (ReluIO.invocation M folded x y n)) s=some t ∧
      (∀ i,i<n→t.mem y.region (y.address i)=Cell.mk .fp32 (scalarResult M cmp ((s.mem x.region (x.address i)).read .fp32))) ∧
      (∀ r a,(r≠y.region ∨ ∀ i,i<n→a≠y.address i)→t.mem r a=s.mem r a) := by
  let a:=Raw.arguments x y n
  let c:=parameters a
  let transform:=tileOutput M cmp (views c)
  have body (pid : Nat) (s : State Ext) : ∃ actual flat,
      run M (Access.selected folded c).surfaceBody (atProgram a.C pid s)=some actual ∧
      runTiles (flatTile transform) (idsPerProgram a pid) (atProgram a.C pid s)=some flat ∧
      ObsEq actual flat := by
    obtain ⟨actual,flat,ran,fr,obs⟩:=kernel_execution M cmp hc c (atProgram a.C pid s)
    refine ⟨actual,flat,?_,?_,obs⟩
    · cases folded
      · exact ran
      · change exec M (foldedKernel c) (atProgram a.C pid s)=_
        rw [←folded_execution]
        exact ran
    · simpa only [ReluStridedBuffer.kernelIds,idsPerProgram,c,parameters,atProgram,if_true] using fr
  obtain ⟨actual,flat,ran,fr,obs⟩:=programs_execution M transform a.C
    (Access.selected folded c).surfaceBody (idsPerProgram a) body ids s s (ObsEq.refl s)
  obtain ⟨out,ro,values,_,frame⟩:=tiles_success (output:=y) (input:=x)
    valid stride separate (fun z=>Cell.mk .fp32 (scalarResult M cmp z)) (flatTile transform)
    (StructuralHost.tile_contract M cmp (views c) valid stride)
    (ids.flatMap (idsPerProgram a)) s
  have same : out=flat:=Option.some.inj (ro.symm.trans fr)
  subst out
  refine ⟨actual,(ReluIO.schedule_run M folded x y n ids s).trans ran,?_,?_⟩
  · intro i hi
    rw [obs.1]
    apply values i hi
    obtain ⟨t,mem,lane,eq⟩:=capped_covers (HostPlan.block_pos positive) hi
    exact ⟨t,(ordered_tiles x y n ids perm).mem_iff.mpr mem,lane,eq⟩
  · intro r off outside
    rw [obs.1]
    apply frame
    intro t hm
    rcases outside with miss|miss
    · exact .inl miss
    · exact .inr fun lane active=>miss _ active

private theorem serial (folded : Bool) (x y : SignedView.View) (n : Nat)
    (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [.ofInvocations (sourceOf folded x y n) (jobs folded x y n)] xs) :
    ∃ ids : List Nat,ids.Perm (List.range (Raw.arguments x y n).C) ∧
      ∀ M,runsOn xs M=ids.map (ReluIO.invocation M folded x y n) := by
  let pro := fun pid=>programOf (ReluIO.invocation Exact.back folded x y n pid)
  obtain ⟨ids,perm,eq⟩:=serialization_mapped (sourceOf folded x y n) (List.range (Raw.arguments x y n).C)
    pro (fun p=>p.pids 0) (fun _=>rfl) xs (by simpa [KernelLaunch.ofInvocations,jobs,List.map_map,Function.comp_def,pro] using h)
  refine ⟨ids,perm,fun M=>?_⟩
  rw [eq]
  simp only [runsOn,List.map_map]
  apply List.map_congr_left
  intro pid hm
  rfl

private def Good (M : Algebra Ext) : Prop := M.compareLt none .fp32=some Ext.lt

theorem equivalence_of_separate (x y : SignedView.View) (n cap : Nat) (positive : 0<n)
    (valid : y.Valid n cap) (stride : y.stride≠0) (separate : SignedGrid.FootprintsDisjoint x y n)
    (R : Rules) : original x y n ≡[R] candidate x y n := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original x y n) (candidate x y n) rfl Good
  · intro r plans; rfl
  · intro M good allowed xs ys hxs hys vals admissible bounds bounded initial cells
    obtain ⟨l,lp,le⟩:=serial Bool.false x y n (xs vals) (hxs vals)
    obtain ⟨r,rp,re⟩:=serial Bool.true x y n (ys vals) (hys vals)
    obtain ⟨a,ar,av,af⟩:=ordered_execution M Ext.lt good Bool.false x y n cap positive valid stride separate l lp initial
    obtain ⟨b,br,bv,bf⟩:=ordered_execution M Ext.lt good Bool.true x y n cap positive valid stride separate r rp initial
    have frame (s : State Ext) (f : ∀ reg off,(reg≠y.region ∨ ∀ i, i < n → off ≠ y.address i)→s.mem reg off=initial.mem reg off) :
        (IO.FP.io x y n).Frame vals initial s := by
      intro reg off outside
      apply f
      by_cases eq : reg=y.region
      · right
        intro j hj
        exact (outside.1 (0:Fin 1) (⟨j,hj⟩,()) trivial).resolve_left (fun h=>h eq)
      · exact .inl eq
    refine ⟨?_,?_,a,b,?_,?_,?_,frame a af,frame b bf⟩
    · change ScheduleSafe bounds (runsOn (xs vals) M) initial
      rw [le M]
      exact ReluIO.schedule_safe M Ext.lt good Bool.false x y n vals bounds bounded l initial
    · change ScheduleSafe bounds (runsOn (ys vals) M) initial
      rw [re M]
      exact ReluIO.schedule_safe M Ext.lt good Bool.true x y n vals bounds bounded r initial
    · change runSchedule (runsOn (xs vals) M) initial=some a
      rw [le M]
      exact ar
    · change runSchedule (runsOn (ys vals) M) initial=some b
      rw [re M]
      exact br
    · intro o j active
      have eo : o=(0:Fin 1) := Fin.eq_zero o
      subst o
      change mapCell id (a.mem y.region (y.address j.1.val))=mapCell id (b.mem y.region (y.address j.1.val))
      rw [av _ j.1.isLt,bv _ j.1.isLt]


/-- The legacy source identity also implies that any original result can be
reproduced by the candidate in the same program order. Hence a disagreement
between opposite orders cannot constitute the library's strong refutation. -/
theorem no_strong_refutation (x y : SignedView.View) (n : Nat) :
    ¬ ((original x y n).pair (candidate x y n)).Inequivalent := by
  intro h
  obtain ⟨rd,admits,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=h
  obtain ⟨ids,perm,le⟩:=serial Bool.false x y n xs hxs
  let pro := fun pid=>programOf (ReluIO.invocation Exact.back Bool.true x y n pid)
  let ys := ids.map (fun pid=>(sourceOf Bool.true x y n,pro pid))
  have hy : Serialization ((candidate x y n).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ids.map pro,?_,?_⟩
    · simpa [candidate,KernelLaunch.ofInvocations,jobs,List.map_map,Function.comp_def,pro] using perm.map pro
    · simp [ys,List.map_map,Function.comp_def,KernelLaunch.ofInvocations]
  have runys : runs ys rd plans=ids.map (ReluIO.invocation (RoundedKernelPair.backend rd plans) Bool.true x y n) := by
    unfold ys
    simp only [runs,List.map_map]
    apply List.map_congr_left
    intro pid _
    rfl
  have same (M : Algebra Ext) (ids : List Nat) (s : State Ext) :
      runSchedule (ids.map (ReluIO.invocation M Bool.false x y n)) s=
        runSchedule (ids.map (ReluIO.invocation M Bool.true x y n)) s := by
    induction ids generalizing s with
    | nil=>rfl
    | cons pid ids ih =>
      simp only [List.map_cons,runSchedule]
      have eq : (ReluIO.invocation M Bool.false x y n pid).run s=
          (ReluIO.invocation M Bool.true x y n pid).run s :=
        folded_execution M (parameters (Raw.arguments x y n)) ((ReluIO.invocation M Bool.false x y n pid).initial s)
      rw [eq]
      cases hn:(ReluIO.invocation M Bool.true x y n pid).run s with
      | none=>rfl
      | some t=>simp only [Option.bind_some]; exact ih t
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have eq : runSchedule (runs xs rd plans) s=runSchedule (runs ys rd plans) s := by
    rw [runs_eq_runsOn,le,runys]
    exact same _ ids s
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean no_strong_refutation
#axiomsClean equivalence_of_separate
end
end VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP
