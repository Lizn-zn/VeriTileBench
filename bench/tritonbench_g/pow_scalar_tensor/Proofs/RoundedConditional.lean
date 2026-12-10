import bench.tritonbench_g.pow_scalar_tensor.FPEquiv
import bench.tritonbench_g.pow_scalar_tensor.Proofs.LegacyFPEquiv
import bench.tritonbench_g.pow_scalar_tensor.Proofs.IOInterface
import bench.support.FP.Rounded.LaunchPermutation

namespace VeriTile.Bench.Repairs.PowScalarTensor.Checked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ReluStridedBuffer
open VeriTile.Bench.TritonBenchG.PowScalarTensor WholeTile
open StructuralGrid StructuralControl SignedView SignedGrid
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem ordered_tiles (x y : SignedView.View) (n : Nat) (ids : List Nat)
    (perm : ids.Perm (List.range (KernelInterface.arguments x y n).C)) :
    (ids.flatMap (WholeSource.idsPerProgram (KernelInterface.arguments x y n))).Perm (cappedTileIds n (HostPlan.block n)) := by
  have h := perm.flatMap (fun pid _ => List.Perm.refl (WholeSource.idsPerProgram (KernelInterface.arguments x y n) pid))
  change List.Perm _ (WholeSource.sourceTileIds (KernelInterface.arguments x y n)) at h
  rw [show WholeSource.sourceTileIds (KernelInterface.arguments x y n)=cappedTileIds n (HostPlan.block n) from WholeHost.prepared_ids _ _ _ _ _] at h
  exact h

private theorem ordered_execution_flat (M : Algebra Ext) (base : ℝ) (candidate : Bool)
    (x y : SignedView.View) (n : Nat) (ids : List Nat) (s : State Ext) :
    ∃ actual flat, runSchedule (ids.map (Interface.invocation M base candidate x y n)) s=some actual ∧
      runTiles (flatTile (tileOutput M (Checked.config (parameters base (KernelInterface.arguments x y n)) candidate)))
        (ids.flatMap (WholeSource.idsPerProgram (KernelInterface.arguments x y n))) s=some flat ∧ ObsEq actual flat := by
  let a := KernelInterface.arguments x y n
  let c := parameters base a
  let transform := tileOutput M (Checked.config c candidate)
  have body (pid : Nat) (state : State Ext) : ∃ actual flat,
      run M (sourceKernel c candidate).surfaceBody (atProgram a.C pid state)=some actual ∧
      runTiles (flatTile transform) (WholeSource.idsPerProgram a pid) (atProgram a.C pid state)=some flat ∧
      ObsEq actual flat := by
    simpa only [FP.Structural.exec,kernelIds,parameters,atProgram,if_true,WholeSource.idsPerProgram] using
      kernel_execution M c candidate (atProgram a.C pid state)
  obtain ⟨actual,flat,ran,fr,obs⟩:=programs_execution M transform a.C
    (sourceKernel c candidate).surfaceBody (WholeSource.idsPerProgram a) body ids s s (ObsEq.refl s)
  exact ⟨actual,flat,(Interface.schedule_run M base candidate x y n ids s).trans ran,fr,obs⟩

private theorem ordered_result (M : Algebra Ext) (base : ℝ) (candidate : Bool)
    (x y : SignedView.View) (n cap : Nat) (positive : 0<n)
    (valid : y.Valid n cap) (stride : y.stride≠0) (separate : SignedGrid.FootprintsDisjoint x y n)
    (ids : List Nat) (perm : ids.Perm (List.range (KernelInterface.arguments x y n).C)) (s : State Ext) :
    ∃ t,runSchedule (ids.map (Interface.invocation M base candidate x y n)) s=some t ∧
      (∀ i,i<n→t.mem y.region (y.address i)=Cell.mk .fp32 (scalarResult M base ((s.mem x.region (x.address i)).read .fp32))) ∧
      (∀ r a,(r≠y.region ∨ ∀ i,i<n→a≠y.address i)→t.mem r a=s.mem r a) := by
  let a := KernelInterface.arguments x y n
  let c := Checked.config (parameters base a) candidate
  obtain ⟨actual,flat,ran,fr,obs⟩:=ordered_execution_flat M base candidate x y n ids s
  obtain ⟨out,ro,values,_,frame⟩:=tiles_success (output:=y) (input:=x)
    valid stride separate (fun z=>Cell.mk .fp32 (scalarResult M base z)) (flatTile (tileOutput M c))
    (WholeHost.tile_contract M c valid stride)
    (ids.flatMap (WholeSource.idsPerProgram a)) s
  have equal : out=flat:=Option.some.inj (ro.symm.trans fr)
  subst out
  refine ⟨actual,ran,?_,?_⟩
  · intro i hi
    rw [obs.1]
    apply values i hi
    obtain ⟨t,mem,lane,eq⟩:=StructuralGrid.capped_covers (HostPlan.block_pos positive) hi
    exact ⟨t,(ordered_tiles x y n ids perm).mem_iff.mpr mem,lane,eq⟩
  · intro r off outside
    rw [obs.1]
    apply frame
    intro t hm
    rcases outside with miss|miss
    · exact .inl miss
    · exact .inr fun lane active=>miss _ active

private theorem serial (candidate : Bool) (base : ℝ) (x y : SignedView.View) (n : Nat)
    (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [.ofInvocations (sourceOf candidate base x y n) (jobs candidate base x y n)] xs) :
    ∃ ids : List Nat,ids.Perm (List.range (KernelInterface.arguments x y n).C) ∧
      ∀ M,runsOn xs M=ids.map (Interface.invocation M base candidate x y n) := by
  let pro := fun pid=>programOf (Interface.invocation Exact.back base candidate x y n pid)
  obtain ⟨ids,perm,eq⟩:=serialization_mapped (sourceOf candidate base x y n)
    (List.range (KernelInterface.arguments x y n).C) pro (fun p=>p.pids 0) (fun _=>rfl) xs
    (by simpa [KernelLaunch.ofInvocations,jobs,List.map_map,Function.comp_def,pro] using h)
  refine ⟨ids,perm,fun M=>?_⟩
  rw [eq]
  simp only [runsOn,List.map_map]
  apply List.map_congr_left
  intro pid hm
  rfl

/-- Conditional equivalence of the entire public grid. Unlike the old
listed-order proof, both sides may independently permute all CTAs. -/
theorem equivalence_of_separate (base : ℝ) (x y : SignedView.View) (n cap : Nat) (positive : 0<n)
    (valid : y.Valid n cap) (stride : y.stride≠0) (separate : SignedGrid.FootprintsDisjoint x y n)
    (R : Rules) : original base x y n ≡[R] candidate base x y n := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original base x y n) (candidate base x y n) rfl
  intro M allowed xs ys hxs hys vals admissible bounds bounded initial cells
  obtain ⟨l,lp,le⟩:=serial Bool.false base x y n (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩:=serial Bool.true base x y n (ys vals) (hys vals)
  obtain ⟨a,ar,av,af⟩:=ordered_result M base Bool.false x y n cap positive valid stride separate l lp initial
  obtain ⟨b,br,bv,bf⟩:=ordered_result M base Bool.true x y n cap positive valid stride separate r rp initial
  have frame (s : State Ext) (f : ∀ reg off,(reg≠y.region ∨ ∀ i, i < n → off ≠ y.address i)→s.mem reg off=initial.mem reg off) :
      (IO.FP.io base x y n).Frame vals initial s := by
    intro reg off outside
    apply f
    by_cases eq : reg=y.region
    · right
      intro j hj
      exact (outside.1 (0:Fin 1) (⟨j,hj⟩,()) trivial).resolve_left (fun h=>h eq)
    · exact .inl eq
  have hi (i : Nat) (h : i<n) : x.address i < bounds x.region :=
    bounded.2.1 (0:Fin 1) (⟨i,h⟩,()) trivial
  have ho (i : Nat) (h : i<n) : y.address i < bounds y.region :=
    bounded.2.2.1 (0:Fin 1) (⟨i,h⟩,()) trivial
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a af,frame b bf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [le M]
    exact Interface.schedule_safe M base Bool.false x y n l bounds hi ho initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [re M]
    exact Interface.schedule_safe M base Bool.true x y n r bounds hi ho initial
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

/-- Same serialization always has the same complete memory, independent of
aliasing; the established opposite-order gap is therefore not a strong
registered refutation. -/
theorem no_strong_refutation (base : ℝ) (x y : SignedView.View) (n : Nat) :
    ¬ ((original base x y n).pair (candidate base x y n)).Inequivalent := by
  intro h
  obtain ⟨rd,admits,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=h
  obtain ⟨ids,perm,le⟩:=serial Bool.false base x y n xs hxs
  let pro := fun pid=>programOf (Interface.invocation Exact.back base Bool.true x y n pid)
  let ys := ids.map (fun pid=>(sourceOf Bool.true base x y n,pro pid))
  have hy : Serialization ((candidate base x y n).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ids.map pro,?_,?_⟩
    · simpa [candidate,KernelLaunch.ofInvocations,jobs,List.map_map,Function.comp_def,pro] using perm.map pro
    · simp [ys,List.map_map,Function.comp_def,KernelLaunch.ofInvocations]
  let M:=RoundedKernelPair.backend rd plans
  have runys : runs ys rd plans=ids.map (Interface.invocation M base Bool.true x y n) := by
    unfold ys
    simp only [runs,List.map_map]
    apply List.map_congr_left
    intro pid _
    rfl
  obtain ⟨aa,fa,runa,ra,obsa⟩:=ordered_execution_flat M base Bool.false x y n ids s
  obtain ⟨bb,fb,runb,rb,obsb⟩:=ordered_execution_flat M base Bool.true x y n ids s
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have ea : a=aa := Option.some.inj (ar.symm.trans (by rw [runs_eq_runsOn,le M]; exact runa))
  have eb : b=bb := Option.some.inj (br.symm.trans (by rw [runys]; exact runb))
  have ef : fa=fb := Option.some.inj (ra.symm.trans rb)
  subst a b fb
  apply ne
  unfold outputCell
  rw [obsa.1,obsb.1]

#axiomsClean equivalence_of_separate
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.PowScalarTensor.Checked.RoundedFP
