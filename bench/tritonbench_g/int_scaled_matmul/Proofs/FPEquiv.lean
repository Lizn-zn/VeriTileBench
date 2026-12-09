import bench.tritonbench_g.int_scaled_matmul.Proofs.RoundedUnscaledExecution
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
import bench.tritonbench_g.int_scaled_matmul.Proofs.RoundedScaledRange
import bench.tritonbench_g.int_scaled_matmul.Proofs.RoundedScaledFailure


/-! Complete unscaled grouped grid in the original public rounded semantics. The scaled subproblem is still OPEN, as explained in OPEN.md. -/
namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001 BlockWord
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 30000

private def inv (M : Algebra Ext) (folded : Bool) (p : Parameters) (pid : Nat) : Invocation Ext where
  kernel := selectKernel folded p
  backend := M
  pids := axis0 pid

private theorem entry (M : Algebra Ext) (folded : Bool) (p : Parameters) (pid : Nat) (s : State Ext) :
    (inv M folded p pid).initial s=GridExecution.atProgram s pid := rfl

private theorem serial (folded : Bool) (p : Parameters) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [.grid (selectKernel folded p) (Geometry.count (geometry p))] xs) :
    ∃ ids : List Nat,ids.Perm (List.range (Geometry.count (geometry p))) ∧
      ∀ M,runsOn xs M=ids.map (inv M folded p) := by
  let pro := fun pid : Nat => ({pids:=axis0 pid}:LaunchProgram)
  obtain ⟨ids,perm,eq⟩:=serialization_mapped (selectKernel folded p) (List.range (Geometry.count (geometry p)))
    pro (fun q=>q.pids 0) (fun _=>rfl) xs (by simpa [KernelLaunch.grid,pro] using h)
  refine ⟨ids,perm,fun M=>?_⟩
  rw [eq]
  simp [runsOn,List.map_map,Function.comp_def,inv,pro,LaunchProgram.on]

private theorem ordered_grid (M : Algebra Ext) (good : Good M) (folded : Bool) (p : Parameters)
    (geo : Geometry.Valid (geometry p)) (positive : 0<p.blockInner)
    (ha : p.input≠p.output) (hb : p.weight≠p.output)
    (ids : List Nat) (perm : ids.Perm (List.range (Geometry.count (geometry p)))) (s : State Ext) :
    ∃ t,runSchedule (ids.map (inv M folded p)) s=some t ∧
      GridExecution.Post p.output (Geometry.address (geometry p))
        (fun x : LogicalIndex p=>Cell.mk .int (logicalDot p s x.1.val x.2.val)) (fun _=>True) s t := by
  have each (pid : Nat) (hpid : pid<Geometry.count (geometry p)) (cur : State Ext)
      (outside : GridExecution.Outside p.output s cur) :
      ∃ t,(inv M folded p pid).run cur=some t ∧
        GridExecution.Post p.output (Geometry.address (geometry p))
          (fun x : LogicalIndex p=>Cell.mk .int (logicalDot p s x.1.val x.2.val))
          (Geometry.Owns (geometry p) pid) cur t := by
    have eq := whole_run M good folded p positive (GridExecution.atProgram cur pid)
    cases folded
    · obtain ⟨t,ran,post⟩:=single_logical M p geo positive ha hb s cur outside pid
      refine ⟨t,?_,post⟩
      change exec M (selectKernel Bool.false p) (GridExecution.atProgram cur pid)=some t
      rw [←eq]; exact ran
    · obtain ⟨t,ran,post⟩:=RoundedCopyFree.single_logical M p geo positive ha hb s cur outside pid
      refine ⟨t,?_,post⟩
      change exec M (selectKernel Bool.true p) (GridExecution.atProgram cur pid)=some t
      rw [←eq]; exact ran
  obtain ⟨t,ran,read,frame⟩:=GridExecution.compose p.output (Geometry.address (geometry p)) geo.writable
    (fun x : LogicalIndex p=>Cell.mk .int (logicalDot p s x.1.val x.2.val)) (Geometry.Owns (geometry p))
    (fun pid s=>(inv M folded p pid).run s) s (Geometry.count (geometry p)) each ids
    (fun pid h=>List.mem_range.mp (perm.subset h)) s (fun _ _ _=>rfl)
  have runeq (ids : List Nat) (s : State Ext) : runSchedule (ids.map (inv M folded p)) s=
      GridExecution.sequence (fun pid s=>(inv M folded p pid).run s) ids s := by
    induction ids generalizing s with
    | nil=>rfl
    | cons pid rest ih =>
      simp only [List.map_cons,runSchedule,GridExecution.sequence]
      congr 1
      funext t
      exact ih t
  refine ⟨t,(runeq ids s).trans ran,?_,?_⟩
  · intro x _
    obtain ⟨pid,hpid,hx⟩:=Geometry.covers (geometry p) geo x
    exact read x ⟨pid,perm.mem_iff.mpr (List.mem_range.mpr hpid),hx⟩
  · intro r o h
    exact frame r o (h.imp id (fun h x _=>h x trivial))

private theorem schedule_safe (M : Algebra Ext) (good : Good M) (folded : Bool) (p : Parameters)
    (geo : Geometry.Valid (geometry p)) (positive : 0<p.blockInner)
    (vals : (IO.FP.io (.unscaled p)).Inputs) (bounds : RegionName→Nat)
    (bounded : (IO.FP.io (.unscaled p)).InBounds bounds vals)
    (ids : List Nat) (inside : ∀ pid∈ids,pid<Geometry.count (geometry p)) (s : State Ext) :
    ScheduleSafe bounds (ids.map (inv M folded p)) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons pid rest ih =>
    have live : 0<p.rows ∧ 0<p.columns := by
      by_contra no
      have h := empty_count (geometry p) geo no
      have hp := inside pid (by simp)
      rw [h] at hp
      omega
    have ha (r k : Nat) (hr : r<p.rows) (hk : k<p.inner) :
      r*p.inputRowStride+k*p.inputInnerStride<bounds p.input :=
      bounded.2.1 (0:Fin 2) (⟨r,hr⟩,⟨k,hk⟩,()) live
    have hb (k c : Nat) (hk : k<p.inner) (hc : c<p.columns) :
      k*p.weightInnerStride+c*p.weightColumnStride<bounds p.weight :=
      bounded.2.1 (1:Fin 2) (⟨k,hk⟩,⟨c,hc⟩,()) live
    have ho (r c : Nat) (hr : r<p.rows) (hc : c<p.columns) :
      r*p.outputRowStride+c*p.outputColumnStride<bounds p.output :=
      bounded.2.2.1 (0:Fin 1) (⟨r,hr⟩,⟨c,hc⟩,()) trivial
    refine ⟨?_,fun t _=>ih (fun pid hm=>inside pid (by simp [hm])) t⟩
    change TraceSafe M bounds (selectKernel folded p) (GridExecution.atProgram s pid)
    exact whole_safe M good folded p positive bounds ha hb ho _

specification equivalenceUnscaled (p : Parameters) (R : Rules) : originalUnscaled p ≡[R] candidateUnscaled p := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (originalUnscaled p) (candidateUnscaled p) rfl Good good_rounded
  intro M good allowed xs ys hxs hys vals domain bounds bounded initial cells
  obtain ⟨geo,positive,ha,hb⟩:=domain.1
  obtain ⟨l,lp,le⟩:=serial Bool.false p (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩:=serial Bool.true p (ys vals) (hys vals)
  obtain ⟨a,ar,av,af⟩:=ordered_grid M good Bool.false p geo positive ha hb l lp initial
  obtain ⟨b,br,bv,bf⟩:=ordered_grid M good Bool.true p geo positive ha hb r rp initial
  have frame (s : State Ext) (fr : ∀ reg off,(reg≠p.output ∨ ∀ x : LogicalIndex p,True → off≠Geometry.address (geometry p) x) → s.mem reg off=initial.mem reg off) :
      (IO.FP.io (.unscaled p)).Frame vals initial s := by
    intro reg off outside
    apply fr
    by_cases eq : reg=p.output
    · right; intro x _
      exact (outside.1 (0:Fin 1) (x.1,x.2,()) trivial).resolve_left (fun h=>h eq)
    · exact .inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a af,frame b bf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [le M]
    exact schedule_safe M good Bool.false p geo positive vals bounds bounded l (fun pid h=>List.mem_range.mp (lp.subset h)) initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [re M]
    exact schedule_safe M good Bool.true p geo positive vals bounds bounded r (fun pid h=>List.mem_range.mp (rp.subset h)) initial
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [le M]; exact ar
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [re M]; exact br
  · intro o j active
    have eo : o=(0:Fin 1):=Fin.eq_zero o
    subst o
    let x : LogicalIndex p := (j.1,j.2.1)
    change mapCell id (a.mem p.output (Geometry.address (geometry p) x))=
      mapCell id (b.mem p.output (Geometry.address (geometry p) x))
    rw [av x trivial,bv x trivial]


private def test : Parameters := ⟨"A","B","C",1,1,1,1,1,1,1,1,1,1,1,1,1⟩

theorem legal_unscaled_inputs : ∃ r : Rounding,AdmitsTable r ∧
    ∃ vals : (IO.FP.io (.unscaled test)).Inputs,
      IO.FP.admissible (.unscaled test) vals ∧ StandardInputs (IO.FP.io (.unscaled test)) vals ∧
        ∃ bounds s,(IO.FP.io (.unscaled test)).InBounds bounds vals ∧ (IO.FP.io (.unscaled test)).InputCells vals s := by
  let vals : (IO.FP.io (.unscaled test)).Inputs := Fin.cases (fun _=>by change Int; exact 0)
    (Fin.cases (fun _=>by change Int; exact 0) fun i=>i.elim0)
  let bounds (r : RegionName) := if r∈(["A","B","C"]:List RegionName) then 1 else 0
  let s : State Ext :=
    { mem:=fun _ _=>Cell.mk .int 0
      regs:=fun _ _ _=>none
      pids:=fun _=>0
      numPids:=fun _=>1
      undef:=fun d _ _=>defaultValue d }
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨⟨by decide,by decide,by decide,?_⟩,by decide,by decide,by decide⟩
    intro a b _
    change Fin 1 × Fin 1 at a b
    exact Subsingleton.elim a b
  · intro o j active
    change Fin 2 at o
    fin_cases o <;> trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active
      change Fin 2 at i
      fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;>
        have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro o j active
      change Fin 1 at o
      fin_cases o
      change Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,()) := Subsingleton.elim _ _
      subst j
      decide
    · intro i
      exact i.elim0
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> rfl

#axiomsClean legal_unscaled_inputs
#axiomsClean equivalenceUnscaled
end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
