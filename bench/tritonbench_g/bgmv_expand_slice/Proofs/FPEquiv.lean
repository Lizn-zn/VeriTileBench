import bench.tritonbench_g.bgmv_expand_slice.FPEquiv
import bench.tritonbench_g.bgmv_expand_slice.Proofs.RoundedIOSafety
import bench.tritonbench_g.bgmv_expand_slice.Proofs.PairConnection
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.LaunchInjective
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.StrictLaunches

/-! The complete publicly registered grid with independently chosen serializations, actual FP16 tree and FP32 epilogue, and all output cells and frame. -/

namespace VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Direct Direct.FPValues
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def reduction (r : Rounding) (plans : Plans) : Reduction Ext where
  apply := fun p dtype {shape} ax keepDims xs i =>
    ofFloat dtype (treeSum r p dtype none
      (fun k=>toFloat dtype (axisLanes shape ax keepDims xs i k))
      (plans.sums p shape ax keepDims i).tree)

private def Good (M : Algebra Ext) : Prop :=
  ∃ R : Reduction Ext, Actual.machine M R=M ∧ PairConnection.AdditionCommutes M

private theorem good_rounded (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) := by
  refine ⟨reduction r plans,rfl,?_⟩
  intro x y
  change r.apply none (some .fp32) .real (x.add y)=r.apply none (some .fp32) .real (y.add x)
  have h : x.add y=y.add x := by cases x <;> cases y <;> simp [Ext.add,add_comm]
  rw [h]

private def program (h : Call) (p : Geometry.Program h) : LaunchProgram :=
  {clearRegisters:=Bool.true
   pids:=fun ax=>if ax=0 then p.row else if ax=1 then p.batch else 0
   numPids:=some (fun ax=>if ax=0 then h.N else if ax=1 then h.batches else 1)}

private theorem program_injective (h : Call) : Function.Injective (program h) := by
  intro p q eq
  have b : p.batch=q.batch := congrArg (fun g : LaunchProgram=>g.pids 1) eq
  have r : p.row=q.row := congrArg (fun g : LaunchProgram=>g.pids 0) eq
  cases p; cases q
  simp_all

private def inv (M : Algebra Ext) (h : Call) (p : Geometry.Program h) : Invocation Ext :=
  (program h p).on (Surface.source h) M

private def cand (M : Algebra Ext) (h : Call) (p : Geometry.Program h) : Invocation Ext :=
  (program h p).on (Kernels.outputFirst h) M

private theorem inv_eq (M : Algebra Ext) (red : Reduction Ext) (same : Actual.machine M red=M)
    (h : Call) (p : Geometry.Program h) : inv M h p=Actual.inv M red h p := by
  unfold inv Actual.inv Actual.invocation PublicExecution.invocation program LaunchProgram.on
  rw [same]

private theorem serial (h : Call) (vals : (IO.FP.io h).Inputs) (k : ComputeKernel)
    (xs : List (ComputeKernel × LaunchProgram)) (hs : Serialization [.ofJobs k (jobs h vals)] xs) :
    ∃ ls : List (Geometry.Program h), ls.Perm (Geometry.programs h) ∧ xs=ls.map (fun p=>(k,program h p)) := by
  exact serialization_mapped_injective k (Geometry.programs h) (program h) (program_injective h) xs
    (by simpa [KernelLaunch.ofJobs,jobs,PublicIO.sourceIO,List.map_map,Function.comp_def,PublicIO.invocation,PublicExecution.invocation,program,programOf] using hs)

specification equivalence (h : Call) (R : Rules) : original h ≡[R] candidate h := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original h) (candidate h) rfl Good good_rounded
  intro M good allowed xs ys hxs hys vals domain bounds bounded initial cells
  obtain ⟨red,hmach,comm⟩:=good
  have hbound : (PublicIO.sourceIO M red id h).InBounds bounds vals := bounded
  have binding : (PublicIO.sourceIO M red id h).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have metadata := PublicIO.index_binding M red id h vals initial binding
  have valid (b : Nat) (hb : b<h.batches) (positive : 0<h.N) :
      (Actual.data initial).indices b=-1 ∨ 0≤(Actual.data initial).indices b := by
    have hh := metadata positive ⟨b,hb⟩
    change (Actual.data initial).indices b=PublicIO.index vals ⟨b,hb⟩ at hh
    rw [hh]; exact domain.1 ⟨b,hb⟩
  obtain ⟨l,lp,le⟩:=serial h vals (Surface.source h) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩:=serial h vals (Kernels.outputFirst h) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (inv M h) := by rw [le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rs : runsOn (ys vals) M=r.map (cand M h) := by rw [re]; simp [runsOn,List.map_map,Function.comp_def,cand]
  have unique : (Geometry.programs h).Pairwise (fun p q=>FPGrid.address h p≠FPGrid.address h q) := by
    simpa [FPGrid.address,Geometry.outputOffset,VeriTile.Bench.Repairs.BgmvExpandSlice.Direct.Geometry.outputOffset] using Geometry.programs_unique h
  have result (ids : List (Geometry.Program h)) (perm : ids.Perm (Geometry.programs h)) :
      ∃ t,runSchedule (ids.map (inv M h)) initial=some t ∧
        (∀ p∈ids,(Actual.data initial).indices p.batch≠-1→
          t.mem "Y" (FPGrid.address h p)=.mk .real (Actual.actualValue M red h p (Actual.data initial))) ∧
        (∀ name off,Actual.Outside h initial ids name off→t.mem name off=initial.mem name off) := by
    have un := (List.Perm.pairwise_iff (fun h=>Ne.symm h) perm).mpr unique
    by_cases positive : 0<h.N
    · obtain ⟨t,ran,writes,frame⟩:=Actual.grid_execution M red h ids initial (fun b hb=>valid b hb positive) un
      exact ⟨t,by rw [show (inv M h)=Actual.inv M red h from funext (inv_eq M red hmach h)]; exact ran,writes,frame⟩
    · have empty : ids=[] := List.eq_nil_iff_forall_not_mem.mpr fun p _=>by have hp:=p.rowInside;omega
      subst ids
      exact ⟨initial,rfl,by simp,fun _ _ _=>rfl⟩
  obtain ⟨a,ar,aw,af⟩:=result l lp
  obtain ⟨b,br,bw,bf⟩:=result r rp
  have actualSafe (ids : List (Geometry.Program h)) : ScheduleSafe bounds (ids.map (inv M h)) initial := by
    rw [show (inv M h) = Actual.inv M red h from funext (inv_eq M red hmach h)]
    exact ActualIO.schedule_safe M red id h vals domain.1 bounds hbound ids initial metadata
  have sourcePair := PairConnection.source_pair M comm h
  have cg := schedule_congruence (inv M h) (cand M h)
    (fun p s=>sourcePair.run ((inv M h p).initial s))
    (fun p s bnd=>sourcePair.safe bnd ((inv M h p).initial s)) r initial
  have frame (ids : List (Geometry.Program h)) (t : State Ext)
    (f : ∀ name off,Actual.Outside h initial ids name off→t.mem name off=initial.mem name off) :
      (IO.FP.io h).Frame vals initial t := by
    intro name off outside
    apply f
    by_cases other : name≠"Y"
    · exact .inl other
    · right
      intro p member active
      have positive : 0<h.N := by have := p.rowInside;omega
      have hh := metadata positive ⟨p.batch,p.batchInside⟩
      change (Actual.data initial).indices p.batch=PublicIO.index vals ⟨p.batch,p.batchInside⟩ at hh
      have miss := outside.1 (0:Fin 1) (⟨p.batch,p.batchInside⟩,⟨p.row,p.rowInside⟩,PUnit.unit) (by rwa [hh] at active)
      exact miss.resolve_left (fun neq=>other (by simpa using neq))
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l a af,frame r b bf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact actualSafe l
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (cg.2 bounds).mp (actualSafe r)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ar
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rs,←cg.1]; exact br
  · intro o j active
    have eq : o=(0:Fin 1):=Fin.eq_zero o
    subst o
    let p : Geometry.Program h := ⟨j.1.val,j.2.1.val,j.1.isLt,j.2.1.isLt⟩
    have hp := Geometry.programs_complete h p
    have positive : 0<h.N := by have := p.rowInside;omega
    have hh := metadata positive j.1
    change (Actual.data initial).indices p.batch=PublicIO.index vals j.1 at hh
    have hit : (Actual.data initial).indices p.batch≠-1 := by rw [hh]; exact active
    change mapCell id (a.mem "Y" (FPGrid.address h p)) =
      mapCell id (b.mem "Y" (FPGrid.address h p))
    rw [aw p (lp.mem_iff.mpr hp) hit,bw p (rp.mem_iff.mpr hp) hit]

private def testCall : Call :=
  ⟨1,1,1,1,1,0,1,by decide,by decide,by decide,Bool.false,by decide,Bool.true,.fp32,.fp16,.fp32⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io testCall).Inputs,
      IO.FP.admissible testCall vals ∧ StandardInputs (IO.FP.io testCall) vals ∧
      ∃ bounds s,(IO.FP.io testCall).InBounds bounds vals ∧
        (IO.FP.io testCall).InputCells vals s := by
  let io := IO.FP.io testCall
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>Ext.fin 0
    | ⟨1,_⟩ => fun _=>Ext.fin 0
    | ⟨2,_⟩ => fun _=>Ext.fin 0
    | ⟨3,_⟩ => fun _=>(0:Int)
  let s : State Ext :=
    {mem:=fun r _=>if r="Indices" then Cell.mk .int 0 else if r="W" then Cell.mk .fp16 (.fin 0) else Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · intro batch; exact .inr (le_refl 0)
  · intro i j active; change Fin 4 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 4 at i; fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 4 at i; fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.RoundedFP
