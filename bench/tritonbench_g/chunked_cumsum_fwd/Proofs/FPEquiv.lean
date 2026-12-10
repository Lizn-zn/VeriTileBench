import bench.tritonbench_g.chunked_cumsum_fwd.Proofs.RoundedMemory
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleWrites
import bench.support.FP.Rounded.ScheduleCongruence

/-! Complete chunked-cumsum grid: source execution, access safety, both
independent serializations, consistent output writers and the complete frame. -/

namespace VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Kernel Kernel.Math Kernel.Scalar
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private def program (c : Geometry) (bias soft : Bool) (lo hi : Ext) (l : Launch) : LaunchProgram :=
  programOf (job c bias soft lo hi l) (job c bias soft lo hi l).arguments

private def inv (M : Algebra Ext) (c : Geometry) (bias soft : Bool) (lo hi : Ext) (l : Launch) : Invocation Ext :=
  (program c bias soft lo hi l).on (kernel c bias soft) M
private def cand (M : Algebra Ext) (c : Geometry) (bias soft : Bool) (lo hi : Ext) (l : Launch) : Invocation Ext :=
  (program c bias soft lo hi l).on (PairSource.candidateKernel c bias soft) M

private theorem serial (c : Geometry) (bias soft : Bool) (lo hi : Ext) (k : ComputeKernel)
    (xs : List (ComputeKernel × LaunchProgram)) (h : Serialization [.ofInvocations k (jobs c bias soft lo hi)] xs) :
    ∃ ls : List Launch,ls.Perm c.grid ∧ xs=ls.map (fun l=>(k,program c bias soft lo hi l)) := by
  exact serialization_mapped k c.grid (program c bias soft lo hi)
    (fun p=>⟨p.pids 0,p.pids 1,p.pids 2⟩)
    (fun l=>by cases l; rfl) xs
    (by simpa [KernelLaunch.ofInvocations,jobs,program,List.map_map] using h)

private theorem consistent (c : Geometry) (p : Actual.Primitives Ext c) (bias soft : Bool) (lo hi : Ext) (ref : State Ext) :
    ∀ l q,c.valid l→c.valid q→∀ r o,tileFootprint c l (r,o)→tileFootprint c q (r,o)→
      Actual.tileMemory c p bias soft lo hi l ref r o=Actual.tileMemory c p bias soft lo hi q ref r o := by
  intro l q hl hq r o wl wq
  by_cases eq : l=q
  · rw [eq]
  · rcases wl with ⟨rEq,i,j,h,e⟩|⟨rEq,i,j,h,e⟩
    · change r="out" at rEq; change o=outAddress c.layout l i.val j.val at e
      subst r; subst o; exact False.elim ((other_tile_outside c l q hl hq eq i j h).1 wq)
    · change r="sum" at rEq; change o=outAddress c.layout l i.val j.val at e
      subst r; subst o; exact False.elim ((other_tile_outside c l q hl hq eq i j h).2 wq)

private theorem local_run (M : Algebra Ext) (good : Actual.Good M) (c : Geometry) (sizes : Sizes c)
    (bias soft : Bool) (lo hi : Ext) (ref : State Ext) (l : Launch) (hl : c.valid l)
    (s : State Ext) (read : InputEq s ref) :
    ∃ t,(inv M c bias soft lo hi l).run s=some t ∧ InputEq t ref ∧
      (∀ r o,tileFootprint c l (r,o)→t.mem r o=Actual.tileMemory c (Actual.ports M good c) bias soft lo hi l ref r o) ∧
      (∀ r o,¬tileFootprint c l (r,o)→t.mem r o=s.mem r o) := by
  let p := Actual.ports M good c
  let t := (Actual.sourceRun c p bias soft lo hi l s).val
  have ran : (inv M c bias soft lo hi l).run s=some t := (Actual.sourceRun c p bias soft lo hi l s).property
  have frame : ∀ r o,¬tileFootprint c l (r,o)→t.mem r o=s.mem r o :=
    Actual.tile_frame c p sizes bias soft lo hi l hl s
  have f : Frame c [l] s t := by
    intro r o outside; exact frame r o (fun hit=>outside ⟨l,by simp,hit⟩)
  refine ⟨t,ran,reads_preserved c [l] s t ref read f,?_,frame⟩
  intro r o hit
  change (Actual.sourceRun c p bias soft lo hi l s).val.mem r o=_
  rw [Actual.sourceRun_mem c p sizes bias soft lo hi l hl]
  exact Actual.output_mem_congr c p bias soft lo hi l hl s ref read r o hit

private theorem local_safe (M : Algebra Ext) (good : Actual.Good M) (c : Geometry) (sizes : Sizes c)
    (bias soft : Bool) (lo hi : Ext) (vals : (IO.FP.io c bias).Inputs) (bounds : RegionName→Nat)
    (hb : (IO.FP.io c bias).InBounds bounds vals) (l : Launch) (hl : c.valid l) (s : State Ext) :
    (inv M c bias soft lo hi l).Safe bounds s := by
  change TraceSafe M bounds (kernel c bias soft) (tileState l (bindBounds s lo hi))
  apply Actual.source_traceSafe c (Actual.ports M good c) sizes bias soft lo hi l hl s bounds
  · intro i j active
    have ht : l.chunk*c.chunk+j.val < c.sequence := by
      have hs := chunk_start_lt c l hl
      change head c.layout l i.val < c.heads ∧
        j.val < min c.chunk (c.sequence-l.chunk*c.chunk) at active
      omega
    have eq : dtAddress c.layout l i.val j.val =
        l.batch*c.dtBatch+(l.chunk*c.chunk+j.val)*c.dtTime+head c.layout l i.val*c.dtHead := by
      simp [dtAddress, Geometry.layout]
      ring
    rw [eq]
    exact hb.2.1 (0:Fin 3)
      (⟨l.batch,hl.1⟩,⟨l.chunk*c.chunk+j.val,ht⟩,⟨head c.layout l i.val,active.1⟩,()) trivial
  · intro enabled i hi
    exact hb.2.1 (2:Fin 3) (⟨head c.layout l i.val,hi⟩,()) enabled
  · intro i hi
    exact hb.2.1 (1:Fin 3) (⟨head c.layout l i.val,hi⟩,()) trivial
  · intro i j active
    rw [out_packed]
    exact hb.2.2.1 (0:Fin 2)
      (⟨l.batch,hl.1⟩,⟨head c.layout l i.val,active.1⟩,⟨l.chunk,hl.2.1⟩,⟨j.val,active.2⟩,()) trivial
  · intro i j active
    rw [out_packed]
    exact hb.2.2.1 (1:Fin 2)
      (⟨l.batch,hl.1⟩,⟨head c.layout l i.val,active.1⟩,⟨l.chunk,hl.2.1⟩,⟨j.val,active.2⟩,()) trivial

private theorem schedule_safe (M : Algebra Ext) (good : Actual.Good M) (c : Geometry) (sizes : Sizes c)
    (bias soft : Bool) (lo hi : Ext) (vals : (IO.FP.io c bias).Inputs) (bounds : RegionName→Nat)
    (hb : (IO.FP.io c bias).InBounds bounds vals) (ls : List Launch)
    (legal : ∀ l∈ls,c.valid l) (s : State Ext) :
    ScheduleSafe bounds (ls.map (inv M c bias soft lo hi)) s := by
  induction ls generalizing s with
  | nil => trivial
  | cons l ls ih =>
    refine ⟨local_safe M good c sizes bias soft lo hi vals bounds hb l (legal l (by simp)) s,
      fun t _=>ih (fun q h=>legal q (by simp [h])) t⟩

specification equivalence (c : Geometry) (bias soft : Bool) (lo hi : Ext) (R : Rules) :
    original c bias soft lo hi ≡[R] candidate c bias soft lo hi := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions
    (original c bias soft lo hi) (candidate c bias soft lo hi) rfl Actual.Good Actual.good_rounded
  intro M good allowed xs ys hxs hys vals dom bounds bounded initial cells
  let p := Actual.ports M good c
  obtain ⟨l,lp,le⟩:=serial c bias soft lo hi (kernel c bias soft) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩:=serial c bias soft lo hi (PairSource.candidateKernel c bias soft) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (inv M c bias soft lo hi) := by rw [le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rs : runsOn (ys vals) M=r.map (cand M c bias soft lo hi) := by rw [re]; simp [runsOn,List.map_map,Function.comp_def,cand]
  have legal (ids : List Launch) (perm : ids.Perm c.grid) : ∀ l∈ids,c.valid l :=
    fun i h=>(c.mem_grid i).mp (perm.subset h)
  have res (ids : List Launch) (perm : ids.Perm c.grid) :=
    schedule_writes (inv M c bias soft lo hi) c.valid (fun s=>InputEq s initial)
      (fun l r o=>tileFootprint c l (r,o)) (fun l r o=>Actual.tileMemory c p bias soft lo hi l initial r o)
      (consistent c p bias soft lo hi initial) (local_run M good c dom.1 bias soft lo hi initial)
      ids (legal ids perm) initial ⟨fun _=>rfl,fun _=>rfl,fun _=>rfl⟩
  obtain ⟨a,ar,_,aw,af⟩:=res l lp
  obtain ⟨b,br,_,bw,bf⟩:=res r rp
  have cg := schedule_congruence (inv M c bias soft lo hi) (cand M c bias soft lo hi)
    (fun l s=>(RoundedSourcePair.kernel_congr M good.mul c bias soft ((inv M c bias soft lo hi l).initial s)).1)
    (fun l s bnd=>(RoundedSourcePair.kernel_congr M good.mul c bias soft ((inv M c bias soft lo hi l).initial s)).2 bnd) r initial
  have frame (ids : List Launch) (perm : ids.Perm c.grid) (t : State Ext)
    (f : ∀ r o,(∀ l∈ids,¬tileFootprint c l (r,o))→t.mem r o=initial.mem r o) :
      (IO.FP.io c bias).Frame vals initial t := by
    intro reg off outside
    apply f
    intro q hq hit
    have hvalid := legal ids perm q hq
    rcases hit with ⟨hr,i,j,act,e⟩ | ⟨hr,i,j,act,e⟩
    · let coord : TileIndex [c.batches,c.heads,c.chunks,c.chunk] :=
        (⟨q.batch,hvalid.1⟩,⟨head c.layout q i.val,act.1⟩,⟨q.chunk,hvalid.2.1⟩,⟨j.val,act.2⟩,())
      exact (outside.1 (0:Fin 2) coord trivial).elim (fun h=>h hr) (fun h=>h (e.trans (out_packed c q i.val j.val)))
    · let coord : TileIndex [c.batches,c.heads,c.chunks,c.chunk] :=
        (⟨q.batch,hvalid.1⟩,⟨head c.layout q i.val,act.1⟩,⟨q.chunk,hvalid.2.1⟩,⟨j.val,act.2⟩,())
      exact (outside.1 (1:Fin 2) coord trivial).elim (fun h=>h hr) (fun h=>h (e.trans (out_packed c q i.val j.val)))
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lp a af,frame r rp b bf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact schedule_safe M good c dom.1 bias soft lo hi vals bounds bounded l (legal l lp) initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (cg.2 bounds).mp (schedule_safe M good c dom.1 bias soft lo hi vals bounds bounded r (legal r rp) initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ar
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rs,←cg.1]; exact br
  · intro o j active
    change Fin 2 at o; fin_cases o
    all_goals
      let off := packed c j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val
      obtain ⟨q,hq,i,k,act,hb,hh,hk,hj⟩:=cover c j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val
        j.1.isLt j.2.1.isLt j.2.2.1.isLt j.2.2.2.1.isLt
      have eq : off=outAddress c.layout q i.val k.val := by
        rw [out_packed,hb,hh,hk,hj]
    · change mapCell id (a.mem "out" off)=mapCell id (b.mem "out" off)
      have h : tileFootprint c q ("out",off) := .inl ⟨rfl,i,k,act,eq⟩
      rw [aw q (lp.mem_iff.mpr hq) _ _ h,bw q (rp.mem_iff.mpr hq) _ _ h]
    · change mapCell id (a.mem "sum" off)=mapCell id (b.mem "sum" off)
      have h : tileFootprint c q ("sum",off) := .inr ⟨rfl,i,k,act,eq⟩
      rw [aw q (lp.mem_iff.mpr hq) _ _ h,bw q (rp.mem_iff.mpr hq) _ _ h]

private def testShape : Geometry := ⟨1,1,1,1,1,1,1,1,1,1,by decide,by decide⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io testShape Bool.true).Inputs,
      IO.FP.admissible testShape Bool.true vals ∧ StandardInputs (IO.FP.io testShape Bool.true) vals ∧
      ∃ bounds s,(IO.FP.io testShape Bool.true).InBounds bounds vals ∧
        (IO.FP.io testShape Bool.true).InputCells vals s := by
  let io := IO.FP.io testShape Bool.true
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>Ext.fin 0
    | ⟨1,_⟩ => fun _=>Ext.fin 0
    | ⟨2,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun _ _=>Cell.mk .fp32 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · constructor <;> decide
  · intro i j active; change Fin 3 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 3 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 2 at i; fin_cases i
      all_goals change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j
      all_goals have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 3 at i; fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedFP
