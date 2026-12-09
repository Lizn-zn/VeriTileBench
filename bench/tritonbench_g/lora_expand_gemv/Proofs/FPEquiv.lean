import bench.tritonbench_g.lora_expand_gemv.Proofs.RoundedGrid
import bench.tritonbench_g.lora_expand_gemv.Proofs.RoundedSafety
import bench.tritonbench_g.lora_expand_gemv.Proofs.RoundedPair
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.RoundedFP
open VeriTile Triton FP.Structural FPValue RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private def ports (r : Rounding) (plans : Plans) : Actual.Ports Ext where
  model := RoundedKernelPair.backend r plans
  sum := fun p dtype {shape} ax keepDims xs i =>
    ofFloat dtype (treeSum r p dtype none
      (fun k=>toFloat dtype (axisLanes shape ax keepDims xs i k))
      (plans.sums p shape ax keepDims i).tree)
  sum_support := by intros; rfl
private def Good (M : Algebra Ext) : Prop := ∃ p : Actual.Ports Ext,p.model=M

private theorem good_rounded (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) :=
  ⟨ports r plans,rfl⟩

private theorem schedule_safe (p : Actual.Ports Ext) (g : Geometry) (raw : Nat→Int)
    (v : Valid g raw) (bounds : RegionName→Nat) (bounded : IOBinding.Bounds g bounds)
    (ids : List Nat) (inside : ∀ q∈ids,q<g.count) (s : State Ext)
    (metadata : Actual.Metadata g raw s) :
    ScheduleSafe bounds (ids.map (Actual.inv p g)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons q qs ih =>
    have hq:=inside q (by simp)
    have hc:=coordinates g q hq
    have positive : 0<g.N:=by omega
    let start:=Actual.entry p g q s
    have md : (start.mem "I" (start.pids 1)).read .int=logicalIndex g raw (q/g.N) := metadata _ hc.2
    have domain : (start.mem "I" (start.pids 1)).read .int=-1 ∨ 0≤(start.mem "I" (start.pids 1)).read .int := by
      rw [md]
      exact (v.ids _ hc.2).imp id And.left
    refine ⟨?_,?_⟩
    · change TraceSafe p.model bounds (source .singleHalf .single g.parameters) start
      apply ActualSafety.source_safe p g start positive bounds domain
      · exact bounded.index _ hc.2
      · intro active k hk
        apply bounded.x _ _ hc.2
        rcases hk with even|h
        · have eq:=v.even even
          have ht:=k.isLt
          omega
        · exact h
      · intro active k hk
        have h := (v.ids _ hc.2).resolve_left (by rwa [md] at active)
        have hl : (logicalIndex g raw (q/g.N)).toNat<g.L := Int.toNat_lt h.1 |>.2 h.2
        rw [md]
        exact bounded.w _ _ _ hl hc.1 hk
      · intro active
        exact bounded.y _ _ hc.2 hc.1
    · intro t ran
      obtain ⟨u,ru,mem⟩:=Actual.step_source p g raw v q hq s metadata
      have eq : t=u := Option.some.inj (ran.symm.trans ru)
      subst t
      exact ih (fun j hj=>inside j (by simp [hj])) u (Actual.step_metadata p g raw q s u mem metadata)

/-- Complete output-column × batch grid, with both serializations independently
chosen. The zero-column case schedules no invocations. -/
specification equivalence (g : Geometry) (R : Rules) : original g ≡[R] candidate g := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original g) (candidate g) rfl Good good_rounded
  intro M good allowed xs ys hxs hys vals domain bounds bounded initial cells
  obtain ⟨p,hm⟩:=good
  subst M
  obtain ⟨raw,v,indices⟩:=domain.1
  have binding:=ProgramIO.InputCells.toInputBinding cells
  have metadata : Actual.Metadata g raw initial := by
    intro b hb
    have h := binding (0:Fin 4) (⟨b,hb⟩,()) trivial
    exact h.trans (indices b hb)
  have hb : IOBinding.Bounds g bounds := by
    constructor
    · intro b h; exact bounded.2.1 (0:Fin 4) (⟨b,h⟩,()) trivial
    · intro b k h hk; exact bounded.2.1 (1:Fin 4) (⟨b,h⟩,⟨k,hk⟩,()) trivial
    · intro l n k hl hn hk; exact bounded.2.1 (2:Fin 4) (⟨l,hl⟩,⟨n,hn⟩,⟨k,hk⟩,()) trivial
    · intro b n hb hn; exact bounded.2.2.1 (0:Fin 1) (⟨b,hb⟩,⟨n,hn⟩,()) trivial
  obtain ⟨l,lp,le⟩:=Actual.serial g (source .singleHalf .single g.parameters) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩:=Actual.serial g (unitSplitSource g.parameters) (ys vals) (hys vals)
  have ls : runsOn (xs vals) p.model=l.map (Actual.inv p g) := by rw [le]; simp [runsOn,List.map_map,Function.comp_def,Actual.inv]
  have rs : runsOn (ys vals) p.model=r.map (Actual.candidateInv p g) := by rw [re]; simp [runsOn,List.map_map,Function.comp_def,Actual.candidateInv]
  have legal (ids : List Nat) (perm : ids.Perm (List.range g.count)) : ∀ q∈ids,q<g.count :=
    fun q h=>List.mem_range.mp (perm.subset h)
  have unique (ids : List Nat) (perm : ids.Perm (List.range g.count)) :
      ids.Pairwise (fun q k=>Actual.outOffset g q≠Actual.outOffset g k) := by
    have nd : ids.Nodup := perm.nodup_iff.mpr List.nodup_range
    apply List.pairwise_iff_get.mpr
    intro i j lt eq
    have hh := offset_injective g raw v (ids.get i) (ids.get j)
      (legal ids perm _ (List.get_mem _ _)) (legal ids perm _ (List.get_mem _ _)) eq
    have hne := List.pairwise_iff_get.mp nd i j lt
    exact hne hh
  obtain ⟨a,ar,aw,af⟩:=Actual.grid_execution p g raw v l (legal l lp) (unique l lp) initial metadata
  obtain ⟨b,br,bw,bf⟩:=Actual.grid_execution p g raw v r (legal r rp) (unique r rp) initial metadata
  have cg : runSchedule (r.map (Actual.inv p g)) initial=runSchedule (r.map (Actual.candidateInv p g)) initial ∧
      ∀ bounds,ScheduleSafe bounds (r.map (Actual.inv p g)) initial ↔
        ScheduleSafe bounds (r.map (Actual.candidateInv p g)) initial := by
    by_cases positive : 0<g.N
    · exact schedule_congruence (Actual.inv p g) (Actual.candidateInv p g)
        (fun q s=>ActualPair.kernel_run p.model g positive (Actual.entry p g q s))
        (fun q s bounds=>ActualPair.kernel_safe p.model g positive bounds (Actual.entry p g q s)) r initial
    · have empty : r=[] := List.eq_nil_iff_forall_not_mem.mpr fun q h=>by
        have he : g.N=0:=by omega
        have hq:=legal r rp q h
        simp [Geometry.count,he] at hq
      rw [empty]; exact ⟨rfl,fun _=>Iff.rfl⟩
  have frame (ids : List Nat) (perm : ids.Perm (List.range g.count)) (t : State Ext)
      (f : ∀ reg off,(reg≠"Y" ∨ ∀ q∈ids,off≠Actual.outOffset g q)→t.mem reg off=initial.mem reg off) :
      (IO.FP.io g).Frame vals initial t := by
    intro reg off outside
    apply f
    by_cases eq : reg="Y"
    · right
      intro q qmem
      have hc:=coordinates g q (legal ids perm q qmem)
      exact (outside.1 (0:Fin 1) (⟨q/g.N,hc.2⟩,⟨q%g.N,hc.1⟩,()) trivial).resolve_left (fun h=>h eq)
    · left
      intro e
      exact eq (by cases reg; cases e; rfl)
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lp a af,frame r rp b bf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) p.model) initial
    rw [ls]; exact schedule_safe p g raw v bounds hb l (legal l lp) initial metadata
  · change ScheduleSafe bounds (runsOn (ys vals) p.model) initial
    rw [rs]; exact (cg.2 bounds).mp (schedule_safe p g raw v bounds hb r (legal r rp) initial metadata)
  · change runSchedule (runsOn (xs vals) p.model) initial=some a
    rw [ls]; exact ar
  · change runSchedule (runsOn (ys vals) p.model) initial=some b
    rw [rs,←cg.1]; exact br
  · intro o j active
    have eo : o=(0:Fin 1):=Fin.eq_zero o
    subst o
    let q := j.1.val*g.N+j.2.1.val
    obtain ⟨hq,hb,hn⟩:=coverage g j.1.val j.2.1.val j.1.isLt j.2.1.isLt
    have off : Actual.outOffset g q=yoff g j.1.val j.2.1.val := by unfold Actual.outOffset q; rw [hb,hn]
    change mapCell id (a.mem "Y" (yoff g j.1.val j.2.1.val)) =
      mapCell id (b.mem "Y" (yoff g j.1.val j.2.1.val))
    rw [←off,aw q (lp.mem_iff.mpr (List.mem_range.mpr hq)),bw q (rp.mem_iff.mpr (List.mem_range.mpr hq))]

private def test : Geometry := ⟨1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,Bool.true⟩
private theorem test_valid : Valid test (fun _=>0) := by
  constructor
  · decide
  · decide
  · decide
  · decide
  · decide
  · intro b hb; simpa [test] using hb
  · intro b hb; right; simp [logicalIndex,test]
  · intro b k hb hk
    simp [test,xoff] at *
    omega
  · intro l n k hl hn hk
    simp [test,woff] at *
    omega
  · intro b n hb hn
    simp [test,yoff] at *
    omega
  · decide
  · decide
  · decide
  · decide
  · decide
  · decide

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io test).Inputs,
      IO.FP.admissible test vals ∧ StandardInputs (IO.FP.io test) vals ∧
      ∃ bounds s,(IO.FP.io test).InBounds bounds vals ∧
        (IO.FP.io test).InputCells vals s := by
  let io := IO.FP.io test
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>(0:Int)
    | ⟨1,_⟩ => fun _=>Ext.fin 0
    | ⟨2,_⟩ => fun _=>Ext.fin 0
    | ⟨3,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun r _=>if r="I" then Cell.mk .int 0 else if r="W" then Cell.mk .fp16 (.fin 0) else Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨fun _=>0,test_valid,fun _ _=>rfl⟩,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 4 at i; fin_cases i
    · trivial
    all_goals exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 4 at i; fin_cases i
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 4 at i; fin_cases i <;> rfl
#axiomsClean legal_inputs

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.RoundedFP
