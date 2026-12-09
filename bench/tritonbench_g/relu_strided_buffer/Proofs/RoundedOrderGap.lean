import bench.tritonbench_g.relu_strided_buffer.FPEquiv
import bench.tritonbench_g.relu_strided_buffer.Proofs.LegacyFPEquiv
import bench.tritonbench_g.relu_strided_buffer.Proofs.PublicIO
import bench.support.FP.Rounded.SingleRows


/-! A genuine grid-order obstruction under the existing public domain.
Both actual source orders succeed and are safe; this is deliberately not a
strong refutation of the registered program pair. -/
namespace VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open TritonBenchG.ReluStridedBuffer SignedView StructuralTile StructuralGrid StructuralControl
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 30000

private def x : SignedView.View := ⟨"X",0,1⟩
private def y : SignedView.View := ⟨"Y",0,0⟩
private def n : Nat := 513
private def args := Raw.arguments x y n
private def c := parameters args
private abbrev back := Single.back
private def datum (i : Nat) : Ext := if i<512 then .fin 0 else .fin 1
private def initial : State Ext where
  mem := fun r i=>Cell.mk .fp32 (if r="X" then datum i else .fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

private theorem cmp : back.compareLt none .fp32=some Ext.lt := rfl
private theorem scalar_zero : scalarResult back Ext.lt (.fin 0)=.fin 0 := by
  change scalarResult Single.back Ext.lt (.fin 0)=.fin 0
  unfold scalarResult scalarZero
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,
    nearestExactSingle,exactSingle,arith,format,nearest,kindFormat,Ext.lt,
    Single.nearestIn_zero]
private theorem scalar_one : scalarResult back Ext.lt (.fin 1)=.fin 1 := by
  change scalarResult Single.back Ext.lt (.fin 1)=.fin 1
  unfold scalarResult scalarZero
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,
    nearestExactSingle,exactSingle,arith,format,nearest,kindFormat,Ext.lt,
    Single.nearestIn_zero,Single.one24]

private theorem width : c.B=512 := by decide
private theorem onetile : c.oneTile = Bool.true := by decide
private theorem ctacount : args.C=2 := by decide
private theorem cv : views c = ⟨x,y,n,512⟩ := by rfl

private theorem fold_value {ι : Type} (ls : List ι) (active : ι→Prop) [DecidablePred active]
    (mem : StructuralTile.Memory Ext) (v : Cell Ext)
    (hit : (∃ i∈ls,active i) ∨ mem "Y" 0=v) :
    (ls.foldl (fun m i => if active i then writeCell m "Y" 0 v else m) mem) "Y" 0=v := by
  induction ls generalizing mem with
  | nil => simpa using hit
  | cons i is ih =>
    by_cases h : active i
    · simp only [List.foldl_cons,h,if_true]
      apply ih
      right
      simp [writeCell]
    · simp only [List.foldl_cons,h,if_false]
      apply ih
      rcases hit with ⟨j,hj,ha⟩|hval
      · rcases List.mem_cons.mp hj with e|hm
        · subst j; contradiction
        · exact .inl ⟨j,hm,ha⟩
      · exact .inr hval

private theorem fold_preserve {ι : Type} (ls : List ι) (active : ι→Prop) [DecidablePred active]
    (mem : StructuralTile.Memory Ext) (v : Cell Ext) (i : Nat) :
    (ls.foldl (fun m j => if active j then writeCell m "Y" 0 v else m) mem) "X" i=mem "X" i := by
  induction ls generalizing mem with
  | nil => rfl
  | cons j js ih =>
    rw [List.foldl_cons,ih]
    by_cases h : active j <;> simp [h,writeCell]

private theorem tile_result (p : Nat) (hp : p=0 ∨ p=1) (mem : StructuralTile.Memory Ext)
    (entry : ∀ i,mem "X" i=Cell.mk .fp32 (datum i)) :
    tileOutput back Ext.lt (views c) p mem "Y" 0=Cell.mk .fp32 (.fin (p:ℝ)) ∧
      ∀ i,tileOutput back Ext.lt (views c) p mem "X" i=mem "X" i := by
  rw [cv]
  unfold tileOutput
  let step := fun (m : StructuralTile.Memory Ext) (i : TileIndex [512]) =>
    if p*512+i.1.val<n then writeCell m "Y" 0 (Cell.mk .fp32 (.fin (p:ℝ))) else m
  have equal (m : StructuralTile.Memory Ext) (i : TileIndex [512]) : (if p*512+i.1.val<n then
      writeCell m y.region (y.address (p*512+i.1.val))
        (.mk .fp32 (scalarResult back Ext.lt ((mem x.region (x.address (p*512+i.1.val))).read .fp32)))
      else m)=step m i := by
    by_cases h : p*512+i.1.val<n
    · have hd : datum (p*512+i.1.val)=.fin (p:ℝ) := by
        rcases hp with rfl|rfl <;> simp [datum,i.1.isLt] <;> omega
      simp only [step,h,if_true]
      have readx : x.address (p*512+i.1.val)=p*512+i.1.val := by simp [x,SignedView.View.address,SignedView.View.signedAddress]; omega
      have ready : y.address (p*512+i.1.val)=0 := by simp [y,SignedView.View.address,SignedView.View.signedAddress]
      rw [readx,ready]
      change writeCell m "Y" 0 (.mk .fp32 (scalarResult back Ext.lt ((mem "X" _).read .fp32)))=_
      rw [entry]
      change writeCell m "Y" 0 (.mk .fp32 (scalarResult back Ext.lt (datum _)))=_
      rw [hd]
      rcases hp with rfl|rfl <;> simp [scalar_zero,scalar_one]
    · simp [step,h]
  change ((TileShape.allIndices [512]).foldl _ mem) "Y" 0 = _ ∧ _
  simp_rw [equal]
  constructor
  · apply fold_value
    left
    refine ⟨(0,()),TileShape.mem_allIndices _ _,?_⟩
    rcases hp with rfl|rfl <;> decide
  · intro i
    exact fold_preserve _ _ _ _ i


private def invocation (folded : Bool) (pid : Nat) := ReluIO.invocation back folded x y n pid

private theorem actual_step (folded : Bool) (p : Nat) (hp : p=0 ∨ p=1) (s : State Ext)
    (entry : ∀ i,s.mem "X" i=Cell.mk .fp32 (datum i)) :
    ∃ t,(invocation folded p).run s=some t ∧
      t.mem "Y" 0=Cell.mk .fp32 (.fin (p:ℝ)) ∧
      ∀ i,t.mem "X" i=Cell.mk .fp32 (datum i) := by
  let start := (invocation folded p).initial s
  have startMem : start.mem=s.mem := rfl
  have startPid : start.pids 0=p := rfl
  obtain ⟨actual,flat,ran,fr,obs⟩:=kernel_execution back Ext.lt cmp c start
  have ids : kernelIds c start=[p] := by simp [kernelIds,onetile,startPid]
  rw [ids] at fr
  have flatEq : flat=flatState (tileOutput back Ext.lt (views c)) p start := by
    exact Option.some.inj (fr.symm.trans rfl)
  subst flat
  have value := tile_result p hp start.mem (by rw [startMem]; exact entry)
  refine ⟨actual,?_,?_,?_⟩
  · cases folded
    · exact ran
    · change exec back (foldedKernel c) start=some actual
      rw [←folded_execution]
      exact ran
  · rw [obs.1]
    exact value.1
  · intro i
    rw [obs.1]
    exact (value.2 i).trans (entry i)

private def launch (folded : Bool) := KernelLaunch.ofInvocations
  (sourceOf folded x y n) (jobs folded x y n)

private def order (folded : Bool) (p q : Nat) :=
  [(sourceOf folded x y n,programOf (ReluIO.invocation Exact.back folded x y n p)),
   (sourceOf folded x y n,programOf (ReluIO.invocation Exact.back folded x y n q))]

private theorem exact_jobs (folded : Bool) : (launch folded).programs =
    [programOf (ReluIO.invocation Exact.back folded x y n 0),
     programOf (ReluIO.invocation Exact.back folded x y n 1)] := by
  unfold launch KernelLaunch.ofInvocations jobs
  rw [show (Raw.arguments x y n).C=2 from ctacount]
  rfl

private theorem serialization (folded : Bool) (swap : Bool) :
    Serialization [launch folded] (if swap then order folded 1 0 else order folded 0 1) := by
  apply (serialization_launch _ _).mpr
  cases swap
  · refine ⟨[programOf (ReluIO.invocation Exact.back folded x y n 0),programOf (ReluIO.invocation Exact.back folded x y n 1)],?_,rfl⟩
    rw [exact_jobs]
  · refine ⟨[programOf (ReluIO.invocation Exact.back folded x y n 1),programOf (ReluIO.invocation Exact.back folded x y n 0)],?_,rfl⟩
    rw [exact_jobs]
    exact List.Perm.swap _ _ []

private theorem executed_order (folded : Bool) (p q : Nat) (hp : p=0 ∨ p=1) (hq : q=0 ∨ q=1) :
    ∃ t,runSchedule (runs (order folded p q) nearestExactSingle Single.plans) initial=some t ∧
      t.mem "Y" 0=Cell.mk .fp32 (.fin (q:ℝ)) := by
  obtain ⟨a,ar,_,ax⟩:=actual_step folded p hp initial (by intro i; rfl)
  obtain ⟨b,br,bv,_⟩:=actual_step folded q hq a ax
  refine ⟨b,?_,bv⟩
  change runSchedule [invocation folded p,invocation folded q] initial=some b
  simp only [runSchedule,ar,br,Option.bind_some]

private def vals : (IO.FP.io x y n).Inputs :=
  Fin.cases (fun j=>datum j.1.val) (fun i=>i.elim0)

private def bounds (r : RegionName) := if r="X" then n else if r="Y" then 1 else 0

private theorem standard : StandardInputs (IO.FP.io x y n) vals := by
  intro i j active
  have eq : i=(0:Fin 1) := Fin.eq_zero i
  subst i
  change Bounded (datum j.1.val)
  unfold datum
  split_ifs <;> exact ⟨_,rfl,by norm_num [standardBound]⟩

private theorem in_bounds : (IO.FP.io x y n).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r h
    change r∉(["X","Y"]:List RegionName) at h
    by_cases a : r="X" <;> by_cases b : r="Y" <;> simp_all [bounds]
  · intro i j active
    have eq : i=(0:Fin 1) := Fin.eq_zero i
    subst i
    change x.address j.1.val < bounds "X"
    simp [x,SignedView.View.address,SignedView.View.signedAddress,bounds]
  · intro i j active
    have eq : i=(0:Fin 1) := Fin.eq_zero i
    subst i
    change y.address j.1.val < bounds "Y"
    simp [y,SignedView.View.address,SignedView.View.signedAddress,bounds]
  · intro i; exact i.elim0

private theorem cells : (IO.FP.io x y n).InputCells vals initial := by
  intro i j active
  have eq : i=(0:Fin 1) := Fin.eq_zero i
  subst i
  change initial.mem "X" (x.address j.1.val)=Cell.mk .fp32 (datum j.1.val)
  simp [initial,x,SignedView.View.address,SignedView.View.signedAddress]

private theorem chosen_safe (folded : Bool) (p q : Nat) :
    ScheduleSafe bounds (runs (order folded p q) nearestExactSingle Single.plans) initial := by
  change ScheduleSafe bounds ([p,q].map (ReluIO.invocation back folded x y n)) initial
  exact ReluIO.schedule_safe back Ext.lt cmp folded x y n vals bounds in_bounds [p,q] initial

/-- A legal zero-output-stride instance has two permitted, successful serializations
whose observable cells differ. This is not a strong pair refutation: the candidate
can still run in the same order as the original. -/
theorem serialization_disagrees :
    ∃ (r : Rounding),AdmitsTable r ∧ ∃ plans vals,
      IO.FP.admissible x y n vals ∧ StandardInputs (IO.FP.io x y n) vals ∧
      ∃ bounds s,(IO.FP.io x y n).InBounds bounds vals ∧ (IO.FP.io x y n).InputCells vals s ∧
      ∃ xs ys,Serialization ((original x y n).launches vals) xs ∧
      Serialization ((candidate x y n).launches vals) ys ∧
      ScheduleSafe bounds (runs xs r plans) s ∧ ScheduleSafe bounds (runs ys r plans) s ∧
      ∃ a b,runSchedule (runs xs r plans) s=some a ∧ runSchedule (runs ys r plans) s=some b ∧
        outputCell (IO.FP.io x y n) vals (0:Fin 1) (⟨0,by decide⟩,()) a ≠
          outputCell (IO.FP.io x y n) vals (0:Fin 1) (⟨0,by decide⟩,()) b := by
  obtain ⟨a,ar,av⟩:=executed_order Bool.false 0 1 (.inl rfl) (.inr rfl)
  obtain ⟨b,br,bv⟩:=executed_order Bool.true 1 0 (.inr rfl) (.inl rfl)
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,Single.plans,vals,trivial,standard,
    bounds,initial,in_bounds,cells,order Bool.false 0 1,order Bool.true 1 0,
    serialization Bool.false Bool.false,serialization Bool.true Bool.true,
    chosen_safe Bool.false 0 1,chosen_safe Bool.true 1 0,a,b,ar,br,?_⟩
  change mapCell id (a.mem "Y" 0) ≠ mapCell id (b.mem "Y" 0)
  rw [av,bv]
  norm_num [mapCell,mapValue]

theorem not_order_independent :
    ¬ ((original x y n).pair (candidate x y n)).Equivalent := by
  intro equal
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,ys,hx,hy,safeX,safeY,a,b,ra,rb,ne⟩ :=
    serialization_disagrees
  obtain ⟨_,_,a',b',ra',rb',same,_,_⟩ :=
    equal r ok plans vals adm std bounds inb s cells xs hx ys hy
  have ea : a=a' := Option.some.inj (ra.symm.trans ra')
  have eb : b=b' := Option.some.inj (rb.symm.trans rb')
  subst a' b'
  exact ne (same (0:Fin 1) (⟨0,by decide⟩,()) trivial)

#axiomsClean not_order_independent
#axiomsClean tile_result
#axiomsClean serialization_disagrees
end
end VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP
