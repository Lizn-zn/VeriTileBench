import bench.tritonbench_g.matmul_triton1.Proofs.RoundedSourceSafety
import bench.tritonbench_g.matmul_triton1.Proofs.RoundedWitness
import bench.tritonbench_g.matmul_triton1.Proofs.RoundedMaskSafety
import bench.support.FP.Rounded.ScheduleWrites
import bench.support.FP.Rounded.LaunchPermutation
namespace VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001
open VeriTile.Bench.Repairs.IntScaledMatmul.Revision001
open GridExecution (atProgram Outside)
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def program (pid : Nat) : LaunchProgram := {pids := axis0 pid}
private def invocation (r : Rounding) (plans : Plans) (k : ComputeKernel) (pid : Nat) : Invocation Ext :=
  (program pid).invocation k r plans
private theorem initial_eq (r : Rounding) (plans : Plans) (k : ComputeKernel) (pid : Nat) (s : State Ext) :
    (invocation r plans k pid).initial s = atProgram s pid := rfl
private theorem serial (p : Core.Parameters) (k : ComputeKernel) (xs : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.grid k (Geometry.count (Core.geometry p))] xs) :
    ∃ ids : List Nat, ids.Perm (List.range (Geometry.count (Core.geometry p))) ∧
        xs=ids.map (fun pid=>(k,program pid)) := by
  exact serialization_mapped k _ program (fun g=>g.pids 0) (fun _=>rfl) xs h

private theorem accumulator_reads (r : Rounding) (plans : Plans) (p : Core.Parameters)
    (initial current : State Ext) (ha : p.input≠p.output) (hb : p.weight≠p.output)
    (read : Outside p.output initial current) (pid k : Nat) :
    accumulation r plans p (atProgram current pid) k=accumulation r plans p (atProgram initial pid) k := by
  have a (n : Nat) : aValues r plans p (atProgram current pid) n=aValues r plans p (atProgram initial pid) n := by
    funext i
    simp only [aValues,Core.row,Core.rowBlock,Core.aOffset,atProgram,read _ _ ha]
  have b (n : Nat) : bValues r plans p (atProgram current pid) n=bValues r plans p (atProgram initial pid) n := by
    funext i
    simp only [bValues,Core.column,Core.columnBlock,Core.bOffset,atProgram,read _ _ hb]
  induction k with
  | zero=>rfl
  | succ k ih=>simp only [accumulation,ih,a,b]

private theorem owner (p : Core.Parameters) (hgeo : Geometry.Valid (Core.geometry p))
    (pid q : Nat) (hp : pid<Geometry.count (Core.geometry p)) (hq : q<Geometry.count (Core.geometry p))
    (initial : State Ext) (i j : Core.CIndex p) (hi : Core.active p (atProgram initial pid) i)
    (hj : Core.active p (atProgram initial q) j)
    (eq : Core.cOffset p (atProgram initial pid) i=Core.cOffset p (atProgram initial q) j) : pid=q ∧ i=j := by
  have hi' := (Core.active_at p initial pid hp i).mp hi
  have hj' := (Core.active_at p initial q hq j).mp hj
  rw [Core.offset_at p initial pid hp,Core.offset_at p initial q hq] at eq
  have same : pid=q := by
    by_contra h
    exact Geometry.stores_disjoint (Core.geometry p) hgeo pid q hp hq h i j hi' hj' eq
  subst q
  exact ⟨rfl,Geometry.offset_injective (Core.geometry p) hgeo pid i j hi' hj' eq⟩

private def writeSet (p : Core.Parameters) (initial : State Ext) (pid : Nat) (reg : RegionName) (off : Nat) : Prop :=
  reg=p.output ∧ ∃ i : Core.CIndex p, Core.active p (atProgram initial pid) i ∧ off=Core.cOffset p (atProgram initial pid) i
private def writeValue (r : Rounding) (plans : Plans) (p : Core.Parameters) (initial : State Ext)
    (pid : Nat) (reg : RegionName) (off : Nat) : FP.Structural.Cell Ext := by
  classical
  exact if h : writeSet p initial pid reg off then .mk .real
      (accumulation r plans p (atProgram initial pid) (Core.steps p) (Classical.choose h.2)) else .mk .real (.fin 0)
private theorem write_value (r : Rounding) (plans : Plans) (p : Core.Parameters) (hgeo : Geometry.Valid (Core.geometry p))
    (initial : State Ext) (pid : Nat) (hp : pid<Geometry.count (Core.geometry p)) (i : Core.CIndex p)
    (hi : Core.active p (atProgram initial pid) i) :
    writeValue r plans p initial pid p.output (Core.cOffset p (atProgram initial pid) i) =
      .mk .real (accumulation r plans p (atProgram initial pid) (Core.steps p) i) := by
  have h : writeSet p initial pid p.output (Core.cOffset p (atProgram initial pid) i) := ⟨rfl,i,hi,rfl⟩
  unfold writeValue
  rw [dif_pos h]
  have hc := Classical.choose_spec h.2
  have eq := (owner p hgeo pid pid hp hp initial i _ hi hc.1 hc.2).2
  exact congrArg (fun j=>FP.Structural.Cell.mk .real (accumulation r plans p (atProgram initial pid) (Core.steps p) j)) eq.symm

private theorem local_exec (r : Rounding) (plans : Plans) (p : Core.Parameters)
    (canon : FiniteSource.Canonical p) (ready : FiniteIndex.Ready p) (hgeo : Geometry.Valid (Core.geometry p))
    (ha : p.input≠p.output) (hb : p.weight≠p.output) (initial : State Ext)
    (mask : Bool) (pid : Nat) (hp : pid<Geometry.count (Core.geometry p)) (current : State Ext)
    (read : Outside p.output initial current) :
    ∃ final,(invocation r plans (if mask then Kernel.maskHoisted p else Kernel.source p) pid).run current=some final ∧
      Outside p.output initial final ∧
      (∀ reg off,writeSet p initial pid reg off→final.mem reg off=writeValue r plans p initial pid reg off) ∧
      (∀ reg off,¬writeSet p initial pid reg off→final.mem reg off=current.mem reg off) := by
  let st:=atProgram current pid
  have active_eq (i : Core.CIndex p) : Core.active p st i↔Core.active p (atProgram initial pid) i := Iff.rfl
  have off_eq (i : Core.CIndex p) : Core.cOffset p st i=Core.cOffset p (atProgram initial pid) i := rfl
  have small := SourceRuntime.scalar_parameters_small p canon ready
  have pidSmall : st.pids 0 < 2^64 := by
    change pid < 2^64
    have h : pid < FiniteIndex.count p := hp
    have := ready.launch
    omega
  have bmSmall : p.blockRows ≤ 2^64 := by have := ready.blockRows.2; omega
  have bnSmall : p.blockColumns ≤ 2^64 := by have := ready.blockColumns.2; omega
  have bkSmall : p.blockInner ≤ 2^64 := by have := ready.blockInner.2; omega
  obtain ⟨final,ran,mem⟩ : ∃ final, FP.Structural.exec (model r plans)
      (if mask then Kernel.maskHoisted p else Kernel.source p) st=some final ∧ final.mem=(written r plans p st).mem := by
    cases mask
    · exact ActualSource.source_execution_memory r plans p st small pidSmall bmSmall bnSmall bkSmall
    · exact ActualMask.source_execution_memory r plans p st small pidSmall bmSmall bnSmall bkSmall
  have local_frame (reg : RegionName) (off : Nat) (outside : ¬writeSet p initial pid reg off) :
      final.mem reg off=current.mem reg off := by
    rw [mem]
    unfold written
    apply State.masked_scatter_frame
    by_cases h : reg=p.output
    · right
      intro i member ha eq
      exact outside ⟨h,i,(active_eq i).mp ha,eq.trans (off_eq i)⟩
    · exact .inl h
  refine ⟨final,ran,fun reg off h=>(local_frame reg off (by simp [writeSet,h])).trans (read reg off h),?_,local_frame⟩
  intro reg off ⟨rreg,i,hi,hoff⟩
  subst reg
  rw [hoff,write_value r plans p hgeo initial pid hp i hi,←off_eq i,mem]
  unfold written
  have hinj : ∀ a b : Core.CIndex p, Core.active p st a → Core.active p st b → Core.cOffset p st a=Core.cOffset p st b → a=b := by
    intro a b aa ab eq
    exact (owner p hgeo pid pid hp hp current a b aa ab eq).2
  have wr := State.masked_readback_active p.output (Core.cOffset p st)
    (fun j=>FP.Structural.Cell.mk .real (accumulation r plans p st (Core.steps p) j)) (Core.active p st) st i ((active_eq i).mpr hi) hinj
  refine wr.trans ?_
  change FP.Structural.Cell.mk .real (accumulation r plans p (atProgram current pid) (Core.steps p) i)=_
  rw [accumulator_reads r plans p initial current ha hb read]

private theorem ordered_run (r : Rounding) (plans : Plans) (p : Core.Parameters)
    (canon : FiniteSource.Canonical p) (ready : FiniteIndex.Ready p) (hgeo : Geometry.Valid (Core.geometry p))
    (ha : p.input≠p.output) (hb : p.weight≠p.output) (mask : Bool)
    (ids : List Nat) (perm : ids.Perm (List.range (Geometry.count (Core.geometry p)))) (initial : State Ext) :
    ∃ final,runSchedule (ids.map (invocation r plans (if mask then Kernel.maskHoisted p else Kernel.source p))) initial=some final ∧
      Outside p.output initial final ∧
      (∀ pid∈ids,∀ reg off,writeSet p initial pid reg off→final.mem reg off=writeValue r plans p initial pid reg off) ∧
      (∀ reg off,(∀ pid∈ids,¬writeSet p initial pid reg off)→final.mem reg off=initial.mem reg off) := by
  apply schedule_writes (job:=invocation r plans (if mask then Kernel.maskHoisted p else Kernel.source p))
    (valid:=fun pid=>pid<Geometry.count (Core.geometry p)) (reads:=Outside p.output initial)
    (writes:=writeSet p initial) (value:=writeValue r plans p initial) ?_
    (local_exec r plans p canon ready hgeo ha hb initial mask) ids (fun pid hm=>List.mem_range.mp (perm.mem_iff.mp hm)) initial
    (fun _ _ _=>rfl)
  intro pid q hp hq reg off wp wq
  obtain ⟨_,i,hi,ei⟩:=wp
  obtain ⟨_,j,hj,ej⟩:=wq
  have same:=(owner p hgeo pid q hp hq initial i j hi hj (ei.symm.trans ej)).1
  subst q
  rfl

private theorem invocation_safe (r : Rounding) (plans : Plans) (p : Core.Parameters)
    (canon : FiniteSource.Canonical p) (ready : FiniteIndex.Ready p)
    (vals : (IO.FP.io p).Inputs) (bounds : RegionName → Nat) (inBounds : (IO.FP.io p).InBounds bounds vals)
    (mask : Bool) (pid : Nat) (hp : pid<Geometry.count (Core.geometry p)) (s : State Ext) :
    (invocation r plans (if mask then Kernel.maskHoisted p else Kernel.source p) pid).Safe bounds s := by
  let st := atProgram s pid
  have ha : ∀ q (i : Core.AIndex p), Core.row p st i.1<p.rows →
      i.2.1.val<p.innerSize-q*p.blockInner → Core.aOffset p st q i<bounds p.input := by
    intro q i hr hk
    have hk' : q*p.blockInner+i.2.1.val<p.innerSize := by omega
    have bound := inBounds.2.1 (0 : Fin 2)
      (⟨Core.row p st i.1,hr⟩,⟨_,hk'⟩,()) trivial
    change Core.row p st i.1*p.inputRow+(q*p.blockInner+i.2.1.val)*p.inputInner<bounds p.input at bound
    convert bound using 1
    unfold Core.aOffset
    ring
  have hb : ∀ q (i : Core.BIndex p), i.1.val<p.innerSize-q*p.blockInner →
      Core.column p st i.2.1<p.columns → Core.bOffset p st q i<bounds p.weight := by
    intro q i hk hc
    have hk' : q*p.blockInner+i.1.val<p.innerSize := by omega
    have bound := inBounds.2.1 (1 : Fin 2)
      (⟨_,hk'⟩,⟨Core.column p st i.2.1,hc⟩,()) trivial
    change (q*p.blockInner+i.1.val)*p.weightInner+Core.column p st i.2.1*p.weightColumn<bounds p.weight at bound
    convert bound using 1
    unfold Core.bOffset
    ring
  have hc : ∀ i : Core.CIndex p, Core.active p st i → Core.cOffset p st i<bounds p.output := by
    intro i h
    exact inBounds.2.2.1 (0 : Fin 1)
      (⟨Core.row p st i.1,h.1⟩,⟨Core.column p st i.2.1,h.2⟩,()) trivial
  have hpid : st.pids 0 < FiniteIndex.count p := hp
  cases mask
  · exact ActualSource.source_safe r plans p bounds st canon ready hpid ha hb hc
  · exact ActualMask.source_safe r plans p bounds st canon ready hpid ha hb hc

private theorem ordered_safe (r : Rounding) (plans : Plans) (p : Core.Parameters)
    (canon : FiniteSource.Canonical p) (ready : FiniteIndex.Ready p)
    (vals : (IO.FP.io p).Inputs) (bounds : RegionName → Nat) (inBounds : (IO.FP.io p).InBounds bounds vals)
    (mask : Bool) (ids : List Nat) (legal : ∀ pid∈ids,pid<Geometry.count (Core.geometry p)) (initial : State Ext) :
    ScheduleSafe bounds (ids.map (invocation r plans (if mask then Kernel.maskHoisted p else Kernel.source p))) initial := by
  induction ids generalizing initial with
  | nil=>trivial
  | cons pid ids ih=>
    refine ⟨invocation_safe r plans p canon ready vals bounds inBounds mask pid (legal pid (by simp)) initial,?_⟩
    intro t _
    exact ih (fun q m=>legal q (by simp [m])) t

specification equivalence (p : Core.Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_equivalent R (p:=original p) (q:=candidate p) rfl
  intro r ok plans vals admissible std bounds bounded initial cells xs hx ys hy
  obtain ⟨canon,ready,storage,hgeo,ha,hb⟩:=admissible
  obtain ⟨l,lp,le⟩:=serial p (Kernel.source p) xs hx
  obtain ⟨rr,rp,re⟩:=serial p (Kernel.maskHoisted p) ys hy
  have ls : runs xs r plans=l.map (invocation r plans (Kernel.source p)) := by
    rw [le]; simp [runs,List.map_map,Function.comp_def,invocation]
  have rs : runs ys r plans=rr.map (invocation r plans (Kernel.maskHoisted p)) := by
    rw [re]; simp [runs,List.map_map,Function.comp_def,invocation]
  obtain ⟨a,ar,_,aw,af⟩:=ordered_run r plans p canon ready hgeo ha hb Bool.false l lp initial
  obtain ⟨b,br,_,bw,bf⟩:=ordered_run r plans p canon ready hgeo ha hb Bool.true rr rp initial
  have frame (ids : List Nat) (perm : ids.Perm (List.range (Geometry.count (Core.geometry p)))) (t : State Ext)
    (f : ∀ reg off,(∀ pid∈ids,¬writeSet p initial pid reg off)→t.mem reg off=initial.mem reg off) :
      (IO.FP.io p).Frame vals initial t := by
    intro reg off outside
    apply f
    intro pid member claim
    obtain ⟨h,i,act,eq⟩:=claim
    let j : TileIndex [p.rows,p.columns] := (⟨Core.row p (atProgram initial pid) i.1,act.1⟩,
      ⟨Core.column p (atProgram initial pid) i.2.1,act.2⟩,())
    have out := outside.1 (0:Fin 1) j trivial
    change reg≠p.output ∨ off≠Core.cOffset p (atProgram initial pid) i at out
    exact (out.resolve_left (fun e=>e h)) eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lp a af,frame rr rp b bf⟩
  · rw [ls]; exact ordered_safe r plans p canon ready vals bounds bounded Bool.false l (fun pid hm=>List.mem_range.mp (lp.mem_iff.mp hm)) initial
  · rw [rs]; exact ordered_safe r plans p canon ready vals bounds bounded Bool.true rr (fun pid hm=>List.mem_range.mp (rp.mem_iff.mp hm)) initial
  · rw [ls]; exact ar
  · rw [rs]; exact br
  · intro o j active
    have eo : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    let x : Core.LogicalIndex p := (j.1,j.2.1)
    obtain ⟨pid,hpid,i,hr,hc⟩:=Geometry.covers (Core.geometry p) hgeo x
    have ai : Core.active p (atProgram initial pid) i := (Core.active_at p initial pid hpid i).mpr
      (Geometry.owns_active (Core.geometry p) pid x i hr hc)
    have offset : Core.cOffset p (atProgram initial pid) i=Geometry.address (Core.geometry p) x := by
      rw [Core.offset_at p initial pid hpid]
      simp only [Geometry.offset,Geometry.address,hr,hc]
    have wr : writeSet p initial pid p.output (Geometry.address (Core.geometry p) x) := ⟨rfl,i,ai,offset.symm⟩
    change mapCell id (a.mem p.output (Geometry.address (Core.geometry p) x)) =
      mapCell id (b.mem p.output (Geometry.address (Core.geometry p) x))
    rw [aw pid (lp.mem_iff.mpr (List.mem_range.mpr hpid)) _ _ wr,
      bw pid (rp.mem_iff.mpr (List.mem_range.mpr hpid)) _ _ wr]

#axiomsClean accumulator_reads
#axiomsClean owner
#axiomsClean local_exec
#axiomsClean ordered_run
#axiomsClean invocation_safe
#axiomsClean ordered_safe
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP
