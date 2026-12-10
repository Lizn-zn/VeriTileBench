import bench.tritonbench_g.bmm_optimized.Proofs.RoundedWitness
import bench.tritonbench_g.bmm_optimized.Proofs.RoundedWholeSafety
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.ScheduleWrites
import VeriTile.Triton.Float.MaskedScatter

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt BmmOptimized Source Execution
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def program (s : Shape) (c : Config) (pid : Program) : LaunchProgram where
  clearRegisters:=Bool.true
  pids:=fun ax=>if ax=0 then pid.1 else if ax=1 then pid.2.1 else if ax=2 then pid.2.2 else 0
  numPids:=some (fun ax=>if ax=0 then s.gx c else if ax=1 then s.gy c else if ax=2 then s.batch else 1)
private def inv (M : Algebra Ext) (s : Shape) (c : Config) (pid : Program) : Invocation Ext :=
  (program s c pid).on (Source.kernel (parameters s c)) M
private def cand (M : Algebra Ext) (s : Shape) (c : Config) (pid : Program) : Invocation Ext :=
  (program s c pid).on (Source.quotientRemainder (parameters s c)) M
private theorem initial_eq (M : Algebra Ext) (s : Shape) (c : Config) (pid : Program) (initial : State Ext) :
    (inv M s c pid).initial initial=Bridge.start s c pid initial := rfl

private theorem serial (s : Shape) (c : Config) (k : ComputeKernel) (vals : (IO.FP.io s c).Inputs)
    (xs : List (ComputeKernel×LaunchProgram))
    (hs : Serialization [.ofJobs k ((sourceIO s c).schedule vals)] xs) :
    ∃ ids : List Program,ids.Perm (programs s c) ∧ xs=ids.map (fun p=>(k,program s c p)) := by
  apply serialization_mapped k (programs s c) (program s c)
    (fun g=>(g.pids 0,g.pids 1,g.pids 2)) (fun p=>by cases p; rfl)
  simpa [KernelLaunch.ofJobs,sourceIO,Interface.io,programOf,Interface.invocation,program,List.map_map] using hs

def ReadEq (initial s : State Ext) : Prop :=
  (∀ o,s.mem "A" o=initial.mem "A" o) ∧ (∀ o,s.mem "B" o=initial.mem "B" o)

theorem accumulator_reads (r : Rounding) (plans : Plans) (s : Shape) (c : Config) (pid : Program)
    (initial current : State Ext) (read : ReadEq initial current) (k : Nat) :
    roundedAccum r plans (parameters s c) (Bridge.start s c pid current) k =
      roundedAccum r plans (parameters s c) (Bridge.start s c pid initial) k := by
  have a (k : Nat) : loadA r plans (parameters s c) (Bridge.start s c pid current) k=
      loadA r plans (parameters s c) (Bridge.start s c pid initial) k := by
    rw [loadA_fun,loadA_fun]
    funext i
    change (model r plans).fp32Load (if _ then (current.mem "A" _).read .real else .fin 0)=_
    simp only [Bridge.start,parameters,row,rowBlock,aOffset,read.1]
  have b (k : Nat) : loadB r plans (parameters s c) (Bridge.start s c pid current) k=
      loadB r plans (parameters s c) (Bridge.start s c pid initial) k := by
    rw [loadB_fun,loadB_fun]
    funext i
    change (model r plans).fp32Load (if _ then (current.mem "B" _).read .real else .fin 0)=_
    simp only [Bridge.start,parameters,column,columnBlock,bOffset,read.2]
  induction k with
  | zero=>rfl
  | succ k ih=>simp only [roundedAccum,ih,a,b]

private theorem lane_injective (c : Config) : Function.Injective (Bridge.laneOf (c:=c)) := by
  intro i j equal
  rcases i with ⟨i1,i2,⟨⟩⟩
  rcases j with ⟨j1,j2,⟨⟩⟩
  have e := Prod.mk.inj equal
  exact Prod.ext (Fin.ext e.1) (Prod.ext (Fin.ext e.2) rfl)

private theorem owner (s : Shape) (c : Config) (p q : Program) (hp : p∈programs s c) (hq : q∈programs s c)
    (initial current : State Ext) (i j : TileIndex [c.tm,c.tn])
    (hi : active (parameters s c) (Bridge.start s c p initial) i)
    (hj : active (parameters s c) (Bridge.start s c q current) j)
    (eq : oOffset (parameters s c) (Bridge.start s c p initial) i=
      oOffset (parameters s c) (Bridge.start s c q current) j) : p=q ∧ i=j := by
  rw [Bridge.o_offset,Bridge.o_offset] at eq
  have own := output_owner s c p q hp hq (Bridge.laneOf i) (Bridge.laneOf j)
    (Bridge.lane_mem c i) (Bridge.lane_mem c j)
    ((Bridge.active_exact s c p hp initial i).mp hi) ((Bridge.active_exact s c q hq current j).mp hj) eq
  exact ⟨own.1,lane_injective c own.2⟩

private def writeSet (s : Shape) (c : Config) (initial : State Ext) (pid : Program) (r : RegionName) (off : Nat) : Prop :=
  r="O" ∧ ∃ i : TileIndex [c.tm,c.tn],active (parameters s c) (Bridge.start s c pid initial) i ∧
    off=oOffset (parameters s c) (Bridge.start s c pid initial) i
private def writeValue (r : Rounding) (plans : Plans) (s : Shape) (c : Config) (initial : State Ext)
    (pid : Program) (reg : RegionName) (off : Nat) : FP.Structural.Cell Ext := by
  classical
  exact if h : writeSet s c initial pid reg off then .mk .real
    (roundedAccum r plans (parameters s c) (Bridge.start s c pid initial) (iterations (parameters s c)) (Classical.choose h.2))
    else .mk .real (.fin 0)

private theorem write_value (r : Rounding) (plans : Plans) (s : Shape) (c : Config) (initial : State Ext)
    (pid : Program) (hp : pid∈programs s c) (i : TileIndex [c.tm,c.tn])
    (hi : active (parameters s c) (Bridge.start s c pid initial) i) :
    writeValue r plans s c initial pid "O" (oOffset (parameters s c) (Bridge.start s c pid initial) i)=
      .mk .real (roundedAccum r plans (parameters s c) (Bridge.start s c pid initial) (iterations (parameters s c)) i) := by
  have h : writeSet s c initial pid "O" (oOffset (parameters s c) (Bridge.start s c pid initial) i) :=
    ⟨rfl,i,hi,rfl⟩
  unfold writeValue
  rw [dif_pos h]
  have hc := Classical.choose_spec h.2
  have eq := (owner s c pid pid hp hp initial initial i _ hi hc.1 hc.2).2
  exact congrArg (fun j=>FP.Structural.Cell.mk .real (roundedAccum r plans (parameters s c) (Bridge.start s c pid initial) (iterations (parameters s c)) j)) eq.symm

private theorem local_exec (r : Rounding) (plans : Plans) (s : Shape) (c : Config) (initial : State Ext)
    (pid : Program) (hp : pid∈programs s c) (current : State Ext) (read : ReadEq initial current) :
    ∃ final,(inv (model r plans) s c pid).run current=some final ∧ ReadEq initial final ∧
      (∀ reg off,writeSet s c initial pid reg off→final.mem reg off=writeValue r plans s c initial pid reg off) ∧
      (∀ reg off,¬writeSet s c initial pid reg off→final.mem reg off=current.mem reg off) := by
  let p:=parameters s c
  let st:=Bridge.start s c pid current
  let orig:=Bridge.start s c pid initial
  have active_eq (i : TileIndex [c.tm,c.tn]) : active p st i↔active p orig i := Iff.rfl
  have off_eq (i : TileIndex [c.tm,c.tn]) : oOffset p st i=oOffset p orig i := rfl
  obtain ⟨final,ran,mem⟩:=rounded_correctness r plans p st
  have local_frame (reg : RegionName) (off : Nat) (outside : ¬writeSet s c initial pid reg off) :
      final.mem reg off=current.mem reg off := by
    rw [mem]
    unfold scatterRounded
    apply State.masked_scatter_frame
    by_cases h : reg="O"
    · right
      intro i member ha eq
      exact outside ⟨h,i,(active_eq i).mp ha,eq.trans (off_eq i)⟩
    · exact .inl h
  refine ⟨final,ran,⟨fun off=>(local_frame "A" off (by simp [writeSet])).trans (read.1 off),
    fun off=>(local_frame "B" off (by simp [writeSet])).trans (read.2 off)⟩,?_,local_frame⟩
  intro reg off ⟨rreg,i,ha,hoff⟩
  subst reg
  rw [hoff,write_value r plans s c initial pid hp i ha,←off_eq i,mem]
  unfold scatterRounded
  have hinj : ∀ a b : CIndex p, active p st a → active p st b → oOffset p st a=oOffset p st b → a=b := by
    intro a b aa ab eq
    exact (owner s c pid pid hp hp current current a b aa ab eq).2
  have written := State.masked_readback_active p.O (oOffset p st)
    (fun j=>FP.Structural.Cell.mk .real (roundedAccum r plans p st (iterations p) j)) (active p st) st i ((active_eq i).mpr ha) hinj
  refine written.trans ?_
  change FP.Structural.Cell.mk .real (roundedAccum r plans (parameters s c) (Bridge.start s c pid current) (iterations (parameters s c)) i)=_
  rw [accumulator_reads r plans s c pid initial current read]

private theorem ordered_run (r : Rounding) (plans : Plans) (s : Shape) (c : Config)
    (ids : List Program) (perm : ids.Perm (programs s c)) (initial : State Ext) :
    ∃ final,runSchedule (ids.map (inv (model r plans) s c)) initial=some final ∧ ReadEq initial final ∧
      (∀ pid∈ids,∀ reg off,writeSet s c initial pid reg off→final.mem reg off=writeValue r plans s c initial pid reg off) ∧
      (∀ reg off,(∀ pid∈ids,¬writeSet s c initial pid reg off)→final.mem reg off=initial.mem reg off) := by
  apply schedule_writes (job:=inv (model r plans) s c) (valid:=fun pid=>pid∈programs s c)
    (reads:=ReadEq initial) (writes:=writeSet s c initial) (value:=writeValue r plans s c initial)
    ?_ (local_exec r plans s c initial) ids (fun pid hm=>perm.mem_iff.mp hm) initial ⟨fun _=>rfl,fun _=>rfl⟩
  intro p q hp hq reg off wp wq
  obtain ⟨_,i,hi,ei⟩:=wp
  obtain ⟨_,j,hj,ej⟩:=wq
  have same:=(owner s c p q hp hq initial initial i j hi hj (ei.symm.trans ej)).1
  subst q
  rfl

private theorem schedule_safe (r : Rounding) (plans : Plans) (s : Shape) (c : Config)
    (ids : List Program) (legal : ∀ p∈ids,p∈programs s c) (bounds : RegionName→Nat)
    (ha : ∀ i,i<s.batch*s.m*s.k→i<bounds "A") (hb : ∀ i,i<s.batch*s.k*s.n→i<bounds "B")
    (ho : ∀ i,i<s.size→i<bounds "O") (initial : State Ext) :
    ScheduleSafe bounds (ids.map (inv (model r plans) s c)) initial := by
  induction ids generalizing initial with
  | nil=>trivial
  | cons pid ids ih=>
    refine ⟨selected_rounded_safe r plans s c pid (legal pid (by simp)) bounds ha hb ho initial,?_⟩
    intro t _
    exact ih (fun q m=>legal q (by simp [m])) t

private theorem same_schedule (M : Algebra Ext) (s : Shape) (c : Config) (ids : List Program) (initial : State Ext) :
    runSchedule (ids.map (inv M s c)) initial=runSchedule (ids.map (cand M s c)) initial ∧
    ∀ bounds,ScheduleSafe bounds (ids.map (inv M s c)) initial↔ScheduleSafe bounds (ids.map (cand M s c)) initial :=
  schedule_congruence (inv M s c) (cand M s c)
    (fun pid t=>(PairConnection.source_pair M (parameters s c)).run (Bridge.start s c pid t))
    (fun pid t b=>(PairConnection.source_pair M (parameters s c)).safe b (Bridge.start s c pid t)) ids initial

specification equivalence (s : Shape) (c : Config) (R : Rules) : original s c ≡[R] candidate s c := by
  apply RoundedKernelPair.of_equivalent R (p:=original s c) (q:=candidate s c) rfl
  intro r ok plans vals admissible std bounds bounded initial cells xs hx ys hy
  obtain ⟨l,lp,le⟩:=serial s c (Source.kernel (parameters s c)) vals xs hx
  obtain ⟨rr,rp,re⟩:=serial s c (Source.quotientRemainder (parameters s c)) vals ys hy
  have ls : runs xs r plans=l.map (inv (model r plans) s c) := by
    rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rs : runs ys r plans=rr.map (cand (model r plans) s c) := by
    rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,cand]
  obtain ⟨a,ar,_,aw,af⟩:=ordered_run r plans s c l lp initial
  obtain ⟨b,br,_,bw,bf⟩:=ordered_run r plans s c rr rp initial
  have ha (i : Nat) (hi : i<s.batch*s.m*s.k) : i<bounds "A" :=
    bounded.2.1 (0:Fin 2) (⟨i,hi⟩,()) trivial
  have hb (i : Nat) (hi : i<s.batch*s.k*s.n) : i<bounds "B" :=
    bounded.2.1 (1:Fin 2) (⟨i,hi⟩,()) trivial
  have ho (i : Nat) (hi : i<s.size) : i<bounds "O" :=
    bounded.2.2.1 (0:Fin 1) (⟨i,hi⟩,()) trivial
  have frame (ids : List Program) (perm : ids.Perm (programs s c)) (t : State Ext)
    (f : ∀ reg off,(∀ pid∈ids,¬writeSet s c initial pid reg off)→t.mem reg off=initial.mem reg off) :
      (IO.FP.io s c).Frame vals initial t := by
    intro reg off outside
    apply f
    intro pid member claim
    obtain ⟨h,i,act,eq⟩:=claim
    have live:=(Bridge.active_exact s c pid (perm.mem_iff.mp member) initial i).mp act
    have bd:=address_bound s _ live
    rw [Bridge.o_offset] at eq
    have hoff : off<s.size := by rw [eq]; exact bd
    exact (outside.1 (0:Fin 1) (⟨off,hoff⟩,()) trivial).resolve_left (fun e=>e h) rfl
  have peer:=same_schedule (model r plans) s c rr initial
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lp a af,frame rr rp b bf⟩
  · rw [ls]; exact schedule_safe r plans s c l (fun pid m=>lp.mem_iff.mp m) bounds ha hb ho initial
  · rw [rs]; exact (peer.2 bounds).mp (schedule_safe r plans s c rr (fun pid m=>rp.mem_iff.mp m) bounds ha hb ho initial)
  · rw [ls]; exact ar
  · rw [rs,←peer.1]; exact br
  · intro o j _
    have eo : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    let x:=Interface.outputCell s j.1
    have valid:=Interface.output_valid s j.1
    obtain ⟨pid,hp,lane,hl,eq⟩:=source_grid_covers s c x valid.1
    have lm:=List.mem_product.mp hl
    let i : TileIndex [c.tm,c.tn]:=(⟨lane.1,List.mem_range.mp lm.1⟩,⟨lane.2,List.mem_range.mp lm.2⟩,())
    have laneEq : Bridge.laneOf i=lane := rfl
    have active_i : active (parameters s c) (Bridge.start s c pid initial) i := by
      apply (Bridge.active_exact s c pid hp initial i).mpr
      rw [laneEq,eq]
      exact valid.1
    have offset_i : oOffset (parameters s c) (Bridge.start s c pid initial) i=j.1.val := by
      have batch_eq : pid.2.2=x.batch := congrArg BmmOptimized.Cell.batch eq
      rw [Bridge.o_offset,laneEq,eq,batch_eq]
      exact valid.2
    have write : writeSet s c initial pid "O" j.1.val := ⟨rfl,i,active_i,offset_i.symm⟩
    change mapCell id (a.mem "O" j.1.val)=mapCell id (b.mem "O" j.1.val)
    rw [aw pid (lp.mem_iff.mpr hp) "O" _ write,bw pid (rp.mem_iff.mpr hp) "O" _ write]

#axiomsClean accumulator_reads
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
