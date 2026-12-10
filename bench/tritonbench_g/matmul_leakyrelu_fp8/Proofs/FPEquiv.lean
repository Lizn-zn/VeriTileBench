import bench.tritonbench_g.matmul_leakyrelu_fp8.Proofs.RoundedBackend
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleWrites
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.RoundedFP
open VeriTile Triton FP.Structural RoundedExt MatmulLeakyreluFp8 MatmulLeakyreluFp8.Checked Execution
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 40000

private def program (pid : Nat) : LaunchProgram :=
  {pids:=fun _=>pid,setPids:=fun ax=>decide (ax=0)}

private theorem serialized (k : ComputeKernel) (g : KernelBuffers.Geometry)
    (order : List (ComputeKernel × LaunchProgram)) (h : Serialization [launch k g] order) :
    ∃ ids : List Nat,ids.Perm (Source.tiles g.problem) ∧ order=ids.map (fun i=>(k,program i)) :=
  serialization_mapped k (Source.tiles g.problem) program (fun p=>p.pids 0) (fun _=>rfl) order h

private def placed (s : State Ext) (pid : Nat) : State Ext := {s with pids:=fun _=>pid}
private def Reads (ref s : State Ext) : Prop :=
  (∀ o,s.mem "A" o=ref.mem "A" o) ∧ ∀ o,s.mem "B" o=ref.mem "B" o

private theorem value_congr (M : Algebra Ext) (p : Problem) (b : Buffers) (s t : State Ext)
    (h : Reads t s) (pid : s.pids 0=t.pids 0) :
    outputValue M (Actual.dot M) p b s=outputValue M (Actual.dot M) p b t := by
  have a : ∀ k,aValue M p b s k=aValue M p b t k := by
    intro k; funext i; simp [aValue,aOffset,row,pidM,firstM,groupSize,pid,h.1]
  have bb : ∀ k,bValue M p b s k=bValue M p b t k := by
    intro k; funext i; simp [bValue,bOffset,col,pidN,firstM,groupSize,pid,h.2]
  have upd : update M (Actual.dot M) p b s=update M (Actual.dot M) p b t := by
    funext k acc; rw [update,update,a,bb]
  funext j; simp [outputValue,accumulation,upd]

private theorem active_congr (p : Problem) (s t : State Ext) (pid : s.pids 0=t.pids 0) (i : CIndex) :
    active p s i ↔ active p t i := by simp [active,row,col,pidM,pidN,firstM,groupSize,pid]
private theorem offset_congr (p : Problem) (b : Buffers) (s t : State Ext)
    (pid : s.pids 0=t.pids 0) (i : CIndex) :
    cOffset p b s i=cOffset p b t i := by simp [cOffset,row,col,pidM,pidN,firstM,groupSize,pid]

private def writes (p : Problem) (b : Buffers) (ref : State Ext) (pid : Nat) (r : RegionName) (o : Nat) : Prop :=
  r="C" ∧ ∃ i : CIndex,active p (placed ref pid) i ∧ o=cOffset p b (placed ref pid) i

private def cell (M : Algebra Ext) (p : Problem) (b : Buffers) (ref : State Ext) (pid : Nat)
    (r : RegionName) (o : Nat) : Cell Ext := by
  classical
  exact if h : writes p b ref pid r o then
    .mk .fp16 (outputValue M (Actual.dot M) p b (placed ref pid) (Classical.choose h.2))
    else Cell.mk .fp16 (.fin 0)

private theorem consistent (M : Algebra Ext) (p : Problem) (b : Buffers) (L : Layout p b) (ref : State Ext) :
    ∀ i j,i < p.tiles → j < p.tiles → ∀ r o,writes p b ref i r o → writes p b ref j r o →
      cell M p b ref i r o=cell M p b ref j r o := by
  intro i j hi hj r o wi wj
  obtain ⟨_,a,ha,ea⟩ := wi
  obtain ⟨_,c,hc,ec⟩ := wj
  have ai := (Execution.active_eq p (placed ref i) a hi).mp ha
  have aj := (Execution.active_eq p (placed ref j) c hj).mp hc
  have pos : 0 < p.M := by have hh := ai.1; omega
  have w1 : Source.writes p b i (b.C.storage,b.C.offset+o) := by
    refine ⟨(a.1,a.2.1),ai,?_⟩
    have eq := Execution.output_point p b (placed ref i) a hi ha
    change (b.C.storage,b.C.offset+cOffset p b (placed ref i) a)=Source.outputAddress p b i (a.1,a.2.1) at eq
    rw [←eq,ea]
  have w2 : Source.writes p b j (b.C.storage,b.C.offset+o) := by
    refine ⟨(c.1,c.2.1),aj,?_⟩
    have eq := Execution.output_point p b (placed ref j) c hj hc
    change (b.C.storage,b.C.offset+cOffset p b (placed ref j) c)=Source.outputAddress p b j (c.1,c.2.1) at eq
    rw [←eq,ec]
  have eq := Source.tile_writes_unique p b L pos i j hi hj _ w1 w2
  rw [eq]

private def job (M : Algebra Ext) (p : Problem) (b : Buffers) (pid : Nat) : Invocation Ext :=
  (program pid).on (source p b) M
private def cand (M : Algebra Ext) (p : Problem) (b : Buffers) (pid : Nat) : Invocation Ext :=
  (program pid).on (Pair.candidate p b) M

private theorem local_run (M : Algebra Ext) (good : Actual.Good M) (p : Problem) (b : Buffers) (L : Layout p b)
    (ref : State Ext) (pid : Nat) (valid : pid < p.tiles) (s : State Ext) (read : Reads ref s) :
    ∃ t,(job M p b pid).run s=some t ∧ Reads ref t ∧
      (∀ r o,writes p b ref pid r o → t.mem r o=cell M p b ref pid r o) ∧
      (∀ r o,¬writes p b ref pid r o → t.mem r o=s.mem r o) := by
  let current := (job M p b pid).initial s
  have hp : current.pids 0=pid := rfl
  have ht : current.pids 0 < p.tiles := valid
  obtain ⟨t,ran,_,post⟩ := programExecution M (Actual.dot M) p b current
    (Execution.active_injective p b L current ht)
  have readsNow : Reads (placed ref pid) current := read
  have value := value_congr M p b current (placed ref pid) readsNow hp
  have ac (i : CIndex) := active_congr p current (placed ref pid) hp i
  have off (i : CIndex) := offset_congr p b current (placed ref pid) hp i
  refine ⟨t,?_,?_,?_,?_⟩
  · change exec M (source p b) current=some t
    exact (Actual.whole M good p b current).1.symm.trans ran
  · exact ⟨fun o=>(post.2 "A" o (.inl (by decide))).trans (read.1 o),
     fun o=>(post.2 "B" o (.inl (by decide))).trans (read.2 o)⟩
  · intro r o hit
    unfold cell; rw [dif_pos hit]
    let i := Classical.choose hit.2
    have spec := Classical.choose_spec hit.2
    have rEq := hit.1
    subst r
    have hi : active p current i := (ac i).mpr spec.1
    have eo : o=cOffset p b current i := spec.2.trans (off i).symm
    calc
      t.mem "C" o = t.mem "C" (cOffset p b current i) := congrArg (t.mem "C") eo
      _ = Cell.mk .fp16 (outputValue M (Actual.dot M) p b current i) := post.1 i hi
      _ = _ := congrArg (Cell.mk .fp16) (congrFun value i)
  · intro r o miss
    apply post.2
    by_cases hr : r="C"
    · right; intro i hi h
      exact miss ⟨hr,i,(ac i).mp hi,h.trans (off i)⟩
    · exact .inl hr

private theorem schedule_safe (M : Algebra Ext) (good : Actual.Good M) (p : Problem) (b : Buffers)
    (bounds : RegionName→Nat) (W : SourceSafety.Windows p b bounds) (ids : List Nat)
    (legal : ∀ i∈ids,i < p.tiles) (s : State Ext) : ScheduleSafe bounds (ids.map (job M p b)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons pid rest ih =>
    refine ⟨?_,fun t _=>ih (fun i hi=>legal i (by simp [hi])) t⟩
    let current := (job M p b pid).initial s
    have hp : current.pids 0 < p.tiles := legal pid (by simp)
    exact ((Actual.whole M good p b current).2 bounds).mp
      (SourceSafety.kernel_safe M (Actual.dot M) p b bounds W current hp)

private theorem schedule_congr (M : Algebra Ext) (good : Actual.Good M) (p : Problem) (b : Buffers)
    (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (job M p b)) s=runSchedule (ids.map (cand M p b)) s ∧
    ∀ bounds,ScheduleSafe bounds (ids.map (job M p b)) s↔ScheduleSafe bounds (ids.map (cand M p b)) s :=
  RoundedExt.schedule_congruence (job M p b) (cand M p b)
    (fun i st=>(Actual.pair_congr M good p b ((job M p b i).initial st)).1)
    (fun i st bounds=>(Actual.pair_congr M good p b ((job M p b i).initial st)).2 bounds) ids s

specification equivalence (g : KernelBuffers.Geometry) (b : KernelBuffers.Buffers) (R : Rules) :
    original g b ≡[R] candidate g b := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original g b) (candidate g b) rfl Actual.Good Actual.good_rounded
  intro M good allowed xs ys hxs hys vals dom bounds bounded initial cells
  let p := g.problem
  let v := b.views g
  have L : Layout p v := dom.1
  obtain ⟨l,lp,le⟩:=serialized (source p v) g (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩:=serialized (Pair.candidate p v) g (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (job M p v) := by rw [le]; simp [runsOn,List.map_map,Function.comp_def,job]
  have rs : runsOn (ys vals) M=r.map (cand M p v) := by rw [re]; simp [runsOn,List.map_map,Function.comp_def,cand]
  have W : SourceSafety.Windows p v bounds :=
    ⟨fun i hi k hk=>bounded.2.1 (0:Fin 2) (⟨i,hi⟩,⟨k,hk⟩,()) trivial,
     fun k hk j hj=>bounded.2.1 (1:Fin 2) (⟨k,hk⟩,⟨j,hj⟩,()) trivial,
     fun i hi j hj=>bounded.2.2.1 (0:Fin 1) (⟨i,hi⟩,⟨j,hj⟩,()) trivial⟩
  have legal (ids : List Nat) (perm : ids.Perm (Source.tiles p)) : ∀ i∈ids,i < p.tiles :=
    fun i hi=> (Source.tiles_exact p i).mp (perm.subset hi)
  have complete (ids : List Nat) (perm : ids.Perm (Source.tiles p)) :=
    schedule_writes (job M p v) (fun i=>i < p.tiles) (Reads initial)
      (writes p v initial) (cell M p v initial) (consistent M p v L initial)
      (local_run M good p v L initial) ids (legal ids perm) initial ⟨fun _=>rfl,fun _=>rfl⟩
  obtain ⟨a,ar,_,aw,af⟩:=complete l lp
  obtain ⟨z,zr,_,zw,zf⟩:=complete r rp
  have cg := schedule_congr M good p v r initial
  have frame (ids : List Nat) (perm : ids.Perm (Source.tiles p)) (t : State Ext)
      (h : ∀ r o,(∀ i∈ids,¬writes p v initial i r o)→t.mem r o=initial.mem r o) :
    (IO.FP.io g b).Frame vals initial t := by
    intro reg off outside
    apply h
    intro pid member hit
    obtain ⟨regEq,i,act,eq⟩:=hit
    have ht : (placed initial pid).pids 0 < p.tiles := legal ids perm pid member
    have ha := (Execution.active_eq p (placed initial pid) i ht).mp act
    have addr := Execution.cOffset_eq p v (placed initial pid) i ht act
    let j : TileIndex [g.M,g.N] := (⟨p.row pid i.1.val,ha.1⟩,⟨p.column pid i.2.1.val,ha.2⟩,())
    have mis := outside.1 (0:Fin 1) j trivial
    exact mis.elim (fun h=>h regEq) (fun h=>h (eq.trans addr))
  refine ⟨?_,?_,a,z,?_,?_,?_,frame l lp a af,frame r rp z zf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact schedule_safe M good p v bounds W l (legal l lp) initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (cg.2 bounds).mp (schedule_safe M good p v bounds W r (legal r rp) initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ar
  · change runSchedule (runsOn (ys vals) M) initial=some z
    rw [rs,←cg.1]; exact zr
  · intro o j live; change Fin 1 at o; fin_cases o
    let offset := j.1.val*b.C.rowStride+j.2.1.val*b.C.columnStride
    change mapCell id (a.mem "C" offset)=mapCell id (z.mem "C" offset)
    obtain ⟨pid,hp,lane,ha,hr,hc⟩:=Source.output_covered p j.1.val j.2.1.val j.1.isLt j.2.1.isLt
    let i : CIndex := (lane.1,lane.2,())
    have ht : (placed initial pid).pids 0 < p.tiles := (Source.tiles_exact p pid).mp hp
    have act : active p (placed initial pid) i := (Execution.active_eq p (placed initial pid) i ht).mpr ha
    have off : offset=cOffset p v (placed initial pid) i := by
      rw [Execution.cOffset_eq p v (placed initial pid) i ht act]
      change offset = p.row pid lane.1.val*b.C.rowStride+p.column pid lane.2.val*b.C.columnStride
      rw [hr,hc]
    have hit : writes p v initial pid "C" offset := ⟨rfl,i,act,off⟩
    rw [aw pid (lp.mem_iff.mpr hp) _ _ hit,zw pid (rp.mem_iff.mpr hp) _ _ hit]

private def testGeometry : KernelBuffers.Geometry := ⟨1,1,1,Bool.true⟩
private def testBuffers : KernelBuffers.Buffers :=
  ⟨⟨0,0,1,1,4,0,0⟩,⟨1,0,1,1,4,0,0⟩,⟨2,0,1,1,2,0,0⟩⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io testGeometry testBuffers).Inputs,
      IO.FP.admissible testGeometry testBuffers vals ∧
      StandardInputs (IO.FP.io testGeometry testBuffers) vals ∧
      ∃ bounds s,(IO.FP.io testGeometry testBuffers).InBounds bounds vals ∧
        (IO.FP.io testGeometry testBuffers).InputCells vals s := by
  let io := IO.FP.io testGeometry testBuffers
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>Ext.fin 0
    | ⟨1,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem := fun _ _=>Cell.mk .real (.fin 0)
     regs := fun _ _ _=>none
     pids := fun _=>0
     numPids := fun _=>1
     undef := fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · change KernelBuffers.Layout testGeometry testBuffers
    constructor <;> try decide
    all_goals constructor <;> decide
  · intro i j active; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i
      all_goals change Fin 1 × Fin 1 × PUnit at j
      all_goals have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j
      have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.RoundedFP
