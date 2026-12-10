import bench.tritonbench_g.rmsnorm_fused.Proofs.RoundedLoops
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.RmsnormFused.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private def program (shape : Shape) (eps : Ext) (pid : Nat) : LaunchProgram :=
  programOf (Interface.invocation Exact.back shape eps pid) (Interface.invocation Exact.back shape eps pid).arguments

private theorem serialized (shape : Shape) (eps : Ext) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs shape eps)] order) :
    ∃ ids : List Nat, ids.Perm shape.grid ∧ order=ids.map (fun i=>(k,program shape eps i)) := by
  exact serialization_mapped k shape.grid (program shape eps) (fun g=>g.pids 0)
    (fun i=>by simp [program,programOf,Interface.invocation]) order
    (by simpa [KernelLaunch.ofInvocations,jobs,program,List.map_map] using h)

private def cand (M : Algebra Ext) (shape : Shape) (eps : Ext) (row : Nat) : Invocation Ext :=
  {Interface.invocation M shape eps row with kernel := rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" shape.width shape.block}

private theorem address_lt (shape : Shape) (row k : Nat) (hr : row < shape.rows) (hk : k < shape.width) :
    row*shape.width+k < shape.rows*shape.width := by
  calc
    row*shape.width+k < row*shape.width+shape.width := Nat.add_lt_add_left hk _
    _ = (row+1)*shape.width := by rw [Nat.add_mul]; simp
    _ ≤ shape.rows*shape.width := Nat.mul_le_mul_right _ (by omega)

private def writes (shape : Shape) (row : Nat) (r : RegionName) (o : Nat) :=
  shape.block≠0 ∧ r="Y" ∧ ∃ k < shape.width,o=row*shape.width+k

private def cell (M : Algebra Ext) (shape : Shape) (eps : Ext) (ref : State Ext) (row : Nat)
    (_r : RegionName) (o : Nat) : Cell Ext :=
  Cell.mk .real (General.OutVal M ref row shape.width
    (General.stdValue M ref row shape.width shape.block eps) (o-row*shape.width))

private theorem same_writes (M : Algebra Ext) (shape : Shape) (eps : Ext) (ref : State Ext) :
    ∀ a b, a < shape.rows → b < shape.rows → ∀ r o,writes shape a r o→writes shape b r o→
       cell M shape eps ref a r o=cell M shape eps ref b r o := by
  intro a b ha hb r o h1 h2
  obtain ⟨_,_,i,hi,ei⟩ := h1
  obtain ⟨_,_,j,hj,ej⟩ := h2
  have pos : 0 < shape.width := by omega
  have da : o/shape.width=a := by rw [ei,Nat.add_comm,Nat.add_mul_div_right _ _ pos,Nat.div_eq_of_lt hi,Nat.zero_add]
  have db : o/shape.width=b := by rw [ej,Nat.add_comm,Nat.add_mul_div_right _ _ pos,Nat.div_eq_of_lt hj,Nat.zero_add]
  have eq : a=b := da.symm.trans db
  rw [eq]

private theorem invocation_result (M : Algebra Ext) (shape : Shape) (eps : Ext) (ref s : State Ext)
    (read : General.Reads ref s) (bounds : RegionName→Nat) (row : Nat) (hr : row < shape.rows)
    (hx : ∀ i < shape.rows*shape.width,i < bounds "X") (hw : ∀ k < shape.width,k < bounds "W")
    (hy : ∀ i < shape.rows*shape.width,i < bounds "Y") :
    (Interface.invocation M shape eps row).Safe bounds s ∧
      ∃ t,(Interface.invocation M shape eps row).run s=some t ∧ General.Reads ref t ∧
        (∀ r o,writes shape row r o→t.mem r o=cell M shape eps ref row r o) ∧
        (∀ r o,¬writes shape row r o→t.mem r o=s.mem r o) := by
  let current := (Interface.invocation M shape eps row).initial s
  have p : current.pids 0=row := rfl
  have bind : current.regs .real [] "eps"=some (fun _=>eps) := by
    simp [current,Interface.invocation,Invocation.initial,bindRegisters,State.setReg]
  have localReads : General.Reads ref current := read
  have hX (k : Nat) (hk : k < shape.width) : current.pids 0*shape.width+k < bounds "X" :=
    hx _ (by rw [p];exact address_lt shape row k hr hk)
  have hY (k : Nat) (hk : k < shape.width) : current.pids 0*shape.width+k < bounds "Y" :=
    hy _ (by rw [p];exact address_lt shape row k hr hk)
  obtain ⟨safe,t,ran,reads,written,frame⟩ :=
    General.complete M ref current shape.width shape.block eps localReads bind bounds hX hw hY
  refine ⟨safe,t,ran,reads,?_,?_⟩
  · intro r o h
    obtain ⟨hb,hr,k,hk,e⟩ := h
    subst r
    rw [p] at written
    rw [e,written k hb hk]
    simp [cell]
  · intro r o h
    have outside : r≠"Y" ∨ shape.block=0 ∨ ∀ k < shape.width,o≠current.pids 0*shape.width+k := by
      by_cases hr : r="Y"
      · right; by_cases hb : shape.block=0
        · exact .inl hb
        · right; intro k hk e; exact h ⟨hb,hr,k,hk,by simpa [p] using e⟩
      · exact .inl hr
    exact frame r o outside

private theorem local_safe (M : Algebra Ext) (shape : Shape) (eps : Ext) (bounds : RegionName→Nat)
    (hx : ∀ i < shape.rows*shape.width,i < bounds "X") (hw : ∀ k < shape.width,k < bounds "W")
    (hy : ∀ i < shape.rows*shape.width,i < bounds "Y") (rows : List Nat)
    (valid : ∀ i∈rows,i < shape.rows) (s : State Ext) :
    ScheduleSafe bounds (rows.map (Interface.invocation M shape eps)) s := by
  induction rows generalizing s with
  | nil => trivial
  | cons r rs ih =>
    refine ⟨?_,fun t _ => ih (fun i hi=>valid i (by simp [hi])) t⟩
    exact (invocation_result M shape eps s s ⟨fun _=>rfl,fun _=>rfl,rfl⟩ bounds r (valid r (by simp)) hx hw hy).1

specification equivalence (shape : Shape) (eps : Ext) (R : Rules) : original shape eps ≡[R] candidate shape eps := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original shape eps) (candidate shape eps) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized shape eps (General.source shape.width shape.block) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized shape eps (rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" shape.width shape.block) (ys vals) (hys vals)
  let job := Interface.invocation M shape eps
  let jobR := cand M shape eps
  have ls : runsOn (xs vals) M=l.map job := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,program,programOf,LaunchProgram.on,Interface.invocation,job,General.source]
  have rs : runsOn (ys vals) M=r.map jobR := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,program,programOf,LaunchProgram.on,Interface.invocation,jobR,cand]
  have hx : ∀ i,i < shape.rows*shape.width → i < bounds "X" := fun i hi => bounded.2.1 (0 : Fin 2) (⟨i,hi⟩,()) trivial
  have hw : ∀ i,i < shape.width → i < bounds "W" := fun i hi => bounded.2.1 (1 : Fin 2) (⟨i,hi⟩,()) trivial
  have hy : ∀ i,i < shape.rows*shape.width → i < bounds "Y" := fun i hi => bounded.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  have valid (ids : List Nat) (p : ids.Perm shape.grid) : ∀ i∈ids,i < shape.rows :=
    fun i h=>List.mem_range.mp (p.subset h)
  have result (ids : List Nat) (p : ids.Perm shape.grid) :=
    schedule_writes job (fun i=>i < shape.rows) (General.Reads initial)
      (writes shape) (cell M shape eps initial) (same_writes M shape eps initial)
      (fun i hi s rd=>(invocation_result M shape eps initial s rd bounds i hi hx hw hy).2)
      ids (valid ids p) initial ⟨fun _=>rfl,fun _=>rfl,rfl⟩
  obtain ⟨a,ha,_,wa,fa⟩ := result l lp
  obtain ⟨b,hb,_,wb,fb⟩ := result r rp
  have cr (i : Nat) (s : State Ext) : (jobR i).run s=(job i).run s :=
    (General.candidate_congr M shape.width shape.block bounds ((job i).initial s)).1
  have cs (i : Nat) (s : State Ext) (bnd : RegionName→Nat) : (jobR i).Safe bnd s ↔ (job i).Safe bnd s :=
    (General.candidate_congr M shape.width shape.block bnd ((job i).initial s)).2
  have congr := schedule_congruence jobR job cr cs r initial
  have frame (ids : List Nat) (t : State Ext)
      (h : ∀ region offset,(∀ i∈ids,¬writes shape i region offset)→t.mem region offset=initial.mem region offset)
      (leg : ∀ i∈ids,i < shape.rows) : (IO.FP.io shape).Frame vals initial t := by
    intro reg off outside
    apply h
    intro row hr wr
    obtain ⟨_,eq,k,hk,e⟩:=wr
    let j : TileIndex [shape.rows*shape.width] := (⟨row*shape.width+k,address_lt shape row k (leg row hr) hk⟩,())
    exact (outside.1 (0:Fin 1) j trivial).elim (fun h=>h eq) (fun h=>h e)
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l a fa (valid l lp),frame r b fb (valid r rp)⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact local_safe M shape eps bounds hx hw hy l (valid l lp) initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (congr.2 bounds).mpr (local_safe M shape eps bounds hx hw hy r (valid r rp) initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,congr.1]; exact hb
  · intro o j active; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem "Y" j.1.val)=mapCell id (b.mem "Y" j.1.val)
    by_cases hB : shape.block=0
    · rw [fa "Y" j.1.val (fun i hi w=>w.1 hB),fb "Y" j.1.val (fun i hi w=>w.1 hB)]
    · have pos : 0 < shape.width := by
        by_contra h; have eq : shape.width=0 := by omega
        have hj := j.1.isLt; simp [eq] at hj
      let row := j.1.val/shape.width
      let k := j.1.val%shape.width
      have hr : row < shape.rows := (Nat.div_lt_iff_lt_mul pos).mpr j.1.isLt
      have hk : k < shape.width := Nat.mod_lt _ pos
      have eq : j.1.val=row*shape.width+k := by simpa [row,k,Nat.mul_comm] using (Nat.div_add_mod j.1.val shape.width).symm
      have wl : row∈l := lp.mem_iff.mpr (List.mem_range.mpr hr)
      have wr : row∈r := rp.mem_iff.mpr (List.mem_range.mpr hr)
      have w : writes shape row "Y" j.1.val := ⟨hB,rfl,k,hk,eq⟩
      rw [wa row wl "Y" _ w,wb row wr "Y" _ w]

private def testShape : Shape := ⟨[1],1,1⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io testShape).Inputs,
      IO.FP.admissible testShape vals ∧ StandardInputs (IO.FP.io testShape) vals ∧
      ∃ bounds s,(IO.FP.io testShape).InBounds bounds vals ∧
        (IO.FP.io testShape).InputCells vals s := by
  let io := IO.FP.io testShape
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>Ext.fin 0
    | ⟨1,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun _ _=>Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i
      all_goals change Fin 1 × PUnit at j
      all_goals have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j
      have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.RmsnormFused.RoundedFP
