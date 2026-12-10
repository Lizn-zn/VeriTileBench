import bench.tritonbench_g.batched_vecmat_mult.Proofs.RoundedWitness
import bench.tritonbench_g.batched_vecmat_mult.Proofs.RoundedSafety
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleWrites

namespace VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BatchedVecmatMult
open SourceGraph (gridM gridN gridCount coordinate_bounds tiled_coordinate_lt output_address_unique)
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private def program (p : Parameters) (pid : Nat) : LaunchProgram where
  clearRegisters:=Bool.true
  pids:=fun ax=>if ax=0 then pid % gridM p else if ax=1 then pid/gridM p else 0
  numPids:=some (fun ax=>if ax=0 then gridM p else if ax=1 then gridN p else 1)
private def inv (r : Rounding) (plans : Plans) (v : Bool) (p : Parameters) (pid : Nat) : Invocation Ext :=
  (program p pid).on (sourceFor v p) (model r plans)
private def start (p : Parameters) (pid : Nat) (s : State Ext) : State Ext :=
  { s with
    regs := fun _ _ _ => none
    pids := (program p pid).pids
    numPids := fun ax => if ax=0 then gridM p else if ax=1 then gridN p else 1 }
private theorem serial (p : Parameters) (v : Bool) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [launch (sourceFor v p) p] xs) :
    ∃ ids : List Nat,ids.Perm (List.range (gridCount p)) ∧ xs=ids.map (fun pid=>(sourceFor v p,program p pid)) := by
  apply serialization_mapped (sourceFor v p) (List.range (gridCount p)) (program p)
    (fun g=>g.pids 0+gridM p*g.pids 1) (fun k=>Nat.mod_add_div k (gridM p))
  exact h

private theorem owner (p : Parameters) (initial current : State Ext) (k l : Nat)
    (hk : k<gridCount p) (hl : l<gridCount p) (i j : TileIndex [p.BM,p.BN])
    (eq : outputOffset p (start p k initial) i=outputOffset p (start p l current) j) : k=l ∧ i=j := by
  obtain ⟨hkm,hkn⟩:=coordinate_bounds p k hk
  obtain ⟨hlm,hln⟩:=coordinate_bounds p l hl
  have parsed : ((k%gridM p)*p.BM+i.1.val)*p.N+((k/gridM p)*p.BN+i.2.1.val)=
      ((l%gridM p)*p.BM+j.1.val)*p.N+((l/gridM p)*p.BN+j.2.1.val) := eq
  obtain ⟨hm,hn,hi,hj⟩:=output_address_unique p
    ⟨k%gridM p,hkm⟩ ⟨l%gridM p,hlm⟩ ⟨k/gridM p,hkn⟩ ⟨l/gridM p,hln⟩ i.1 j.1 i.2.1 j.2.1 parsed
  have recon:=Nat.mod_add_div k (gridM p)
  have eqmod : k%gridM p=l%gridM p := congrArg Fin.val hm
  have eqdiv : k/gridM p=l/gridM p := congrArg Fin.val hn
  rw [eqmod,eqdiv] at recon
  exact ⟨recon.symm.trans (Nat.mod_add_div l (gridM p)),Prod.ext hi (Prod.ext hj (Subsingleton.elim _ _))⟩

private def ReadEq (p : Parameters) (initial current : State Ext) : Prop :=
  (∀ o,current.mem p.A o=initial.mem p.A o) ∧ (∀ o,current.mem p.B o=initial.mem p.B o)

theorem value_reads (r : Rounding) (plans : Plans) (p : Parameters) (pid : Nat)
    (initial current : State Ext) (read : ReadEq p initial current) (i : TileIndex [p.BM,p.BN]) :
    resultValue r plans p (start p pid current) i=resultValue r plans p (start p pid initial) i := by
  have block (c : Nat) : blockSum r plans p (start p pid current) c i=blockSum r plans p (start p pid initial) c i := by
    unfold blockSum
    simp only [aOffset,bOffset,row,col,start,read.1,read.2]
  have acc (c : Nat) : accum r plans p (start p pid current) c i=accum r plans p (start p pid initial) c i := by
    induction c with
    | zero=>rfl
    | succ c ih=>simp only [accum,ih,block]
  unfold resultValue
  rw [acc]

private def writeSet (p : Parameters) (initial : State Ext) (pid : Nat) (reg : RegionName) (off : Nat) : Prop :=
  reg=p.output ∧ ∃ i : TileIndex [p.BM,p.BN],off=outputOffset p (start p pid initial) i
private def writeValue (r : Rounding) (plans : Plans) (p : Parameters) (initial : State Ext)
    (pid : Nat) (reg : RegionName) (off : Nat) : Cell Ext := by
  classical
  exact if w : writeSet p initial pid reg off then .mk .fp32
    (resultValue r plans p (start p pid initial) (Classical.choose w.2))
    else .mk .fp32 (.fin 0)
private theorem write_value (r : Rounding) (plans : Plans) (p : Parameters) (initial : State Ext)
    (pid : Nat) (hp : pid<gridCount p) (i : TileIndex [p.BM,p.BN]) :
    writeValue r plans p initial pid p.output (outputOffset p (start p pid initial) i)=
      .mk .fp32 (resultValue r plans p (start p pid initial) i) := by
  have h : writeSet p initial pid p.output (outputOffset p (start p pid initial) i) := ⟨rfl,i,rfl⟩
  unfold writeValue
  rw [dif_pos h]
  have hc:=Classical.choose_spec h.2
  have eq:=(owner p initial initial pid pid hp hp i _ hc).2
  exact congrArg (fun j=>Cell.mk .fp32 (resultValue r plans p (start p pid initial) j)) eq.symm

private theorem local_exec (r : Rounding) (plans : Plans) (v : Bool) (p : Parameters)
    (separate : SourceGraph.InputsSeparate p) (initial : State Ext) (pid : Nat) (hp : pid<gridCount p)
    (current : State Ext) (read : ReadEq p initial current) :
    ∃ final,(inv r plans v p pid).run current=some final ∧ ReadEq p initial final ∧
      (∀ reg off,writeSet p initial pid reg off→final.mem reg off=writeValue r plans p initial pid reg off) ∧
      (∀ reg off,¬writeSet p initial pid reg off→final.mem reg off=current.mem reg off) := by
  let st:=start p pid current
  obtain ⟨final,ran,mem,frame⟩:=complete_correct r plans v p st
  have local_frame (reg : RegionName) (off : Nat) (outside : ¬writeSet p initial pid reg off) :
      final.mem reg off=current.mem reg off := by
    apply frame
    by_cases eq : reg=p.output
    · right
      intro i same
      exact outside ⟨eq,i,same⟩
    · exact .inl eq
  refine ⟨final,ran,⟨fun off=>(frame p.A off (.inl separate.1)).trans (read.1 off),
    fun off=>(frame p.B off (.inl separate.2)).trans (read.2 off)⟩,?_,local_frame⟩
  rintro reg off ⟨eq,i,hoff⟩
  subst reg
  rw [hoff,write_value r plans p initial pid hp i,mem]
  unfold expectedMemory
  rw [←fold_write_memory p st st (resultValue r plans p st)]
  have h : Function.Injective (outputOffset p st) := fun a b e=>(owner p current current pid pid hp hp a b e).2
  have cell := State.scatter_readback p.output (outputOffset p st)
    (fun i=>Cell.mk .fp32 (resultValue r plans p st i)) st i h
  refine cell.trans ?_
  exact congrArg (Cell.mk .fp32) (value_reads r plans p pid initial current read i)

private theorem ordered_run (r : Rounding) (plans : Plans) (v : Bool) (p : Parameters)
    (separate : SourceGraph.InputsSeparate p) (ids : List Nat) (perm : ids.Perm (List.range (gridCount p)))
    (initial : State Ext) :
    ∃ final,runSchedule (ids.map (inv r plans v p)) initial=some final ∧ ReadEq p initial final ∧
      (∀ pid∈ids,∀ reg off,writeSet p initial pid reg off→final.mem reg off=writeValue r plans p initial pid reg off) ∧
      (∀ reg off,(∀ pid∈ids,¬writeSet p initial pid reg off)→final.mem reg off=initial.mem reg off) := by
  apply schedule_writes (job:=inv r plans v p) (valid:=fun pid=>pid<gridCount p)
    (reads:=ReadEq p initial) (writes:=writeSet p initial) (value:=writeValue r plans p initial)
    ?_ (local_exec r plans v p separate initial) ids (fun pid h=>List.mem_range.mp (perm.mem_iff.mp h)) initial
    ⟨fun _=>rfl,fun _=>rfl⟩
  intro k l hk hl reg o w1 w2
  obtain ⟨_,i,ei⟩:=w1
  obtain ⟨_,j,ej⟩:=w2
  have eq:=(owner p initial initial k l hk hl i j (ei.symm.trans ej)).1
  subst l
  rfl

private theorem one_safe (r : Rounding) (plans : Plans) (v : Bool) (p : Parameters)
    (bounds : RegionName→Nat) (windows : IOSafety.Windows p bounds) (pid : Nat)
    (valid : pid<gridCount p) (s : State Ext) : (inv r plans v p pid).Safe bounds s := by
  obtain ⟨hm,hn⟩:=coordinate_bounds p pid valid
  have row (i : Fin p.BM) := tiled_coordinate_lt p.M p.BM ⟨_,hm⟩ i
  have col (j : Fin p.BN) := tiled_coordinate_lt p.N p.BN ⟨_,hn⟩ j
  apply source_safe r plans v p bounds
  · intro c hc i k
    exact windows.1 ⟨_,row i⟩ ⟨_,tiled_coordinate_lt p.K p.BK ⟨c,hc⟩ k⟩
  · intro c hc i j k
    exact windows.2.1 ⟨_,row i⟩ ⟨_,col j⟩ ⟨_,tiled_coordinate_lt p.K p.BK ⟨c,hc⟩ k⟩
  · intro i
    exact windows.2.2 ⟨_,row i.1⟩ ⟨_,col i.2.1⟩
private theorem schedule_safe (r : Rounding) (plans : Plans) (v : Bool) (p : Parameters)
    (bounds : RegionName→Nat) (windows : IOSafety.Windows p bounds) (ids : List Nat)
    (legal : ∀ pid∈ids,pid<gridCount p) (initial : State Ext) :
    ScheduleSafe bounds (ids.map (inv r plans v p)) initial := by
  induction ids generalizing initial with
  | nil=>trivial
  | cons pid ids ih=>exact ⟨one_safe r plans v p bounds windows pid (legal pid (by simp)) initial,
      fun t _=>ih (fun q hq=>legal q (by simp [hq])) t⟩

specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_equivalent R (p:=original p) (q:=candidate p) rfl
  intro r ok plans vals adm std bounds bounded initial cells xs hx ys hy
  obtain ⟨l,lp,le⟩:=serial p Bool.false xs hx
  obtain ⟨rr,rp,re⟩:=serial p Bool.true ys hy
  have ls : runs xs r plans=l.map (inv r plans Bool.false p) := by
    rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rs : runs ys r plans=rr.map (inv r plans Bool.true p) := by
    rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,inv]
  obtain ⟨a,ar,_,aw,af⟩:=ordered_run r plans Bool.false p adm l lp initial
  obtain ⟨b,br,_,bw,bf⟩:=ordered_run r plans Bool.true p adm rr rp initial
  have windows : IOSafety.Windows p bounds := by
    exact ⟨fun m k=>bounded.2.1 (0:Fin 2) (m,k,()) trivial,
      fun m n k=>bounded.2.1 (1:Fin 2) (m,n,k,()) trivial,
      fun m n=>bounded.2.2.1 (0:Fin 1) (m,n,()) trivial⟩
  have frame (ids : List Nat) (perm : ids.Perm (List.range (gridCount p))) (t : State Ext)
    (f : ∀ reg off,(∀ pid∈ids,¬writeSet p initial pid reg off)→t.mem reg off=initial.mem reg off) :
      (IO.FP.io p).Frame vals initial t := by
    intro reg off outside
    apply f
    intro pid member claim
    obtain ⟨regEq,i,eq⟩:=claim
    obtain ⟨hm,hn⟩:=coordinate_bounds p pid (List.mem_range.mp (perm.mem_iff.mp member))
    let row : Fin p.M:=⟨_,tiled_coordinate_lt p.M p.BM ⟨_,hm⟩ i.1⟩
    let col : Fin p.N:=⟨_,tiled_coordinate_lt p.N p.BN ⟨_,hn⟩ i.2.1⟩
    exact (outside.1 (0:Fin 1) (row,col,()) trivial).resolve_left (fun h=>h regEq) eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lp a af,frame rr rp b bf⟩
  · rw [ls]; exact schedule_safe r plans Bool.false p bounds windows l (fun pid m=>List.mem_range.mp (lp.mem_iff.mp m)) initial
  · rw [rs]; exact schedule_safe r plans Bool.true p bounds windows rr (fun pid m=>List.mem_range.mp (rp.mem_iff.mp m)) initial
  · rw [ls]; exact ar
  · rw [rs]; exact br
  · intro o j active
    have eo : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    let off:=j.1.val*p.N+j.2.1.val
    change mapCell id (a.mem p.output off)=mapCell id (b.mem p.output off)
    by_cases live : ∃ pid∈List.range (gridCount p),writeSet p initial pid p.output off
    · obtain ⟨pid,hp,w⟩:=live
      rw [aw pid (lp.mem_iff.mpr hp) p.output off w,bw pid (rp.mem_iff.mpr hp) p.output off w]
    · rw [af p.output off (fun pid m w=>live ⟨pid,lp.mem_iff.mp m,w⟩),
        bf p.output off (fun pid m w=>live ⟨pid,rp.mem_iff.mp m,w⟩)]

#axiomsClean value_reads
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
