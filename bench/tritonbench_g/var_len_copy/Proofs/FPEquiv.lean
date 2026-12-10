import bench.tritonbench_g.var_len_copy.FPEquiv
import bench.tritonbench_g.var_len_copy.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.VarLenCopy.Actual
open VeriTile Triton FP.Structural KernelFP
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 20000
variable {α : Type} [Inhabited α]

theorem prefix_safe (M : Algebra α) (bounds : RegionName→Nat) (s : State α)
    (hl : s.pids 0 < bounds "length") (ho : s.pids 0 < bounds "old") (hn : s.pids 0 < bounds "new") :
    Safety.traceSafeList M bounds (prefixBody ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ "source" "output" 256) s := by
  simp [prefixBody,Source.kernel,Source.var_len_copy_kernel_triton_repairedKernel,Source.var_len_copy_kernel_triton_commutedKernel,
    ComputeKernel.surfaceBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,
    Safety.addressSafe_unfold,Safety.maskActive_unfold,FP.Structural.step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Region.cast,Option.bind,hl,ho,hn]

theorem body_safe (M : Algebra α) (v : Bool) (B : Nat) (bounds : RegionName→Nat)
    (s : State α) (length oldStart newStart current : Int) (ready : Ready B length oldStart newStart s)
    (src : ∀ j : Fin B,current+(j.val:Int)<length → (oldStart+current+j.val).toNat < bounds "source")
    (dst : ∀ j : Fin B,current+(j.val:Int)<length → (newStart+current+j.val).toNat < bounds "output") :
    Safety.traceSafeList M bounds (body v ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ "source" "output" B)
      (s.setReg "i" .int [] (fun _=>current)) := by
  cases v
  all_goals
    simp [body,Source.kernel,Source.var_len_copy_kernel_triton_repairedKernel,Source.var_len_copy_kernel_triton_commutedKernel,
      ComputeKernel.surfaceBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
      Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,
      Safety.addressSafe_unfold,Safety.maskActive_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      ready.lengthReg,ready.oldReg,ready.newReg,ready.oldOffset,ready.newOffset,State.setReg,
      numeric,numericLt,bop,Region.cast,Option.bind,ComputeDType.eraseDType,store,Broadcast.leftIndex,Broadcast.rightIndex]
  · exact ⟨src,dst⟩
  · refine ⟨?_,dst⟩
    intro j active
    simpa only [Int.add_comm current oldStart] using src j active

theorem safe (M : Algebra α) (v : Bool) (s : State α) (bounds : RegionName→Nat)
    (hl : s.pids 0 < bounds "length") (ho : s.pids 0 < bounds "old") (hn : s.pids 0 < bounds "new")
    (len old new : Int)
    (cl : (s.mem "length" (s.pids 0)).read .int=len)
    (co : (s.mem "old" (s.pids 0)).read .int=old)
    (cn : (s.mem "new" (s.pids 0)).read .int=new)
    (src : ∀ i : Int, 0 ≤ i → i < len → (old+i).toNat < bounds "source")
    (dst : ∀ i : Int, 0 ≤ i → i < len → (new+i).toNat < bounds "output") :
    TraceSafe M bounds (Source.kernel v ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ "source" "output" 256) s := by
  unfold TraceSafe
  rw [source_decomposition]; change Safety.traceSafeList M bounds (_ ++ _) s; rw [Safety.traceSafeList_append]
  refine ⟨prefix_safe M bounds s hl ho hn,?_⟩
  intro t ran
  rw [prefix_run] at ran
  obtain rfl:=Option.some.inj ran.symm
  have ready : Ready 256 len old new (prefixState 256 ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ s) := by
    constructor <;> simp [prefixState,Region.cast,cl,co,cn]
  apply Safety.traceSafeList_cons_intro
  · simp only [Safety.stepSafe_unfold,evalOp_unfold,ready.lengthReg,Safety.safeOp_unfold,true_and]
    apply Safety.rangeIntSafe_of_invariant M bounds "i" len 256 _
      (fun (q : Int) t => 0 ≤ q ∧ Ready 256 len old new t)
    · intro q _ t h
      apply body_safe M v 256 bounds t len old new q h.2
      · intro j active; simpa [Int.add_assoc] using src (q+j.val) (by omega) active
      · intro j active; simpa [Int.add_assoc] using dst (q+j.val) (by omega) active
    · intro q _ t h u he
      obtain ⟨z,rz,hz⟩:=body_ready M ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ "source" "output" 256 t len old new q h.2
      have eq : run M (body v ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ "source" "output" 256)
          (t.setReg "i" .int [] (fun _=>q))=some z := by
        cases v
        · exact rz
        · exact (body_equivalence M ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ "source" "output" 256 _).symm.trans rz
      have eq' : u=z:=Option.some.inj (he.symm.trans eq)
      subst u
      exact ⟨by omega,hz⟩
    · exact ⟨by omega,ready⟩
  · intro _ _; exact Safety.traceSafeList_nil _ _ _

#axiomsClean safe
end
end VeriTile.Bench.Repairs.VarLenCopy.Actual

namespace VeriTile.Bench.Repairs.VarLenCopy.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 20000

private def program (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

specification equivalence (a : Segment) (pid : Nat) (R : Rules) :
    original a pid ≡[R] candidate a pid := by
  apply RoundedKernelPair.of_one_program R.assumptions (original a pid) (candidate a pid) rfl
    (gp:=program pid) (gq:=program pid) rfl rfl
  intro M allowed vals dom bounds inb initial cells
  let s := ((program pid).on Source.originalKernel M).initial initial
  have binding := ProgramIO.InputCells.toInputBinding cells
  have hlen : (s.mem "length" (s.pids 0)).read .int=a.length.toInt :=
    (binding (0:Fin 4) (0,⟨0,Nat.zero_lt_one⟩,()) trivial).trans dom.1.1
  let old := (s.mem "old" (s.pids 0)).read .int
  let new := (s.mem "new" (s.pids 0)).read .int
  have starts (pos : 0 < a.len) : old=(a.old:Int) ∧ new=(a.dest:Int) :=
    ⟨(binding (1:Fin 4) (0,⟨0,Nat.zero_lt_one⟩,()) trivial).trans (dom.1.2 pos).1,
     (binding (2:Fin 4) (0,⟨0,Nat.zero_lt_one⟩,()) trivial).trans (dom.1.2 pos).2⟩
  have idx (i : Int) (hn : 0 ≤ i) (hi : i < a.length.toInt) : i.toNat < a.len := by
    unfold Segment.len; omega
  have source (i : Int) (hn : 0 ≤ i) (hi : i < a.length.toInt) :
      (old+i).toNat < bounds "source" := by
    have k := idx i hn hi
    have pos : 0 < a.len := by omega
    rw [(starts pos).1,Int.toNat_add (Int.natCast_nonneg _) hn,Int.toNat_natCast]
    exact inb.2.1 (3:Fin 4) (0,⟨i.toNat,k⟩,()) trivial
  have target (i : Int) (hn : 0 ≤ i) (hi : i < a.length.toInt) :
      (new+i).toNat < bounds "output" := by
    have k := idx i hn hi
    have pos : 0 < a.len := by omega
    rw [(starts pos).2,Int.toNat_add (Int.natCast_nonneg _) hn,Int.toNat_natCast]
    exact inb.2.2.1 (0:Fin 1) (0,⟨i.toNat,k⟩,()) trivial
  have hl : s.pids 0 < bounds "length" := inb.2.1 (0:Fin 4) (0,⟨0,Nat.zero_lt_one⟩,()) trivial
  have ho : s.pids 0 < bounds "old" := inb.2.1 (1:Fin 4) (0,⟨0,Nat.zero_lt_one⟩,()) trivial
  have hn : s.pids 0 < bounds "new" := inb.2.1 (2:Fin 4) (0,⟨0,Nat.zero_lt_one⟩,()) trivial
  have safeL := Actual.safe M Bool.false s bounds hl ho hn a.length.toInt old new hlen rfl rfl source target
  have safeR := Actual.safe M Bool.true s bounds hl ho hn a.length.toInt old new hlen rfl rfl source target
  obtain ⟨final,ranL,ranR,frameOld⟩ := FPExecution.kernel_results M s
  have frame : (IO.FP.io a pid).Frame vals initial final := by
    intro r o outside
    apply frameOld
    rintro ⟨hr,i,hi0,hi,e⟩
    rw [hlen] at hi
    have k := idx i hi0 hi
    have pos : 0 < a.len := by omega
    change o=(new+i).toNat at e
    rw [(starts pos).2,Int.toNat_add (Int.natCast_nonneg _) hi0,Int.toNat_natCast] at e
    exact (outside.1 (0:Fin 1) (0,⟨i.toNat,k⟩,()) trivial).elim (fun h=>h hr) (fun h=>h e)
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(program pid).on Source.originalKernel M] initial
    rw [scheduleSafe_singleton]; exact safeL
  · change ScheduleSafe bounds [(program pid).on Source.commutedKernel M] initial
    rw [scheduleSafe_singleton]; exact safeR
  · change runSchedule [(program pid).on Source.originalKernel M] initial=some final
    rw [runSchedule_singleton]; exact ranL
  · change runSchedule [(program pid).on Source.commutedKernel M] initial=some final
    rw [runSchedule_singleton]; exact ranR
  · intro o j active; rfl

private def testSegment : Segment := ⟨0,1,0⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io testSegment 0).Inputs,
      IO.FP.admissible testSegment 0 vals ∧ StandardInputs (IO.FP.io testSegment 0) vals ∧
      ∃ bounds s, (IO.FP.io testSegment 0).InBounds bounds vals ∧
        (IO.FP.io testSegment 0).InputCells vals s := by
  let io := IO.FP.io testSegment 0
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _ => (1:Int)
    | ⟨1,_⟩ | ⟨2,_⟩ => fun _ => (0:Int)
    | ⟨3,_⟩ => fun _ => Ext.fin 0
  let s : State Ext :=
    {mem := fun r _ => if r="length" then Cell.mk .int (1:Int)
                       else if r="old" ∨ r="new" then Cell.mk .int (0:Int)
                       else Cell.mk .fp32 (.fin 0)
     regs := fun _ _ _ => none
     pids := fun _ => 0
     numPids := fun _ => 1
     undef := fun d _ _ => defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · constructor
    · rfl
    · intro h; exact ⟨rfl,rfl⟩
  · intro i j active; change Fin 4 at i; fin_cases i
    · trivial
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 4 at i; fin_cases i
      all_goals change Fin 1 × Fin 1 × PUnit at j
      all_goals have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j
      have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 4 at i; fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.VarLenCopy.RoundedFP
