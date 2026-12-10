import bench.tritonbench_g.isfinite_kernel.FPEquiv
import bench.tritonbench_g.isfinite_kernel.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings
import bench.tritonbench_g.isfinite_kernel.Proofs.AccessSafety
import VeriTile.Triton.Float.Structural
import bench.tritonbench_g.isfinite_kernel.Proofs.Mathematical_MemoryProjection

namespace VeriTile.Bench.Repairs.IsfiniteKernel.Actual
open VeriTile.Triton FP.Structural
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 24000

def prepared {A : Type} (M : Algebra A) (precision : Precision) (classify : A→Bool) : A→Bool :=
  match precision with
  | .single => fun a=>classify (M.cast (some .fp32) .real .real (M.cast (some .fp32) .real .real a))
  | .double => fun a=>classify (M.cast (some .fp64) .real .real a)

/-- Boolean pointer storage converts through the integer byte channel. For
an already Boolean classifier result this exact conversion is identity. -/
@[local simp] theorem stored_bool (b : Bool) :
    (!decide ((if b then (1 : Int) else 0)=0))=b := by
  cases b <;> rfl

/-- Whole direct JIT execution, retaining every active signed byte address,
the originally loaded register values, and arbitrary masked-load padding. -/
theorem executes {A : Type} [Inhabited A] (precision : Precision) (M : Algebra A) (classify : A → Bool) (finite : ∀ p,M.isFinite p=some classify)
    (input output : View) (n B : Nat) (s : State A) :
    ∃ final,FP.Structural.exec M (source precision input output n B) s=some final ∧
      final.mem=(Source.stores (prepared M precision classify) input output n B (s.pids 0) s s).mem := by
  cases precision
  all_goals
    simp +contextual [source,source32,source64,isfinite_strided_chunkKernel,View.address,View.signedAddress,
      FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      finite,Precision.finite,ComputeDType.eraseDType,numeric,numericEq,natLt,bop,FP.Structural.store,Region.cast,
      ofFloat,toFloat,prepared,Source.stores,Option.bind,
      VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits.fold_writes_mem]

/-- The candidate changes only exact integer index multiplication. No floating
rewrite, finiteness premise, or inactive-lane condition is used. -/
theorem commuted_executes {A : Type} [Inhabited A] (precision : Precision) (M : Algebra A) (classify : A → Bool) (finite : ∀ p,M.isFinite p=some classify)
    (input output : View) (n B : Nat) (s : State A) :
    ∃ final,FP.Structural.exec M (indexCommuted precision input output n B) s=some final ∧
      final.mem=(Source.stores (prepared M precision classify) input output n B (s.pids 0) s s).mem := by
  cases precision
  all_goals
    simp +contextual [indexCommuted,candidate32,candidate64,isfinite_strided_chunk_index_commutedKernel,Nat.mul_comm,View.address,View.signedAddress,
      FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      finite,Precision.finite,ComputeDType.eraseDType,numeric,numericEq,natLt,bop,FP.Structural.store,Region.cast,
      ofFloat,toFloat,prepared,Source.stores,Option.bind,
      VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits.fold_writes_mem]


theorem access_safe {A : Type} [Inhabited A] (precision : Precision) (M : Algebra A) (classify : A→Bool) (finite : ∀ p,M.isFinite p=some classify)
    (input output : View) (n B : Nat) (s : State A) (bounds : RegionName → Nat)
    (hx : ∀ j : Fin B,s.pids 0*B+j.val<n → input.address (s.pids 0*B+j.val)<bounds "x")
    (hy : ∀ j : Fin B,s.pids 0*B+j.val<n → output.address (s.pids 0*B+j.val)<bounds "y") :
    TraceSafe M bounds (source precision input output n B) s := by
  cases precision
  all_goals
    simp [TraceSafe,Safety.traceSafeList,Safety.stepSafe,Safety.safeAlg,Safety.safeExpr,
      Safety.safeCompute,Safety.safeOp_unfold,Safety.safeMask,Safety.safeAddress,Safety.addressSafe,
      Safety.maskActive,ComputeKernel.surfaceBody,source,source32,source64,isfinite_strided_chunkKernel,View.address,View.signedAddress,
      FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      finite,Precision.finite,ComputeDType.eraseDType,numeric,numericEq,stored_bool,natLt,bop,FP.Structural.store,Region.cast,
      ofFloat,toFloat,Option.bind]
  all_goals exact ⟨fun j hj => hx j hj,fun j hj => hy j hj⟩

/-- Every actual active load/store is backed by its declared strided window. -/
theorem candidate_access_safe {A : Type} [Inhabited A] (precision : Precision) (M : Algebra A) (classify : A→Bool) (finite : ∀ p,M.isFinite p=some classify)
    (input output : View) (n B : Nat) (s : State A) (bounds : RegionName → Nat)
    (hx : ∀ j : Fin B,s.pids 0*B+j.val<n → input.address (s.pids 0*B+j.val)<bounds "x")
    (hy : ∀ j : Fin B,s.pids 0*B+j.val<n → output.address (s.pids 0*B+j.val)<bounds "y") :
    TraceSafe M bounds (indexCommuted precision input output n B) s := by
  have hx' : ∀ j : Fin B,B*s.pids 0+j.val<n → input.address (B*s.pids 0+j.val)<bounds "x" := by
    simpa only [Nat.mul_comm] using hx
  have hy' : ∀ j : Fin B,B*s.pids 0+j.val<n → output.address (B*s.pids 0+j.val)<bounds "y" := by
    simpa only [Nat.mul_comm] using hy
  cases precision
  all_goals
    simp [TraceSafe,Safety.traceSafeList,Safety.stepSafe,Safety.safeAlg,Safety.safeExpr,
      Safety.safeCompute,Safety.safeOp_unfold,Safety.safeMask,Safety.safeAddress,Safety.addressSafe,
      Safety.maskActive,ComputeKernel.surfaceBody,indexCommuted,candidate32,candidate64,isfinite_strided_chunk_index_commutedKernel,Nat.mul_comm,View.address,View.signedAddress,
      FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      finite,Precision.finite,ComputeDType.eraseDType,numeric,numericEq,stored_bool,natLt,bop,FP.Structural.store,Region.cast,
      ofFloat,toFloat,Option.bind]
  all_goals exact ⟨fun j hj => hx' j hj,fun j hj => hy' j hj⟩

#axiomsClean executes
#axiomsClean commuted_executes
#axiomsClean access_safe
#axiomsClean candidate_access_safe
end
end VeriTile.Bench.Repairs.IsfiniteKernel.Actual
namespace VeriTile.Bench.Repairs.IsfiniteKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000

private def program (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

specification equivalence (precision : Precision) (input output : View) (n B pid : Nat) (R : Rules) :
    original precision input output n B pid ≡[R] candidate precision input output n B pid := by
  apply RoundedKernelPair.of_one_program_on R.assumptions
    (original precision input output n B pid) (candidate precision input output n B pid) rfl
    (gp:=program pid) (gq:=program pid) rfl rfl
    (fun M=>∀ p,M.isFinite p=some Ext.isFin) (fun r plans p=>rfl)
  intro M finite allowed vals dom bounds inb initial cells
  let a := source precision input output n B
  let b := indexCommuted precision input output n B
  let s := ((program pid).on a M).initial initial
  have hx : ∀ j : Fin B,s.pids 0*B+j.val<n → input.address (s.pids 0*B+j.val)<bounds "x" :=
    fun j h=>inb.2.1 (0 : Fin 1) (j,()) h
  have hy : ∀ j : Fin B,s.pids 0*B+j.val<n → output.address (s.pids 0*B+j.val)<bounds "y" :=
    fun j h=>inb.2.2.1 (0 : Fin 1) (j,()) h
  obtain ⟨left,ranL,memL⟩ := Actual.executes precision M Ext.isFin finite input output n B s
  obtain ⟨right,ranR,memR⟩ := Actual.commuted_executes precision M Ext.isFin finite input output n B s
  have frame (t : State Ext) (mem : t.mem=(Source.stores (Actual.prepared M precision Ext.isFin) input output n B pid s s).mem) :
      (IO.FP.io precision input output n B pid).Frame vals initial t := by
    intro r o outside
    rw [mem]
    apply IOProof.stores_frame
    by_cases hr : r="y"
    · right; intro j active
      exact (outside.1 (0 : Fin 1) (j,()) active).resolve_left (not_not.mpr hr)
    · exact Or.inl hr
  refine ⟨?_,?_,left,right,?_,?_,?_,frame left memL,frame right memR⟩
  · change ScheduleSafe bounds [(program pid).on a M] initial
    rw [scheduleSafe_singleton]
    exact Actual.access_safe precision M Ext.isFin finite input output n B s bounds hx hy
  · change ScheduleSafe bounds [(program pid).on b M] initial
    rw [scheduleSafe_singleton]
    exact Actual.candidate_access_safe precision M Ext.isFin finite input output n B s bounds hx hy
  · change runSchedule [(program pid).on a M] initial=some left
    rw [runSchedule_singleton]; exact ranL
  · change runSchedule [(program pid).on b M] initial=some right
    rw [runSchedule_singleton]; exact ranR
  · intro o j active
    change mapCell id (left.mem _ _) = mapCell id (right.mem _ _)
    rw [memL,memR]

private def witnessInput : View := ⟨0,4⟩
private def witnessOutput : View := ⟨0,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io .single witnessInput witnessOutput 1 1 0).Inputs,
      IO.FP.admissible .single witnessInput witnessOutput 1 1 0 vals ∧
      StandardInputs (IO.FP.io .single witnessInput witnessOutput 1 1 0) vals ∧
      ∃ bounds s, (IO.FP.io .single witnessInput witnessOutput 1 1 0).InBounds bounds vals ∧
        (IO.FP.io .single witnessInput witnessOutput 1 1 0).InputCells vals s := by
  let io := IO.FP.io .single witnessInput witnessOutput 1 1 0
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    {mem:=fun _ _=>Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 1 at i; fin_cases i
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 1 at i; fin_cases i; rfl

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.IsfiniteKernel.RoundedFP
