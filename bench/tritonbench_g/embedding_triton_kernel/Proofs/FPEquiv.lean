import bench.tritonbench_g.embedding_triton_kernel.FPEquiv
import bench.tritonbench_g.embedding_triton_kernel.Proofs.LegacyFPEquiv
import bench.tritonbench_g.embedding_triton_kernel.Proofs.IOImplements
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.EmbeddingTritonKernel.Actual
open VeriTile Triton FP.Structural
open Execution (Context Layout prefixCode body decomposition row token valid active offset nonnegative_offset)
open StructuralAccess (AccessContract)
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

def value (rest : Algebra α) (p : Parameters) (s : State α) (start d : Nat) : α :=
  rest.fp32Load (if valid p s start then
    (s.mem p.weight ((token p s start-p.first).toNat*p.weightStride+d)).read .real
  else rest.literal (some .fp32) .real 0)

def copied (rest : Algebra α) (p : Parameters) (s : State α) (start : Nat) : State α :=
  (TileShape.allIndices [1,p.width]).foldl
    (fun t i=>if active p s start i then
      t.write p.output (offset p s start i) (.mk .real (value rest p s start i.2.1.val)) else t) s

def chunk (rest : Algebra α) (index : IndexType) (p : Parameters)
    (s : State α) (start : Nat) (context : Context p s) :
    {t : State α // run (rest) (body index p)
      (s.setReg "start_nn" .nat [] (fun _=>start))=some t} := by
  rcases context with ⟨hr,hc⟩
  cases index
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [body,embedding_kernel_repairedKernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,evalOffsets,evalDeltas,Option.bind,
      ComputeDType.eraseDType,numeric,natLt,numericLt,numericLe,bop,ofFloat,toFloat,
      Region.cast,FP.Structural.store,TileShape.dropInsertedIndex,hr,hc]
    try rfl

theorem nonnegative_offset (id first : Int) (stride d : Nat) (h : first ≤ id) :
    ((id-first)*(stride : Int)+(d : Int)).toNat=(id-first).toNat*stride+d := by
  have hn : 0 ≤ id-first := by omega
  rw [Int.toNat_add (Int.mul_nonneg hn (Int.natCast_nonneg _)) (Int.natCast_nonneg _),
    Int.toNat_mul hn (Int.natCast_nonneg _)]
  simp

theorem chunk_memory (rest : Algebra α) (index : IndexType) (p : Parameters)
    (s : State α) (start : Nat) (context : Context p s) :
    (chunk rest index p s start context).val.mem=(copied rest p s start).mem := by
  rcases context with ⟨hr,hc⟩
  cases index
  all_goals
    simp (config := {contextual := Bool.true}) [chunk,copied,masked_scatter_memory,
      active,offset,value,valid,token,row,bop,Broadcast.leftIndex,Broadcast.rightIndex,
      Region.cast,Fin.eq_zero,Nat.add_comm,nonnegative_offset]
    have pid_cast : (s.pids 0 : Int) * 64 = ((s.pids 0 * 64 : Nat) : Int) := by
      norm_cast
    simp only [pid_cast, ← Int.natCast_add, ← Int.natCast_mul, Int.ofNat_lt,
      Int.toNat_natCast, Nat.add_comm]
    have hz : (0.0 : ℝ)=0 := by norm_num
    rw [hz]

theorem chunk_context (rest : Algebra α) (index : IndexType) (p : Parameters)
    (s : State α) (start : Nat) (context : Context p s) :
    Context p (chunk rest index p s start context).val ∧
      (chunk rest index p s start context).val.pids=s.pids := by
  rcases context with ⟨hr,hc⟩
  cases index
  all_goals
    refine ⟨⟨?_,?_⟩,?_⟩
    all_goals simp [chunk,masked_scatter_regs,hr,hc,State.masked_scatter_pids]

theorem chunk_frame (rest : Algebra α) (index : IndexType) (p : Parameters)
    (s : State α) (start : Nat) (context : Context p s) (r : RegionName) (o : Nat)
    (miss : r≠p.output ∨ ∀ i,active p s start i → o≠offset p s start i) :
    (chunk rest index p s start context).val.mem r o=s.mem r o := by
  rw [chunk_memory]
  unfold copied
  exact State.masked_scatter_frame _ _ _ _ _ r o (miss.imp id (fun h i _ hi=>h i hi)) s

def prefixRun (rest : Algebra α) (index : IndexType) (p : Parameters)
    (s : State α) : {t : State α // run (rest) (prefixCode index p) s=some t} := by
  cases index
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [prefixCode,embedding_kernel_repairedKernel,ComputeKernel.surfaceBody,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,evalOffsets,Option.bind,numeric,bop,ComputeDType.eraseDType]
    try rfl

theorem prefix_properties (rest : Algebra α) (index : IndexType) (p : Parameters)
    (s : State α) :
    Context p (prefixRun rest index p s).val ∧
    (prefixRun rest index p s).val.pids=s.pids ∧
    (prefixRun rest index p s).val.mem=s.mem := by
  cases index
  all_goals
    refine ⟨⟨?_,?_⟩,?_,?_⟩
    all_goals simp [prefixRun,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]
    all_goals funext i; rfl

/-- One actual loop-body execution: metadata, gather and output accesses. -/
theorem chunk_safe (rest : Algebra α) (p : Parameters)
    (bounds : RegionBounds) (s : State α) (start : Nat) (hs : start<64)
    (context : Context p s)
    (h : AccessContract p (s.pids 0) (fun r => (s.mem p.ids r).read .int) bounds) :
    Safety.traceSafeList (rest) bounds (body .int32 p)
      (s.setReg "start_nn" .nat [] (fun _ => start)) := by
  rcases context with ⟨hr,hc⟩
  simp [body,embedding_kernel_repairedKernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,Option.bind,
    ComputeDType.eraseDType,numeric,natLt,numericLt,numericLe,
    bop,ofFloat,toFloat,Region.cast,store,State.setReg,TileShape.dropInsertedIndex,hr,hc,
    Broadcast.leftIndex,Broadcast.rightIndex,Fin.eq_zero]
  have pid_cast : (s.pids 0 : Int) * 64 = ((s.pids 0 * 64 : Nat) : Int) := by
    norm_cast
  simp only [pid_cast, ← Int.natCast_add, ← Int.natCast_mul, Int.ofNat_lt,
    Int.toNat_natCast]
  constructor
  · intro hi
    simpa only [Nat.add_comm] using h.idAccess start hs (by simpa only [Nat.add_comm] using hi)
  constructor
  · intro i row lo hi col
    simp only [if_pos row] at lo hi
    simp only [row,lo,hi,and_self,if_true]
    rw [Execution.nonnegative_offset _ _ _ _ lo]
    simpa only [Nat.add_comm] using h.weightAccess start hs
      (by simpa only [Nat.add_comm] using row)
      (by simpa only [Nat.add_comm] using lo)
      (by simpa only [Nat.add_comm] using hi) i.val col
  · intro i row col
    simp only [if_pos row, ← Int.natCast_add, Int.toNat_natCast]
    simpa only [Nat.add_comm] using h.outputAccess start hs
      (by simpa only [Nat.add_comm] using row) i.val col


structure Inv (p : Parameters) (initial : State α) (k : Nat) (s : State α) : Prop where
  context : Context p s
  pids : s.pids=initial.pids
  bound : k≤64
  frame : ∀ r o, (r≠p.output ∨ ∀ a,a<k → row initial a<p.n →
    ∀ d,d<p.hidden → o≠row initial a*p.outputStride+d) → s.mem r o=initial.mem r o

theorem inv_step (M : Algebra α) (p : Parameters) (initial s : State α) (k : Nat) (hk : k<64) (inv : Inv p initial k s) :
    Inv p initial (k+1) (chunk M .int32 p s k inv.context).val := by
  have rows : ∀ a,row s a=row initial a := fun a=>by simp [row,inv.pids]
  obtain ⟨context,pids⟩ := chunk_context M .int32 p s k inv.context
  refine ⟨context,pids.trans inv.pids,by omega,?_⟩
  intro r o miss
  rw [chunk_frame]
  · apply inv.frame
    exact miss.imp id (fun h a ha hr d hd=>h a (by omega) hr d hd)
  · rcases miss with h|h
    · exact Or.inl h
    · right
      intro i hi
      simpa [offset,rows] using h k (by omega) (by simpa [active,rows] using hi.1)
        i.2.1.val hi.2

private theorem access_at (p : Parameters) (bounds : RegionBounds) (initial s : State α)
    (k : Nat) (inv : Inv p initial k s)
    (h : AccessContract p (initial.pids 0) (fun r => (initial.mem p.ids r).read .int) bounds) :
    AccessContract p (s.pids 0) (fun r => (s.mem p.ids r).read .int) bounds := by
  have ids : ∀ i,s.mem p.ids i=initial.mem p.ids i :=
    fun i=>inv.frame _ _ (Or.inl h.ids_distinct)
  simpa only [inv.pids,ids] using h

private theorem safe_range (M : Algebra α) (p : Parameters) (bounds : RegionBounds)
    (initial s : State α) (k : Nat) (inv : Inv p initial k s)
    (h : AccessContract p (initial.pids 0) (fun r => (initial.mem p.ids r).read .int) bounds) :
    Safety.rangeSafe M bounds "start_nn" k 64 1 (body .int32 p) s := by
  rw [Safety.rangeSafe_unfold]
  simp only [Nat.one_ne_zero,if_false]
  split_ifs with hk
  · refine ⟨chunk_safe M p bounds s k hk inv.context (access_at p bounds initial s k inv h),?_⟩
    rw [(chunk M .int32 p s k inv.context).property]
    exact safe_range M p bounds initial _ (k+1) (inv_step M p initial s k hk inv) h
termination_by 64-k

private theorem prefix_safe (M : Algebra α) (p : Parameters) (bounds : RegionBounds) (s : State α) :
    Safety.traceSafeList M bounds (prefixCode .int32 p) s := by
  simp [prefixCode,embedding_kernel_repairedKernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,Option.bind,numeric,bop,
    ComputeDType.eraseDType,State.setReg]

theorem complete (M : Algebra α) (p : Parameters) (bounds : RegionBounds) (s : State α)
    (access : AccessContract p (s.pids 0) (fun r=>(s.mem p.ids r).read .int) bounds) :
    TraceSafe M bounds (embedding_kernel_repairedKernel .int32 p) s ∧
      ∃ t,exec M (embedding_kernel_repairedKernel .int32 p) s=some t ∧
      (∀ r o,(r≠p.output ∨ ∀ a,a<64 → row s a<p.n →
        ∀ d,d<p.hidden → o≠row s a*p.outputStride+d) → t.mem r o=s.mem r o) := by
  obtain ⟨context,pids,mem⟩ := prefix_properties M .int32 p s
  have base : Inv p s 0 (prefixRun M .int32 p s).val := by
    refine ⟨context,pids,by omega,?_⟩
    intro r o _; exact congrFun (congrFun mem r) o
  obtain ⟨last,t,ran,hlast,inv⟩ := range_invariant M (idx:="start_nn")
    (stop:=64) (stride:=1) (body:=body .int32 p) (P:=Inv p s) (by omega)
    (fun k t hk inv=>⟨(chunk M .int32 p t k inv.context).val,
      (chunk M .int32 p t k inv.context).property,inv_step M p s t k hk inv⟩)
    0 (prefixRun M .int32 p s).val base
  have eq : last=64 := by have := inv.bound; omega
  subst last
  refine ⟨?_,t,?_,inv.frame⟩
  · unfold TraceSafe
    rw [decomposition]
    apply (Safety.traceSafeList_append ..).mpr
    refine ⟨prefix_safe M p bounds s,?_⟩
    intro t' ran'
    have same : t'=(prefixRun M .int32 p s).val := Option.some.inj (ran'.symm.trans (prefixRun M .int32 p s).property)
    subst t'
    apply Safety.traceSafeList_cons_intro
    · simpa only [Safety.stepSafe_unfold] using safe_range M p bounds s _ 0 base access
    · intro _ _; exact Safety.traceSafeList_nil _ _ _
  · change run M (embedding_kernel_repairedKernel .int32 p).surfaceBody s=some t
    rw [decomposition,run_append,(prefixRun M .int32 p s).property]
    simpa [FP.Structural.run,step] using ran

theorem candidate_safe (M : Algebra α) (p : Parameters) (bounds : RegionBounds) (s : State α)
    (safe : TraceSafe M bounds (embedding_kernel_repairedKernel .int32 p) s) :
    TraceSafe M bounds (embedding_kernel_index_commutedKernel .int32 p) s := by
  have first : run M ((embedding_kernel_repairedKernel .int32 p).surfaceBody.take 1) s =
      run M ((embedding_kernel_index_commutedKernel .int32 p).surfaceBody.take 1) s := by
    simp [embedding_kernel_repairedKernel,embedding_kernel_index_commutedKernel,ComputeKernel.surfaceBody,run,step,evalExpr,
      evalOp_unfold,numeric,ComputeDType.eraseDType,Option.bind]
    congr 1; funext i; exact Int.mul_comm _ _
  change Safety.traceSafeList M bounds (embedding_kernel_repairedKernel .int32 p).surfaceBody s at safe
  rw [←List.take_append_drop 1 (embedding_kernel_repairedKernel .int32 p).surfaceBody] at safe
  have sourceParts := (Safety.traceSafeList_append ..).mp safe
  change Safety.traceSafeList M bounds (embedding_kernel_index_commutedKernel .int32 p).surfaceBody s
  rw [←List.take_append_drop 1 (embedding_kernel_index_commutedKernel .int32 p).surfaceBody]
  apply (Safety.traceSafeList_append ..).mpr
  constructor
  · simp [embedding_kernel_repairedKernel,embedding_kernel_index_commutedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
      Safety.safeCompute_unfold,Safety.safeOp_unfold,step,evalExpr,evalComputeOp,
      evalOp_unfold,numeric,ComputeDType.eraseDType,Option.bind]
  · intro t ran
    exact sourceParts.2 t (first.trans ran)

#axiomsClean complete
#axiomsClean candidate_safe

#axiomsClean chunk_frame
#axiomsClean chunk_safe
end
end VeriTile.Bench.Repairs.EmbeddingTritonKernel.Actual

namespace VeriTile.Bench.Repairs.EmbeddingTritonKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000

private def program (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

specification equivalence (p : Parameters) (pid : Nat) (R : Rules) :
    original p pid ≡[R] candidate p pid := by
  apply RoundedKernelPair.of_one_program R.assumptions (original p pid) (candidate p pid) rfl
    (gp:=program pid) (gq:=program pid) rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  let s := ((program pid).on (embedding_kernel_repairedKernel .int32 p) M).initial initial
  have binding := ProgramIO.InputCells.toInputBinding cells
  have layout := dom.1.1
  have access : StructuralAccess.AccessContract p (s.pids 0) (fun r=>(s.mem p.ids r).read .int) bounds := by
    change StructuralAccess.AccessContract p pid (fun r=>(initial.mem p.ids r).read .int) bounds
    refine ⟨layout,?_,?_,?_⟩
    · intro a ha active; exact bounded.2.1 (0:Fin 2) (⟨a,ha⟩,()) active
    · intro a ha active lo hi d hd
      let lane : Fin 64 := ⟨a,ha⟩
      have tok : (initial.mem p.ids (pid*64+a)).read .int=IO.ids p vals lane :=
        binding (0:Fin 2) (lane,()) active
      rw [tok] at lo hi ⊢
      let k : Fin (IO.vocabulary p) := ⟨(IO.ids p vals lane-p.first).toNat,by unfold IO.vocabulary; omega⟩
      let col : Fin p.width := ⟨d,lt_of_lt_of_le hd layout.width_covers⟩
      have selected : IO.selected p pid (IO.ids p vals) k := ⟨lane,active,lo,hi,rfl⟩
      exact bounded.2.1 (1:Fin 2) (k,col,()) ⟨selected,hd⟩
    · intro a ha active d hd
      exact bounded.2.2.1 (0:Fin 1) (⟨a,ha⟩,⟨d,lt_of_lt_of_le hd layout.width_covers⟩,()) ⟨active,hd⟩
  obtain ⟨safe,final,ran,frameOld⟩ := Actual.complete M p bounds s access
  have frame : (IO.FP.io p pid).Frame vals initial final := by
    intro r o outside
    apply frameOld
    by_cases same : r=p.output
    · right; intro a ha active d hd
      let lane : Fin 64 := ⟨a,ha⟩
      let col : Fin p.width := ⟨d,lt_of_lt_of_le hd layout.width_covers⟩
      exact (outside.1 (0:Fin 1) (lane,col,()) ⟨active,hd⟩).resolve_left (fun h=>h same)
    · exact Or.inl same
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(program pid).on (embedding_kernel_repairedKernel .int32 p) M] initial
    rw [scheduleSafe_singleton]; exact safe
  · change ScheduleSafe bounds [(program pid).on (embedding_kernel_index_commutedKernel .int32 p) M] initial
    rw [scheduleSafe_singleton]; exact Actual.candidate_safe M p bounds s safe
  · change runSchedule [(program pid).on (embedding_kernel_repairedKernel .int32 p) M] initial=some final
    rw [runSchedule_singleton]; exact ran
  · change runSchedule [(program pid).on (embedding_kernel_index_commutedKernel .int32 p) M] initial=some final
    rw [runSchedule_singleton]; exact (Rewrite.execution_eq M p s).symm.trans ran
  · intro o j active; rfl

private def testParameters : Parameters := ⟨"W","I","O",0,1,1,1,1,1,1⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io testParameters 0).Inputs,
      IO.FP.admissible testParameters 0 vals ∧ StandardInputs (IO.FP.io testParameters 0) vals ∧
      ∃ bounds s, (IO.FP.io testParameters 0).InBounds bounds vals ∧
        (IO.FP.io testParameters 0).InputCells vals s := by
  let io := IO.FP.io testParameters 0
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _ => (0:Int)
    | ⟨1,_⟩ => fun _ => Ext.fin 0
  let s : State Ext :=
    {mem := fun r _ => if r="I" then Cell.mk .int (0:Int) else Cell.mk .real (.fin 0)
     regs := fun _ _ _=>none
     pids := fun _=>0
     numPids := fun _=>1
     undef := fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · constructor
    · exact ⟨by decide,by decide,by decide,by decide⟩
    · intro lane active; change -(2^31:Int)≤0 ∧ (0:Int) < 2^31; norm_num
  · intro i j active; change Fin 2 at i; fin_cases i
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i
      · change Fin 64 × PUnit at j
        change 0*64+j.1.val < 1 at active
        change 0*64+j.1.val < 1
        exact active
      · change Fin 1 × Fin 1 × PUnit at j
        have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 64 × Fin 1 × PUnit at j
      change 0*64+j.1.val < 1 ∧ j.2.1.val < 1 at active
      have h : j.2.1.val=0 := by have := j.2.1.isLt; omega
      change (0*64+j.1.val)*1+j.2.1.val < 1
      omega
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.EmbeddingTritonKernel.RoundedFP
