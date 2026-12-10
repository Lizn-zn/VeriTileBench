import bench.tritonbench_g.triton_linear_activation.Proofs.RoundedLoopTail
namespace VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelValues KernelPrefix KernelLoop KernelTail SourceSafety
noncomputable section
set_option maxHeartbeats 20000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

theorem actual_seeds_safe (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (bounds : RegionName → Nat) (h : Offsets p s t)
    (hb : p.hasBias = Bool.true → ∀ j : Fin p.blockColumns,
      KernelValues.col p s j % p.columns < p.columns → KernelValues.col p s j % p.columns < bounds p.bias) :
    Safety.traceSafeList (model r plans) bounds (seeds mode p) t := by
  cases mode <;> cases bias : p.hasBias
  all_goals
    simp [seeds,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      FP.Structural.run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,Region.cast,ofFloat,toFloat,State.setReg,
      h.mem,h.pids,h.undef,h.rawm,h.rawn,h.offm,h.offn,h.offk,bias,
      zero_slots,zero_cast,dot_fp32,dot_fp16]
  all_goals exact hb bias

theorem actual_body_safe (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (bounds : RegionName → Nat) (cur : Nat) (a : Accumulator Ext p)
    (h : Ready p s t cur a) (inside : cur < ceilDiv p.inner p.blockInner)
    (backed : AccessBounds p s bounds) :
    Safety.traceSafeList (model r plans) bounds (body mode p)
      (t.setReg "__rev_k" .int [] (fun _ => mirror p cur)) := by
  cases mode <;> by_cases mask : p.inner % p.blockInner = 0
  all_goals
    simp [body,statement,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      FP.Structural.run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,integralFloorDiv,integralMod,
      Region.cast,ofFloat,toFloat,State.setReg,h.mem,h.pids,h.undef,
      h.rawm,h.rawn,h.offm,h.offn,h.offk,h.aptr,h.bptr,h.acc,
      zero_slots,zero_cast,dot_fp32,dot_fp16,mask,mirror,aPointer,bPointer]
  all_goals constructor
  all_goals first
    | (intro i j u; exact backed.input cur inside (i,j,u) (Or.inl mask))
    | (intro i j u; exact backed.weight cur inside (i,j,u) (Or.inl mask))
    | (intro i j u hij; exact backed.input cur inside (i,j,u) (Or.inr hij))
    | (intro i j u hij; exact backed.weight cur inside (i,j,u) (Or.inr hij))

theorem actual_loop_safe (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (bounds : RegionName → Nat) (positive : 0 < p.blockInner)
    (cur : Nat) (bound : cur ≤ ceilDiv p.inner p.blockInner)
    (h : Ready p s t cur (foldN (update (model r plans) (dots r plans) mode p s) cur (initial (model r plans) mode p s)))
    (backed : AccessBounds p s bounds) :
    Safety.rangeIntSafe (model r plans) bounds "__rev_k" (mirror p cur) 0 p.blockInner
      (body mode p) t := by
  by_cases inside : cur < ceilDiv p.inner p.blockInner
  · have upper := ceil_upper p.inner p.blockInner positive
    have product := Nat.mul_le_mul_right p.blockInner (Nat.succ_le_of_lt inside)
    have active : mirror p cur < 0 := by simp only [mirror]; push_cast; nlinarith
    obtain ⟨v,he,hv⟩ := actual_body_run r plans mode p s t cur _ h
    have next : mirror p cur + (p.blockInner : Int) = mirror p (cur+1) := by
      simp [mirror,Nat.add_mul]; ring
    have nextReady : Ready p s v (cur+1)
        (foldN (update (model r plans) (dots r plans) mode p s) (cur+1) (initial (model r plans) mode p s)) := by
      simpa only [foldN] using hv
    rw [Safety.rangeIntSafe_unfold]
    simp only [Nat.ne_of_gt positive,if_false,active,if_true,he,next]
    exact ⟨actual_body_safe r plans mode p s t bounds cur _ h inside backed,
      actual_loop_safe r plans mode p s v bounds positive (cur+1) (by omega) nextReady backed⟩
  · have last : cur = ceilDiv p.inner p.blockInner := by omega
    have cover := ceil_cover p.inner p.blockInner positive
    have inactive : ¬mirror p cur < 0 := by simp only [mirror,last]; push_cast; omega
    rw [Safety.rangeIntSafe_unfold]
    simp [Nat.ne_of_gt positive,inactive]
termination_by ceilDiv p.inner p.blockInner - cur

theorem actual_statement_safe (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (t : State Ext) (bounds : RegionName → Nat)
    (h : Safety.rangeIntSafe (model r plans) bounds "__rev_k" (mirror p 0) 0 p.blockInner
      (body mode p) t) : Safety.stepSafe (model r plans) bounds (statement mode p) t := by
  cases mode <;> cases hl : (p.inner%p.blockInner==0)
  all_goals simpa [statement,body,source,flagged,typed,kernel_fmaKernel,dtype,hl,ComputeKernel.surfaceBody,
    Safety.stepSafe_unfold,Safety.safeOp_unfold,evalOp_unfold,mirror,
    numeric,bop,integralFloorDiv,integralMod,Broadcast.leftIndex,Broadcast.rightIndex] using h

theorem actual_save_safe (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (bounds : RegionName → Nat) (acc : Accumulator Ext p)
    (h : TailReady p s t acc)
    (backed : p.saveInputs = Bool.true → ∀ i, active p s i = Bool.true → savedOffset p s i < bounds p.saved) :
    Safety.traceSafeList (model r plans) bounds (saveCode mode p) t := by
  cases mode <;> cases saved : p.saveInputs
  all_goals
    simp [saveCode,tailCode,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,
      Safety.addressSafe_unfold,Safety.maskActive_unfold,
      FP.Structural.run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,Region.cast,ofFloat,toFloat,State.setReg,store,
      h.rawm,h.rawn,h.acc,saved,zero_slots,zero_cast,dot_fp32,dot_fp16]
  all_goals
    intro i j hi hj
    exact backed saved (i,j,PUnit.unit) (by simp [active,hi,hj])

theorem actual_activation_safe (r : Rounding) (plans : Plans) (p : Parameters)
    (s t : State Ext) (bounds : RegionName → Nat) (acc : Accumulator Ext p)
    (h : TailReady p s t acc) :
    Safety.traceSafeList (model r plans) bounds (KernelTail.activationCode p) t := by
  simp only [KernelTail.activationCode,flagged,typed,kernel_fmaKernel,dtype,
    Bool.false_eq_true,if_false,if_true,ComputeKernel.surfaceBody,List.drop,List.take]
  by_cases ht : p.activation = some "tanh" <;>
    by_cases hg : p.activation = some "gelu" <;>
    by_cases hf : p.activation = some "fast_gelu" <;>
    by_cases hr : p.activation = some "relu"
  all_goals
    simp_all [KernelTail.activationCode,tailCode,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,FP.Structural.run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      ComputeDType.eraseDType,numeric,bop,h.rawm,h.rawn,h.acc,ofFloat,toFloat,zero_slots,zero_cast,dot_fp32,dot_fp16]

theorem actual_store_safe (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (bounds : RegionName → Nat) (acc : Accumulator Ext p)
    (h : TailReady p s t acc)
    (backed : ∀ i, active p s i = Bool.true → KernelValues.outputOffset p s i < bounds p.output) :
    Safety.traceSafeList (model r plans) bounds (storeCode mode p) t := by
  cases mode
  all_goals
    simp [storeCode,tailCode,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,
      Safety.addressSafe_unfold,Safety.maskActive_unfold,
      FP.Structural.run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,Region.cast,ofFloat,toFloat,State.setReg,store,
      h.rawm,h.rawn,h.acc,zero_slots,zero_cast,dot_fp32,dot_fp16]
  all_goals
    intro i j hi hj
    exact backed (i,j,PUnit.unit) (by simp [active,hi,hj])

/-- Actual complete source safety: the descending K range and both optional
branches are followed in the same intermediate states as successful execution. -/
theorem actual_source_safe (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s : State Ext) (bounds : RegionName → Nat) (positive : 0 < p.blockInner)
    (backed : AccessBounds p s bounds) : TraceSafe (model r plans) bounds (source mode p) s := by
  obtain ⟨a,ha,oa⟩ := scalars_run (model r plans) p s
  obtain ⟨b,hb,rb⟩ := actual_seeds_run r plans mode p s a oa
  obtain ⟨c,hc,rc⟩ := actual_loop_run r plans mode p s b positive 0 (Nat.zero_le _) rb
  have tr : TailReady p s c (accumulated (model r plans) (dots r plans) mode p s) := ⟨rc.rawm,rc.rawn,rc.acc⟩
  obtain ⟨d,hd,rd,md⟩ := actual_save_run r plans mode p s c _ tr rc.mem
  obtain ⟨e,he,re,me⟩ := actual_activation_run r plans p s d _ rd
  unfold TraceSafe
  rw [source_split,front_split,tail_split]
  simp only [List.append_assoc, List.singleton_append]
  apply (Safety.traceSafeList_append _ _ _ _ _).mpr
  constructor
  · exact scalars_safe _ _ _ _
  · intro t ht
    have : t = a := Option.some.inj (ht.symm.trans ha)
    subst t
    apply (Safety.traceSafeList_append _ _ _ _ _).mpr
    constructor
    · exact actual_seeds_safe r plans mode p s a bounds oa backed.bias
    · intro t ht
      have : t = b := Option.some.inj (ht.symm.trans hb)
      subst t
      apply Safety.traceSafeList_cons_of_step
        (actual_statement_safe r plans mode p b bounds
          (actual_loop_safe r plans mode p s b bounds positive 0 (Nat.zero_le _) rb backed))
        ((actual_statement_eval r plans mode p b).trans hc)
      apply (Safety.traceSafeList_append _ _ _ _ _).mpr
      constructor
      · exact actual_save_safe r plans mode p s c bounds _ tr backed.saved
      · intro t ht
        have : t = d := Option.some.inj (ht.symm.trans hd)
        subst t
        apply (Safety.traceSafeList_append _ _ _ _ _).mpr
        constructor
        · exact actual_activation_safe r plans p s d bounds _ rd
        · intro t ht
          have : t = e := Option.some.inj (ht.symm.trans he)
          subst t
          exact actual_store_safe r plans mode p s e bounds _ re backed.output


#axiomsClean actual_source_safe
end
end VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
