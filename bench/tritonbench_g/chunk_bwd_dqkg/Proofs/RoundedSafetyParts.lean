import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedBodySteps
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedStoreSteps
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed
open FP.Structural.Safety AddressBounds TypedSafetyBasics
noncomputable section
set_option maxRecDepth 40000
set_option maxHeartbeats 5000000
set_option linter.unusedSimpArgs false
theorem actual_entry_suffix (A : Algebra Ext) (c : Config)
    (bounds : RegionName → Nat) (s : State Ext) :
    traceSafeList A bounds (((Whole.kernel c).surfaceBody.drop 7).take 5) s := by
  apply pure_trace
  simp only [Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.drop,List.take,List.mem_cons,List.not_mem_nil,or_false,
    forall_eq_or_imp,forall_eq]
  simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold]
  try simp only [safeBlockPtr1,safeBlockPtr2]
  simp [safeOp_unfold]

theorem actual_body_suffix (A : Algebra Ext) (c : Config)
    (bounds : RegionName → Nat) (s : State Ext) :
    traceSafeList A bounds ((TypedMemoryFree.body c).drop 8) s := by
  apply pure_trace
  simp only [TypedMemoryFree.body,Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.drop,List.getElem?_cons_zero,List.getElem?_cons_succ,
    List.mem_cons,List.not_mem_nil,or_false,forall_eq_or_imp,forall_eq]
  simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold]
  try simp only [safeBlockPtr1,safeBlockPtr2]
  simp [safeOp_unfold]

theorem actual_post_suffix (A : Algebra Ext) (c : Config)
    (bounds : RegionName → Nat) (s : State Ext) :
    traceSafeList A bounds (((Whole.kernel c).surfaceBody.drop 17).take 13) s := by
  apply pure_trace
  simp only [Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.drop,List.take,List.mem_cons,List.not_mem_nil,or_false,
    forall_eq_or_imp,forall_eq]
  simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold]
  try simp only [safeBlockPtr1,safeBlockPtr2]
  simp [safeOp_unfold]


theorem actual_address_setup_safe (A : Algebra Ext) (c : Config)
    (bounds : RegionName → Nat) (s : State Ext) :
    traceSafeList A bounds ((Whole.kernel c).surfaceBody.take 4) s := by
  apply pure_trace
  simp only [Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.take,List.mem_cons,List.not_mem_nil,or_false,forall_eq_or_imp,forall_eq]
  simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,step,evalExpr,Option.bind]
  simp only [safeBlockPtr1,safeBlockPtr2]
  simp [safeOp_unfold,evalOp_unfold,traceSafeList_unfold,
    stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,step,evalExpr,Option.bind]

theorem actual_entry_loads_safe (A M : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (bounds : RegionName → Nat) (cap : Capacity c bounds) :
    traceSafeList A bounds
      (((Whole.kernel c).surfaceBody.drop 4).take 3) (TypedSourceSafety.addressSetup M dot c (Typed.prepare c s a)).val := by
  have hg := gate_bound c a bounds cap
  have hl : min (a.time.val*64+64) c.T-1<c.T := by have := T_pos c a; omega
  simp only [Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.drop,List.take]
  simp [traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,Typed.prepare,TypedSourceSafety.addressSetup,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.indexToList,Nat.add_assoc]
  have hmin (u v : Nat) : min u v=(if u<v then u else v) := by split_ifs <;> omega
  exact ⟨fun i hi=>hg _ hi,by simpa [Nat.add_assoc,hmin] using hg _ hl⟩



theorem actual_body_accesses (A M : Algebra Ext) (dot : Dot Ext) (c : Config) (s current : State Ext) (a : CTA c)
    (carry : Carries Ext c) (ctx : Context M c (Typed.prepare c s a) carry current) (block : Nat)
    (bounds : RegionName → Nat) (cap : Capacity c bounds) :
    traceSafeList A bounds ((parts c).body.take 8)
      (current.setReg "i_v" .nat [] (fun _=>block)) := by
  rw [←TypedMemoryFree.body_eq]
  simp only [TypedMemoryFree.body,Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.drop,List.take,List.getElem?_cons_zero,List.getElem?_cons_succ]
  simp only [traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold]
  simp only [safeBlockPtr1,safeBlockPtr2]
  simp [safeOp_unfold,
    addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,Typed.prepare,Config.layout,
    ctx.key,ctx.time,ctx.head,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.indexToList,Nat.add_assoc]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j hi hj
    simpa [Nat.add_assoc] using value_bound c a bounds cap "v" (Or.inl rfl) _ _ hi hj
  · intro i j hi hj
    simpa [Nat.add_assoc] using value_bound c a bounds cap "do" (Or.inr rfl) _ _ hi hj
  · intro i j hi hj
    simpa [Nat.add_assoc] using history_bound c a bounds cap "h" (Or.inl rfl) _ _ hi hj
  · intro i j hi hj
    simpa [Nat.add_assoc] using history_bound c a bounds cap "dh" (Or.inr rfl) _ _ hi hj

theorem actual_body_safe (A M : Algebra Ext) (dot : Dot Ext) (c : Config) (s current : State Ext) (a : CTA c)
    (carry : Carries Ext c) (ctx : Context M c (Typed.prepare c s a) carry current) (block : Nat)
    (bounds : RegionName → Nat) (cap : Capacity c bounds) :
    traceSafeList A bounds (parts c).body
      (current.setReg "i_v" .nat [] (fun _=>block)) := by
  rw [←List.take_append_drop 8 (parts c).body,traceSafeList_append]
  refine ⟨actual_body_accesses A M dot c s current a carry ctx block bounds cap,?_⟩
  intro t _
  simpa only [TypedMemoryFree.body_eq] using actual_body_suffix A c bounds t



theorem actual_post_accesses (A M : Algebra Ext) (dot : Dot Ext) (c : Config) (s current : State Ext) (a : CTA c)
    (carry : Carries Ext c) (ctx : Context M c (Typed.prepare c s a) carry current)
    (bounds : RegionName → Nat) (cap : Capacity c bounds) :
    traceSafeList A bounds ((parts c).after.take 4) current := by
  change traceSafeList A bounds
    (((Whole.kernel c).surfaceBody.drop 13).take 4) current
  simp only [Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.drop,List.take]
  simp only [traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold]
  simp only [safeBlockPtr1,safeBlockPtr2]
  simp [safeOp_unfold,
    addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,Typed.prepare,Config.layout,
    ctx.key,ctx.time,ctx.head,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.indexToList,Nat.add_assoc]
  constructor
  · intro i j hi hj
    simpa [Nat.add_assoc] using query_bound c a bounds cap "k" (Or.inr (Or.inl rfl)) _ _ hi hj
  · intro i j hi hj
    simpa [Nat.add_assoc] using query_bound c a bounds cap "q" (Or.inl rfl) _ _ hi hj

theorem actual_calculate_safe (A M : Algebra Ext) (dot : Dot Ext) (c : Config) (s current : State Ext) (a : CTA c)
    (carry : Carries Ext c) (ctx : Context M c (Typed.prepare c s a) carry current)
    (bounds : RegionName → Nat) (cap : Capacity c bounds) :
    traceSafeList A bounds ((parts c).after.take 17) current := by
  have split : (parts c).after.take 17 = (parts c).after.take 4 ++
      (((Whole.kernel c).surfaceBody.drop 17).take 13) := rfl
  rw [split,traceSafeList_append]
  exact ⟨actual_post_accesses A M dot c s current a carry ctx bounds cap,
    fun t _=>actual_post_suffix A c bounds t⟩

theorem actual_stores_safe (A M : Algebra Ext) (dot : Dot Ext) (c : Config) (s current : State Ext) (a : CTA c)
    (carry : Carries Ext c) (ctx : AnswerContext M dot c (Typed.prepare c s a) carry current)
    (bounds : RegionName → Nat) (cap : Capacity c bounds) :
    traceSafeList A bounds ((parts c).after.drop 17) current := by
  change traceSafeList A bounds ((Whole.kernel c).surfaceBody.drop 30) current
  simp only [Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.drop]
  simp [traceSafeList_unfold,stepSafe_unfold,safeAddress_unfold,safeMask_unfold,
    safeExpr_unfold,safeCompute_unfold,safeOp_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,FP.Structural.store,Option.bind,
    resolvePrecision,ComputeDType.eraseDType,ofFloat,toFloat,
    ctx.dq,ctx.dk,ctx.dg,ctx.pq,ctx.pk,ctx.pg,masked_writes_regs,
    qPointer,gPointer,Typed.prepare,Config.layout,TileShape.indexToList,Nat.add_assoc]
  refine ⟨?_,?_,?_⟩
  · intro i j hi hj
    simpa [Nat.add_assoc] using query_bound c a bounds cap "dq" (Or.inr (Or.inr (Or.inl rfl))) _ _ hi hj
  · intro i j hi hj
    simpa [Nat.add_assoc] using query_bound c a bounds cap "dk" (Or.inr (Or.inr (Or.inr rfl))) _ _ hi hj
  · intro i hi
    simpa [Nat.add_assoc] using output_gate_bound c a bounds cap _ hi


#axiomsClean actual_entry_suffix
#axiomsClean actual_body_suffix
#axiomsClean actual_post_suffix
#axiomsClean actual_address_setup_safe
#axiomsClean actual_entry_loads_safe
#axiomsClean actual_body_safe
#axiomsClean actual_calculate_safe
#axiomsClean actual_stores_safe
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
