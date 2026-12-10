import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedDotBridge

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Safety
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 40000
set_option linter.unusedSimpArgs false

private abbrev a (add : Bool) := abi .w32 .w32 .w32 add
private abbrev A (r : Rounding) (plans : Plans) := model r plans
private abbrev B (r : Rounding) (plans : Plans) := adapted r plans

private def Cong (r : Rounding) (plans : Plans) (code : List ComputeStmt) : Prop :=
  ∀ s,run (A r plans) code s=run (B r plans) code s ∧
    ∀ bounds,traceSafeList (A r plans) bounds code s ↔ traceSafeList (B r plans) bounds code s

private theorem conc (r : Rounding) (plans : Plans) (c d : List ComputeStmt)
    (hc : Cong r plans c) (hd : Cong r plans d) : Cong r plans (c++d) := by
  intro s
  exact append_backend_congruence (A r plans) (B r plans) c d (fun t=>(hc t).1) (fun t=>(hd t).1)
    (fun bounds t=>(hc t).2 bounds) (fun bounds t=>(hd t).2 bounds) s

private theorem prelude (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs) :
    Cong r plans (SourceParts.prelude (a add) p) := by
  intro s
  constructor
  · rw [SourcePrelude.run_prelude,SourcePrelude.run_prelude]
  · intro bounds
    cases add <;>
      simp [SourceParts.prelude,SourceParts.outer,a,abi,kernel,sourceFace,sourceHalfSingle323232,
        Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
        Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
        Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
        Safety.maskActive_unfold,evalOffsets,evalDeltas,
        run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,
        natLt,numericLt,integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,State.setReg,
        A,B,adapted,SourceBody.install]

private theorem activePrelude (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs) :
    Cong r plans (SourceParts.activePrelude (a add) p) := by
  intro s
  cases add <;> constructor
  all_goals try intro bounds
  all_goals
    simp (maxSteps := 1600000) [SourceParts.activePrelude,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
      SourceParts.thenBody,SourceParts.outer,a,abi,kernel,sourceFace,sourceHalfSingle323232,
      Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,evalOffsets,evalDeltas,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,
      natLt,numericLt,integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,State.setReg,
      A,B,adapted,SourceBody.install]

private theorem suffix (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs) :
    Cong r plans (SourceParts.suffix (a add) p) := by
  intro s
  cases add <;> constructor
  all_goals try intro bounds
  all_goals
    simp (maxSteps := 1600000) [SourceParts.suffix,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
      SourceParts.thenBody,SourceParts.outer,a,abi,kernel,sourceFace,sourceHalfSingle323232,
      Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,evalOffsets,evalDeltas,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,
      natLt,numericLt,integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,store,State.setReg,
      A,B,adapted,SourceBody.install]

private theorem candidateSuffix (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs) :
    Cong r plans (ByteSeparated.IndexPair.suffix add p) := by
  intro s
  cases add <;> constructor
  all_goals try intro bounds
  all_goals
    simp (maxSteps := 1600000) [ByteSeparated.IndexPair.suffix,ByteSeparated.IndexPair.active,
      ByteSeparated.IndexPair.abi,ByteSeparated.IndexReuse.kernel,ByteSeparated.IndexReuse.sourceFace,
      ByteSeparated.IndexReuse.sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_index_reuseKernel,
      SourceParts.thenBody,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,evalOffsets,evalDeltas,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,bop,
      natLt,numericLt,integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,store,State.setReg,
      A,B,adapted,SourceBody.install]


private theorem loop_congr (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs) :
    Cong r plans [.forRangeInt "k" (SourceParts.loopParts (a add) p).start
      (SourceParts.loopParts (a add) p).stop (SourceParts.loopParts (a add) p).stride (SourceParts.body (a add) p)] := by
  intro s
  have h (start stop : Int) (stride : Nat) :=
    rangeInt_backend_congruence (A r plans) (B r plans) "k" start stop stride
      (SourceParts.body (a add) p)
      (body_run r plans .w32 .w32 .w32 add p)
      (fun bounds t=>body_safe r plans .w32 .w32 .w32 add p t bounds) s
  -- The loop bounds only read integer registers; both interpreters evaluate identically.
  let parts := SourceParts.loopParts (a add) p
  have e1 : evalOp (A r plans) none parts.start s=evalOp (B r plans) none parts.start s := by
    cases add <;>
      simp [parts,a,abi,SourceParts.loopParts,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
        SourceParts.thenBody,SourceParts.outer,Source.intRange?,kernel,sourceFace,sourceHalfSingle323232,
        Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
        evalOp_unfold,evalExpr,evalComputeOp,Option.bind,numeric,bop,numericLt,integralFloorDiv,integralMod,
        A,B,adapted,SourceBody.install]
  have e2 : evalOp (A r plans) none parts.stop s=evalOp (B r plans) none parts.stop s := by
    cases add <;>
      simp [parts,a,abi,SourceParts.loopParts,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
        SourceParts.thenBody,SourceParts.outer,Source.intRange?,kernel,sourceFace,sourceHalfSingle323232,
        Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
        evalOp_unfold,evalExpr,evalComputeOp,Option.bind,numeric,bop,numericLt,integralFloorDiv,integralMod,
        A,B,adapted,SourceBody.install]
  have e3 : evalOp (A r plans) none parts.stride s=evalOp (B r plans) none parts.stride s := by
    cases add <;>
      simp [parts,a,abi,SourceParts.loopParts,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
        SourceParts.thenBody,SourceParts.outer,Source.intRange?,kernel,sourceFace,sourceHalfSingle323232,
        Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
        evalOp_unfold,evalExpr,evalComputeOp,Option.bind,numeric,bop,numericLt,integralFloorDiv,integralMod,
        A,B,adapted,SourceBody.install]
  have safeBounds (bounds : RegionName→Nat) :
      (safeOp (A r plans) none bounds s parts.start ↔ safeOp (B r plans) none bounds s parts.start) ∧
      (safeOp (A r plans) none bounds s parts.stop ↔ safeOp (B r plans) none bounds s parts.stop) ∧
      (safeOp (A r plans) none bounds s parts.stride ↔ safeOp (B r plans) none bounds s parts.stride) := by
    cases add <;>
      simp [parts,a,abi,SourceParts.loopParts,SourceParts.active,SourceParts.afterTile,SourceParts.afterLength,
        SourceParts.thenBody,SourceParts.outer,Source.intRange?,kernel,sourceFace,sourceHalfSingle323232,
        Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
        safeOp_unfold,evalOp_unfold,evalExpr,evalComputeOp,Option.bind,numeric,bop,numericLt,integralFloorDiv,integralMod,
        A,B,adapted,SourceBody.install]
  change run (A r plans) [.forRangeInt "k" parts.start parts.stop parts.stride (SourceParts.body (a add) p)] s = _ ∧ _
  constructor
  · simp only [run,step,e1,e2,e3]
    cases hs:evalOp (B r plans) none parts.start s <;>
      cases he:evalOp (B r plans) none parts.stop s <;>
      cases hd:evalOp (B r plans) none parts.stride s <;> simp [Option.bind,hs,he,hd,h]
  · intro bounds
    have hb := safeBounds bounds
    change traceSafeList (A r plans) bounds [.forRangeInt "k" parts.start parts.stop parts.stride (SourceParts.body (a add) p)] s ↔ _
    simp only [traceSafeList_unfold,stepSafe_unfold,step,e1,e2,e3,hb.1,hb.2.1,hb.2.2]
    cases hs:evalOp (B r plans) none parts.start s <;>
      cases he:evalOp (B r plans) none parts.stop s <;>
      cases hd:evalOp (B r plans) none parts.stride s <;> simp [Option.bind,hs,he,hd,h]
    all_goals first | rfl | intro _; rfl

private theorem active_congr (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs) :
    Cong r plans (SourceParts.active (a add) p) := by
  rw [SourceExecution.active_split]
  apply conc
  · exact conc r plans _ _ (activePrelude r plans add p) (loop_congr r plans add p)
  · exact suffix r plans add p

private theorem active_candidate_congr (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs) :
    Cong r plans (ByteSeparated.IndexPair.active add p) := by
  rw [ByteSeparated.IndexPair.active_split]
  apply conc
  · exact conc r plans _ _ (activePrelude r plans add p) (loop_congr r plans add p)
  · exact candidateSuffix r plans add p



private theorem if_congr (r : Rounding) (plans : Plans) (cond : Op .bool []) (body : List ComputeStmt)
    (ev : ∀ s, evalOp (A r plans) none cond s=evalOp (B r plans) none cond s)
    (safe : ∀ bounds s, safeOp (A r plans) none bounds s cond ↔ safeOp (B r plans) none bounds s cond)
    (hc : Cong r plans body) : Cong r plans [.ifThen cond body] := by
  intro s
  have e := ev s
  have runeq := (hc s).1
  constructor
  · simp only [run,step,e]
    cases h : evalOp (B r plans) none cond s with
    | none=>rfl
    | some v=>simp [Option.bind,h,runeq]
  · intro bounds
    have hs := safe bounds s
    have bodySafe := (hc s).2 bounds
    simp only [traceSafeList_cons,traceSafeList_nil,implies_true,forall_const,and_true,stepSafe_unfold,e,hs]
    cases h : evalOp (B r plans) none cond s with
    | none=>simp [Option.bind]
    | some v=>
      by_cases hv : v PUnit.unit=Bool.true
      · simp [Option.bind,hv,runeq,bodySafe]
        try cases (run (B r plans) body s) <;> simp
      · simp [Option.bind,hv]

private theorem guarded_congr (r : Rounding) (plans : Plans) (add : Bool) (p : KernelArgs)
    (code : List ComputeStmt) (hc : Cong r plans code) : Cong r plans (SourceGuards.guarded (a add) p code) := by
  rw [SourceGuards.common]
  unfold SourceGuards.guarded
  apply if_congr
  · intro s
    simp [SourceParts.condition,SourceParts.outer,kernel,primaryHalf,sourceFace,sourceHalfSingle323232,
      Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
      evalOp_unfold,evalExpr,evalComputeOp,ComputeDType.eraseDType,numeric,bop,numericLe,numericLt,numericEq,
      A,B,adapted,SourceBody.install]
  · intro bounds s
    simp [SourceParts.condition,SourceParts.outer,kernel,primaryHalf,sourceFace,sourceHalfSingle323232,
      Pasted._sgmv_expand_slice_kernel_repairedKernel,ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
      safeOp_unfold,evalOp_unfold,evalExpr,evalComputeOp,A,B,adapted,SourceBody.install]
  · apply if_congr
    · intro s
      simp [SourceParts.condition,SourceParts.afterLength,SourceParts.thenBody,SourceParts.outer,kernel,primaryHalf,
        sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
        ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,evalOp_unfold,evalExpr,evalComputeOp,
        ComputeDType.eraseDType,numeric,bop,numericLe,numericLt,numericEq,A,B,adapted,SourceBody.install]
    · intro bounds s
      simp [SourceParts.condition,SourceParts.afterLength,SourceParts.thenBody,SourceParts.outer,kernel,primaryHalf,
        sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
        ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,safeOp_unfold,evalOp_unfold,
        evalExpr,evalComputeOp,A,B,adapted,SourceBody.install]
    · apply conc
      · intro s
        constructor
        · simp [SourceParts.afterTile,SourceParts.afterLength,SourceParts.thenBody,SourceParts.outer,kernel,primaryHalf,
            sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
            ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,run,step,evalOp_unfold,
            evalExpr,evalComputeOp,Option.bind,ComputeDType.eraseDType,numeric,bop,Region.cast,A,B,adapted,SourceBody.install]
        · intro bounds
          simp [SourceParts.afterTile,SourceParts.afterLength,SourceParts.thenBody,SourceParts.outer,kernel,primaryHalf,
            sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
            ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,
            traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
            safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,evalOffsets,evalDeltas,
            run,step,evalOp_unfold,evalExpr,evalComputeOp,Option.bind,ComputeDType.eraseDType,
            numeric,bop,Region.cast,A,B,adapted,SourceBody.install]
      · apply if_congr
        · intro s
          simp [SourceParts.condition,SourceParts.afterTile,SourceParts.afterLength,SourceParts.thenBody,
            SourceParts.outer,kernel,primaryHalf,sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
            ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,evalOp_unfold,evalExpr,evalComputeOp,
            ComputeDType.eraseDType,numeric,bop,numericLe,numericLt,numericEq,A,B,adapted,SourceBody.install]
        · intro bounds s
          simp [SourceParts.condition,SourceParts.afterTile,SourceParts.afterLength,SourceParts.thenBody,
            SourceParts.outer,kernel,primaryHalf,sourceFace,sourceHalfSingle323232,Pasted._sgmv_expand_slice_kernel_repairedKernel,
            ScalarFormat.dtype,LowFormat.scalar,ComputeKernel.surfaceBody,safeOp_unfold,evalOp_unfold,
            evalExpr,evalComputeOp,A,B,adapted,SourceBody.install]
        · exact hc

theorem original_congr (r : Rounding) (plans : Plans) (starts lengths adapters : MetadataWidth)
    (add : Bool) (p : KernelArgs) (s : State Ext) :
    exec (model r plans) (kernel (abi starts lengths adapters add) p) s =
      exec (adapted r plans) (kernel (abi starts lengths adapters add) p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (kernel (abi starts lengths adapters add) p) s ↔
      TraceSafe (adapted r plans) bounds (kernel (abi starts lengths adapters add) p) s := by
  rw [ByteSeparated.IndexPair.original_carrier _ rfl rfl rfl]
  change run (A r plans) (SourceParts.outer (a add) p) s = run (B r plans) (SourceParts.outer (a add) p) s ∧ _
  have hc : Cong r plans (SourceParts.outer (a add) p) := by
    rw [SourceGuards.outer_split]
    exact conc r plans _ _ (prelude r plans add p)
      (guarded_congr r plans add p _ (active_congr r plans add p))
  exact hc s

theorem candidate_congr (r : Rounding) (plans : Plans) (starts lengths adapters : MetadataWidth)
    (add : Bool) (p : KernelArgs) (s : State Ext) :
    exec (model r plans) (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s =
      exec (adapted r plans) (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s ↔
      TraceSafe (adapted r plans) bounds (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s := by
  rw [ByteSeparated.IndexPair.candidate_carrier]
  change run (A r plans) ((ByteSeparated.IndexReuse.kernel (ByteSeparated.IndexPair.abi add) p).surfaceBody) s = _ ∧ _
  have hc : Cong r plans (ByteSeparated.IndexReuse.kernel (ByteSeparated.IndexPair.abi add) p).surfaceBody := by
    rw [ByteSeparated.IndexPair.outer_split]
    exact conc r plans _ _ (prelude r plans add p)
      (guarded_congr r plans add p _ (active_candidate_congr r plans add p))
  exact hc s

#axiomsClean guarded_congr
#axiomsClean original_congr
#axiomsClean candidate_congr
#axiomsClean loop_congr
#axiomsClean active_congr
#axiomsClean active_candidate_congr
#axiomsClean prelude
#axiomsClean activePrelude
#axiomsClean suffix
#axiomsClean candidateSuffix
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
