import bench.tritonbench_g.attention_kernel.Proofs.RoundedConnection
namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source Whole Machine
open FP.Structural.Safety IOSafety
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false
theorem actual_entry_safe (A : Algebra Ext) (p : Parameters) (s : State Ext)
    (bounds : RegionName → Nat) (hb : Bounds p s bounds) :
    traceSafeList A bounds (parts p).before s := by
  have hq:=hb.query
  have hbi:=hb.bias
  rcases p with ⟨storage,Q,K,V,Bias,Out,q,k,v,bias,o,batches,heads,length,dim,bm,bn,scale⟩
  cases storage
  all_goals
    simp only [parts,partsAs,kernelAs,TypedSource.repaired,TypedSource.FP16.repaired,TypedSource._fwd_kernel_alignedKernel,TypedSource._fwd_kernel_aligned_candidateKernel,TypedSource.Storage.float,TypedSource.BF16.repaired,
      ComputeKernel.surfaceBody,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
      String.reduceEq,beq_self_eq_true,↓reduceIte]
    simp only [traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold]
    simp only [safeBlockPtr2]
    simp [safeOp_unfold,addressSafe_unfold,maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,
      engine,withDot,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
      numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
      TileShape.axisDim,Region.cast,State.setReg,
      Broadcast.leftIndex,Broadcast.rightIndex,TileShape.indexToList,Nat.add_assoc]
  all_goals
    constructor
    · intro i j hi
      change (decide (s.pids 0*bm+i.val<length) && Bool.true)=Bool.true at hi
      simp only [Bool.and_true,decide_eq_true_eq] at hi
      simp only [source_base_int]
      simp only [Int.toNat_natCast]
      simpa [base,Nat.add_assoc] using hq _ hi j.val j.isLt
    · intro i j hi
      have hrow : (s.pids 0:Int)*(bm:Int)+(i.val:Int)<(length:Int) := hi
      have hn : s.pids 0*bm+i.val<length := (source_row_lt _ _ _ _).mp hrow
      simp only [source_base_int]
      rw [source_bias_offset]
      simpa [base,Nat.add_assoc] using hbi _ hn (j.val%64+64)
        (by have:=Nat.mod_lt j.val (by decide : 0<64);omega)


theorem actual_post_safe (A M : Algebra Ext) (p : Parameters)
    (initial current : State Ext) (row : Nat) (a : Acc p Ext)
    (ctx : Context M p initial row a current)
    (bounds : RegionName → Nat) (hb : Bounds p initial bounds) :
    traceSafeList A bounds (parts p).after current := by
  have hout:=hb.output
  rcases p with ⟨storage,Q,K,V,Bias,Out,q,k,v,bias,o,batches,heads,length,dim,bm,bn,scale⟩
  cases storage
  all_goals
    simp only [parts,partsAs,kernelAs,TypedSource.repaired,TypedSource.FP16.repaired,TypedSource._fwd_kernel_alignedKernel,TypedSource._fwd_kernel_aligned_candidateKernel,TypedSource.Storage.float,TypedSource.BF16.repaired,
      ComputeKernel.surfaceBody,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
      String.reduceEq,beq_self_eq_true,↓reduceIte]
    simp only [traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold]
    simp only [safeBlockPtr2]
    simp [safeOp_unfold,safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,
      engine,withDot,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
      numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
      TileShape.axisDim,Region.cast,State.setReg,
      ctx.startM,ctx.outputOffset,ctx.normalizer,ctx.value,
      Broadcast.leftIndex,Broadcast.rightIndex,TileShape.indexToList,Nat.add_assoc]
    constructor
    · intro i j hi
      change (decide (initial.pids 0*bm+i.val<length) && Bool.true)=Bool.true at hi
      simp only [Bool.and_true,decide_eq_true_eq] at hi
      simpa [base,Nat.add_assoc] using hout _ hi j.val j.isLt
    · split <;> trivial

#axiomsClean actual_entry_safe
#axiomsClean actual_post_safe
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
