import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalFirst
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

theorem prefix_safe (rd : Rounding) (plans : Plans) (s : State Ext) (dtype : SourceDType)
    (X V : RegionName) (I : Region .int) (size block base : Nat) (index64 : Bool) (positive : 0<block)
    (bounds : RegionName→Nat) (input : ∀ i<size,i<bounds X) (sel : firstIndex rd plans s X size block base positive<bounds X) :
    Safety.traceSafeList (GModel rd plans) bounds (globalPrefix dtype X V I block index64) (JITStage1.arguments s size base) := by
  rw [prefix_dtype]
  cases index64 <;>
    simp [globalPrefix,JITSource.argmax_kernel_1_repairedKernel,JITStage1.arguments,ComputeKernel.surfaceBody,
      Safety.traceSafeList_cons,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,
      TileShape.axisDim,positive,Nat.ne_of_gt positive,TileShape.insertAxisIndex,TileShape.eraseAxis,
      ofFloat,toFloat,bop,numeric,numericLt,numericEq,natLt,TileShape.discreteMaximum,TileShape.discreteIntArgMax,
      Option.bind,FP.Structural.store,Region.cast,-Nat.cast_add,-Nat.cast_mul,←Int.natCast_add,←Int.natCast_mul]
  all_goals try simp only [← apply_ite (fun n : Nat => (n : Int)), ← Int.natCast_add, Int.toNat_natCast,State.write,State.setReg_mem]
  all_goals refine ⟨fun _ hi=>input _ hi,?_⟩
  all_goals simpa [firstIndex,loadGlobal,Dim.selected,Dim.flag,Dim.clean,GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,bop,Broadcast.leftIndex,Broadcast.rightIndex] using sel

theorem floatTail_safe (rd : Rounding) (plans : Plans) (kind : TypedScratch.Kind) (X V : RegionName) (I : Region .int)
    (block : Nat) (wide : Bool) (t : State Ext) (v i : Nat) (idx : Int) (x : Ext) (bounds : RegionName→Nat)
    (mid : t.regs .ptr [] "mid_value_ptr"=some (fun _=>(V,v)))
    (index : t.regs .ptr [] "max_index_ptr"=some (fun _=>(Region.cast I,i)))
    (winner : t.regs .int [] "max_index"=some (fun _=>idx))
    (selected : t.regs .real [] "stored_value"=some (fun _=>x))
    (hV : v<bounds V) (hI : i<bounds (Region.cast I)) :
    Safety.traceSafeList (GModel rd plans) bounds (floatTail kind X V I block wide) t := by
  have hI' : i<bounds {name:=I.name} := hI
  cases kind <;> cases wide <;>
    simp [floatTail,JITStage1.floatingType,JITSource.argmax_kernel_1_repairedKernel,ComputeKernel.surfaceBody,Safety.traceSafeList_cons,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,selected,mid,index,winner,
      GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,ofFloat,toFloat,FP.Structural.store,State.write_regs,Region.cast,floatCell,hV,hI,hI']

theorem intTail_safe (rd : Rounding) (plans : Plans) (kind : Formats.IntegerKind) (X V : RegionName) (I : Region .int)
    (block : Nat) (wide : Bool) (t : State Ext) (v i : Nat) (idx : Int) (x z : ℝ) (bounds : RegionName→Nat)
    (mid : t.regs .ptr [] "mid_value_ptr"=some (fun _=>(V,v)))
    (index : t.regs .ptr [] "max_index_ptr"=some (fun _=>(Region.cast I,i)))
    (winner : t.regs .int [] "max_index"=some (fun _=>idx))
    (raw : t.regs .real [] "max_val"=some (fun _=>.fin x))
    (hz : clamp rd kind.lower kind.upper (.fin x)=.fin z)
    (signed : kind.signed=Bool.true → -(2:ℤ)^(kind.bits-1)≤trunc z ∧ trunc z<(2:ℤ)^(kind.bits-1))
    (unsigned : kind.signed=Bool.false → 0≤z ∧ ⌊z⌋.toNat<2^kind.bits)
    (hV : v<bounds V) (hI : i<bounds (Region.cast I)) :
    Safety.traceSafeList (GModel rd plans) bounds (intTail kind X V I block wide) t := by
  have hI' : i<bounds {name:=I.name} := hI
  cases kind <;> cases wide
  all_goals simp [Formats.IntegerKind.signed,Formats.IntegerKind.bits] at signed unsigned
  all_goals
    simp [intTail,JITInteger.sourceType,JITSource.argmax_kernel_1_repairedKernel,ComputeKernel.surfaceBody,Safety.traceSafeList_cons,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,raw,State.setReg_same,State.setReg_ne_name,mid,index,winner,
      GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,binaryExact,numericEq,Ext.eq,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,collectValues?,TileShape.allIndices,FP.Structural.store,State.write_regs,State.setReg_mem,Region.cast,intCell,trunc,hV,hI,hI']
  all_goals try simp [clamp,rounded,Formats.IntegerKind.lower,Formats.IntegerKind.upper,Formats.IntegerKind.gap,Formats.IntegerKind.exponent,Formats.IntegerKind.signed,Formats.IntegerKind.bits] at hz
  all_goals try simp [trunc] at signed unsigned
  all_goals try simp [hz,signed,unsigned,State.write_regs,State.setReg_ne_name,State.setReg_mem,mid,index,winner,bop,Broadcast.leftIndex,Broadcast.rightIndex,hV,hI,hI']
#axiomsClean prefix_safe
#axiomsClean floatTail_safe
#axiomsClean intTail_safe
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
