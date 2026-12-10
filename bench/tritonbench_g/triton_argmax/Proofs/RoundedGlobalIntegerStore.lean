import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalConvert
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source Formats
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

def intTail (kind : IntegerKind) (X V : RegionName) (I : Region .int) (block : Nat) (wide : Bool) :=
  (JITSource.argmax_kernel_1_repairedKernel X V I (JITInteger.sourceType kind) block wide).surfaceBody.drop 17

def intCell (kind : IntegerKind) (x : ℝ) : Cell Ext :=
  match kind with
  | .i8 | .i16 | .i32 | .i64 => .mk .int (trunc x)
  | .u8 | .u16 | .u32 | .u64 => .mk .nat ⌊x⌋.toNat
  | .boolean => .mk .bool (decide (trunc x ≠ 0))

theorem intTail_run (rd : Rounding) (plans : Plans) (kind : IntegerKind) (X V : RegionName) (I : Region .int)
    (block : Nat) (wide : Bool) (t : State Ext) (v i : Nat) (idx : Int) (x z : ℝ)
    (mid : t.regs .ptr [] "mid_value_ptr"=some (fun _=>(V,v)))
    (index : t.regs .ptr [] "max_index_ptr"=some (fun _=>(Region.cast I,i)))
    (winner : t.regs .int [] "max_index"=some (fun _=>idx))
    (raw : t.regs .real [] "max_val"=some (fun _=>.fin x))
    (hz : clamp rd kind.lower kind.upper (.fin x)=.fin z)
    (signed : kind.signed=Bool.true → -(2:ℤ)^(kind.bits-1)≤trunc z ∧ trunc z<(2:ℤ)^(kind.bits-1))
    (unsigned : kind.signed=Bool.false → 0≤z ∧ ⌊z⌋.toNat<2^kind.bits) :
    ∃ u,run (GModel rd plans) (intTail kind X V I block wide) t=some u ∧
      u.mem=((t.write V v (intCell kind z)).write (Region.cast I) i (.mk .int idx)).mem := by
  cases kind <;> cases wide
  all_goals
    simp [IntegerKind.signed,IntegerKind.bits] at signed unsigned
  all_goals
    simp [intTail,JITInteger.sourceType,JITSource.argmax_kernel_1_repairedKernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,raw,State.setReg_same,State.setReg_ne_name,mid,index,winner,
      GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,binaryExact,numericEq,Ext.eq,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,collectValues?,TileShape.allIndices,FP.Structural.store,State.write_regs,State.setReg_mem,Region.cast,intCell,trunc]
  all_goals simp [clamp,rounded,IntegerKind.lower,IntegerKind.upper,IntegerKind.gap,IntegerKind.exponent,IntegerKind.signed,IntegerKind.bits] at hz
  all_goals try simp [trunc] at signed unsigned
  all_goals try simp [hz,signed,unsigned,State.write_regs,State.setReg_ne_name,State.setReg_mem,mid,index,winner,bop,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals try rfl
#axiomsClean intTail_run
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
