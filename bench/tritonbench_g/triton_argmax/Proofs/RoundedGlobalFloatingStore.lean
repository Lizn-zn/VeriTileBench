import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalIntegerStore
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

def floatTail (kind : TypedScratch.Kind) (X V : RegionName) (I : Region .int) (block : Nat) (wide : Bool) :=
  (JITSource.argmax_kernel_1_repairedKernel X V I (JITStage1.floatingType kind) block wide).surfaceBody.drop 17

def floatCell (rd : Rounding) (kind : TypedScratch.Kind) (x : Ext) : Cell Ext :=
  match kind with
  | .fp16 => .mk .fp16 (rd.apply none none .fp16 x)
  | .bf16 => .mk .bf16 (rd.apply none none .bf16 x)
  | .fp32 => .mk .real x
  | .fp64 => .mk .real (rd.apply none (some .fp64) .real x)

theorem floatTail_run (rd : Rounding) (plans : Plans) (kind : TypedScratch.Kind) (X V : RegionName) (I : Region .int)
    (block : Nat) (wide : Bool) (t : State Ext) (v i : Nat) (idx : Int) (x : Ext)
    (mid : t.regs .ptr [] "mid_value_ptr"=some (fun _=>(V,v)))
    (index : t.regs .ptr [] "max_index_ptr"=some (fun _=>(Region.cast I,i)))
    (winner : t.regs .int [] "max_index"=some (fun _=>idx))
    (selected : t.regs .real [] "stored_value"=some (fun _=>x)) :
    ∃ u,run (GModel rd plans) (floatTail kind X V I block wide) t=some u ∧
      u.mem=((t.write V v (floatCell rd kind x)).write (Region.cast I) i (.mk .int idx)).mem := by
  cases kind <;> cases wide <;>
    simp [floatTail,JITStage1.floatingType,JITSource.argmax_kernel_1_repairedKernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,selected,mid,index,winner,
      GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,ofFloat,toFloat,FP.Structural.store,State.write_regs,Region.cast,floatCell]
  all_goals try rfl
#axiomsClean floatTail_run
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
