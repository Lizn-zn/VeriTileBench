import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalFirst
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

def floatSecondLoad (rd : Rounding) (plans : Plans) (kind : TypedScratch.Kind) (s : State Ext)
    (V : RegionName) (size block : Nat) (lane : Fin block) : Ext :=
  match kind with
  | .fp16 => if lane.val<size then (s.mem V lane.val).read .fp16 else .negInf
  | .bf16 => if lane.val<size then (s.mem V lane.val).read .bf16 else .negInf
  | .fp32 => (GModel rd plans).fp32Load (if lane.val<size then (s.mem V lane.val).read .real else .negInf)
  | .fp64 => if lane.val<size then (s.mem V lane.val).read .real else .negInf

def orderedLane (rd : Rounding) (kind : TypedScratch.Kind) {n : Nat} (v : Fin n→Ext) (i : Fin n) : Ext :=
  if kind=.bf16 then rd.apply none (some .fp32) .real (Dim.clean v i) else Dim.clean v i

def floatSecondIndex (rd : Rounding) (plans : Plans) (kind : TypedScratch.Kind) (s : State Ext)
    (V : RegionName) (size block : Nat) (positive : 0<block) : Nat :=
  let v:=floatSecondLoad rd plans kind s V size block
  if ∃ i,0<Dim.flag v i then TileShape.leftmostIntArgMax (Dim.flag v) else
    ((List.finRange block).map (orderedLane rd kind v)).findIdx?
      (fun z=>z.eq (pickFold Ext.maxNum .nan ((List.finRange block).map (orderedLane rd kind v)))) |>.getD 0

theorem floatSecond_lt (rd : Rounding) (plans : Plans) (kind : TypedScratch.Kind) (s : State Ext)
    (V : RegionName) (size block : Nat) (positive : 0<block) :
    floatSecondIndex rd plans kind s V size block positive<block := by
  unfold floatSecondIndex
  dsimp only
  split
  · exact int_argmax_lt positive _
  · generalize hh : ((List.finRange block).map (orderedLane rd kind (floatSecondLoad rd plans kind s V size block))).findIdx?
      (fun z=>z.eq (pickFold Ext.maxNum .nan ((List.finRange block).map (orderedLane rd kind (floatSecondLoad rd plans kind s V size block))))) = ans
    cases ans with
    | none=>exact positive
    | some j=>
      obtain ⟨hj,_,_⟩:=List.findIdx?_eq_some_iff_getElem.mp hh
      simpa using hj

theorem floatSecond_run (rd : Rounding) (plans : Plans) (kind : TypedScratch.Kind) (s : State Ext)
    (V : RegionName) (I O : Region .int) (size block : Nat) (positive : 0<block) :
    ∃ t, exec (GModel rd plans) (JITSource.argmax_kernel_2_repairedKernel V I O (JITStage1.floatingType kind) block)
      (s.setReg "mid_size" .int [] (fun _=>(size:Int)))=some t ∧
      t.mem=(s.write (Region.cast O) 0 (.mk .int ((s.mem (Region.cast I) (floatSecondIndex rd plans kind s V size block positive)).read .int))).mem := by
  cases kind <;>
    simp [JITStage1.floatingType,JITSource.argmax_kernel_2_repairedKernel,ComputeKernel.surfaceBody,FP.Structural.exec,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,
      GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,
      TileShape.axisDim,positive,Nat.ne_of_gt positive,TileShape.insertAxisIndex,TileShape.eraseAxis,
      ofFloat,toFloat,bop,numeric,numericLt,numericEq,natLt,TileShape.discreteMaximum,TileShape.discreteIntArgMax,
      Dim.selected,Dim.flag,Dim.clean,floatSecondIndex,floatSecondLoad,orderedLane,Option.bind,FP.Structural.store,TileShape.allIndices,Region.cast,
      -Nat.cast_add,-Nat.cast_mul,←Int.natCast_add,←Int.natCast_mul]
  all_goals try simp only [State.write,State.setReg_mem,←apply_ite (fun n : Nat=>(n:Int)),Int.toNat_natCast]
  all_goals try simp [State.setReg_mem,Broadcast.leftIndex,Broadcast.rightIndex,bop,Dim.flag,Dim.clean,floatSecondLoad,orderedLane,Rounding.apply]
  all_goals try rfl

theorem floatSecond_safe (rd : Rounding) (plans : Plans) (kind : TypedScratch.Kind) (s : State Ext)
    (V : RegionName) (I O : Region .int) (size block : Nat) (positive : 0<block) (bounds : RegionName→Nat)
    (values : ∀ i,i<size→i<bounds V) (window : block≤bounds (Region.cast I)) (output : 0<bounds (Region.cast O)) :
    TraceSafe (GModel rd plans) bounds (JITSource.argmax_kernel_2_repairedKernel V I O (JITStage1.floatingType kind) block)
      (s.setReg "mid_size" .int [] (fun _=>(size:Int))) := by
  have sel := lt_of_lt_of_le (floatSecond_lt rd plans kind s V size block positive) window
  cases kind <;>
    simp [TraceSafe,JITStage1.floatingType,JITSource.argmax_kernel_2_repairedKernel,ComputeKernel.surfaceBody,Safety.traceSafeList_cons,
      Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,
      GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,
      TileShape.axisDim,positive,Nat.ne_of_gt positive,TileShape.insertAxisIndex,TileShape.eraseAxis,
      ofFloat,toFloat,bop,numeric,numericLt,numericEq,natLt,TileShape.discreteMaximum,TileShape.discreteIntArgMax,
      Dim.selected,Dim.flag,Dim.clean,floatSecondIndex,orderedLane,floatSecondLoad,Option.bind,FP.Structural.store,TileShape.allIndices,Region.cast,
      -Nat.cast_add,-Nat.cast_mul,←Int.natCast_add,←Int.natCast_mul] at sel ⊢
  all_goals try simp only [State.write,State.setReg_mem,←apply_ite (fun n : Nat=>(n:Int)),Int.toNat_natCast]
  all_goals refine ⟨fun _ hi=>values _ hi,?_,output⟩
  all_goals simpa [State.setReg_mem,Broadcast.leftIndex,Broadcast.rightIndex,bop,Dim.flag,Dim.clean,floatSecondLoad,orderedLane,Rounding.apply] using sel
#axiomsClean floatSecond_run
#axiomsClean floatSecond_safe
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
