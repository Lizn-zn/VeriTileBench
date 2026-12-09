import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtLogits
import bench.support.FP.PortTable
import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtUniform

namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.RouterSoftmaxSwap (logitsCode sigmoidCode softmaxCode)
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 11000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def uniformLogits : Values Ext .real [16,128] := fun _=>value32 shiftedLogit

def lastScore := VeriTile.Triton.FP.MoETopKRenorm.scoreCode.drop 4

def selection (candidate : Bool) : List ComputeStmt :=
  (if candidate then softmaxCode else sigmoidCode) ++ lastScore

def finishRoute :=
  [VeriTile.Triton.FP.MoETopKRenorm.routingStmt] ++
    (VeriTile.Triton.FP.MoETopKRenorm.probabilityCode Bool.false ++
      ([VeriTile.Triton.FP.MoETopKRenorm.expertStmt] ++ VeriTile.Triton.FP.MoETopKRenorm.sharedCode))

theorem actual_sections (candidate : Bool) :
    (if candidate then VeriTile.Bench.BugDetection.moe_router_softmax_swap.Kernels.candidate
      else VeriTile.Bench.BugDetection.moe_router_softmax_swap.Kernels.original).surfaceBody =
      VeriTile.Triton.FP.MoETopKRenorm.setupCode ++
      (logitsCode ++ (selection candidate ++ finishRoute)) := by cases candidate <;> rfl

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact in
theorem same_max (rest : Algebra Ext) :
    (model rest).reduceMax p32 (shape:=[16,128]) 1 Bool.true uniformLogits =
      fun _=>value32 shiftedLogit := by
  funext i
  show pickFold Ext.maxNum Ext.negInf ((List.finRange (127+1)).map fun _ => Ext.fin 0) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (Ext.fin 0) _ = _
  apply foldl_max_zero
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  exact Or.inl rfl

def totalExponentials : Ext := Ext.fin (∑ _k : Fin 128, (1:ℝ))

open VeriTile.Bench.RoundedExt.Exact in
theorem sum_ones (rest : Algebra Ext) :
    (model rest).reduceSum p32 (shape:=[16,128]) 1 Bool.true (fun _=>value32 one32) =
      fun _=>value32 totalExponentials := by
  funext i
  exact sum_row _ _ (fun _ => 1) fun _ => rfl

open VeriTile.Bench.RoundedExt.Exact in
theorem shift_word (rest : Algebra Ext) :
    (model rest).binary p32 .real .sub (value32 shiftedLogit) (value32 shiftedLogit)=value32 zero32 := by
  rw [show (model rest).binary p32 .real .sub (Ext.fin 0) (Ext.fin 0) = Ext.fin (0 + -0) from back_sub _ _ _ _]
  simp

theorem zero_exp (rest : Algebra Ext) :
    (model rest).unary p32 .exp (value32 zero32)=value32 one32 :=
  VeriTile.Bench.RoundedExt.Exact.back_exp_zero

open VeriTile.Bench.RoundedExt.Exact in
theorem final_score (rest : Algebra Ext) :
    (model rest).binary p32 .real .div (value32 one32) (value32 totalExponentials)=uniformScore Bool.true := by
  have total : (∑ _k : Fin 128, (1:ℝ)) = 128 := by simp
  have nz : (∑ _k : Fin 128, (1:ℝ)) ≠ 0 := by rw [total]; norm_num
  show back.binary p32 .real .div (Ext.fin 1) (Ext.fin (∑ _k : Fin 128, (1:ℝ))) = _
  rw [back_div _ _ _ _ nz, total]
  simp [uniformScore, scoreReal]

theorem negative_sigmoid (rest : Algebra Ext) :
    (model rest).unary p32 .sigmoid (value32 shiftedLogit)=uniformScore Bool.false := by
  rw [show (model rest).unary p32 .sigmoid (value32 shiftedLogit) = value32 half32 from sigmoid_zero rest]
  simp [uniformScore, scoreReal]

def selectedState (rest : Algebra Ext) (candidate : Bool) (s : State Ext)
    (ready : s.regs .real [16,128] "logits" = some uniformLogits) :
    {t : State Ext // run (model rest) (selection candidate) s=some t} := by
  cases candidate
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [selection,softmaxCode,sigmoidCode,lastScore,
      VeriTile.Triton.FP.MoETopKRenorm.scoreCode,VeriTile.Triton.FP.MoETopKRenorm.program,
      VeriTile.Triton.FP.MoETopKRenorm.source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
      VeriTile.Bench.BugDetection.moe_router_softmax_swap.Kernels.candidate,
      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
      Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
      Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,TileShape.allIndices,ready]
    rfl


theorem selected_memory (rest : Algebra Ext) (candidate : Bool) (s : State Ext)
    (ready : s.regs .real [16,128] "logits" = some uniformLogits) :
    (selectedState rest candidate s ready).val.mem=s.mem := by cases candidate <;> rfl

theorem selected_registers (rest : Algebra Ext) (candidate : Bool) (s : State Ext)
    (input : LogitsReady rest s) (ready : s.regs .real [16,128] "logits" = some uniformLogits) :
    RoutingRegisters (selectedState rest candidate s ready).val (fun _=>uniformScore candidate) := by
  cases candidate <;> constructor
  case false.axes | true.axes =>
    constructor <;> simp [selectedState,State.setReg,
      input.axes.tokens,input.axes.hidden,input.axes.experts,input.axes.slots,input.axes.intermediate]
  case false.x | true.x =>
    simp [selectedState,State.setReg,input.x]
  case false.lanes =>
    simp [selectedState,State.setReg]
    funext i
    simp [uniformLogits,Function.comp_apply,negative_sigmoid,uniformScore]
  case true.lanes =>
    simp [selectedState,State.setReg]
    erw [same_max rest]
    have exponents :
        (model rest).unary p32 .exp ∘
          (bop ((model rest).binary p32 .real .sub) (out := [16,128])
             Broadcast.nil.consR.consSame uniformLogits (fun _=>value32 shiftedLogit)) =
        (fun _=> value32 one32) := by
      funext i
      simp only [Function.comp_apply,bop,Broadcast.leftIndex,Broadcast.rightIndex,uniformLogits,
        shift_word,zero_exp]
    erw [exponents,sum_ones rest]
    funext i
    simp [bop,Broadcast.leftIndex,Broadcast.rightIndex,final_score,uniformScore]

theorem selected_safe (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName→Nat)
    (s : State Ext) (ready : s.regs .real [16,128] "logits" = some uniformLogits) :
    Safety.traceSafeList (model rest) bounds (selection candidate) s := by
  cases candidate <;>
    simp [selection,softmaxCode,sigmoidCode,lastScore,
      VeriTile.Triton.FP.MoETopKRenorm.scoreCode,VeriTile.Triton.FP.MoETopKRenorm.program,
      VeriTile.Triton.FP.MoETopKRenorm.source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
      VeriTile.Bench.BugDetection.moe_router_softmax_swap.Kernels.candidate,
      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
      Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
      Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,TileShape.allIndices,ready,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
      Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive]


end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
