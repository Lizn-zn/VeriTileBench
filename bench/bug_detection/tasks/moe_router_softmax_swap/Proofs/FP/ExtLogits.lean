import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtUniform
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
set_option maxRecDepth 23000
set_option maxHeartbeats 8500000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def logitValues (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [16,128] :=
  fun t=>(model rest).cast p32 .real .real (dot32 (widenX (model rest) mem)
    (fun i=>(model rest).cast p32 .real .real (routerValues (model rest) mem i)) t)

structure LogitsReady (rest : Algebra Ext) (s : State Ext) : Prop where
  axes : Axes s
  x : s.regs .bf16 [16,2048] "x"=some (xValues s.mem)
  logit : s.regs .real [16,128] "logits"=some (logitValues rest s.mem)

def logitStage (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    {t : State Ext // run (model rest) logitsCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [logitsCode,VeriTile.Triton.FP.MoETopKRenorm.scoreCode,
    VeriTile.Triton.FP.MoETopKRenorm.program,VeriTile.Triton.FP.MoETopKRenorm.source,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.tokens,ready.hidden,ready.experts,
    VeriTile.Triton.FP.MoETopKRenorm.OnExt.dot32_available]
  rfl

theorem logit_memory (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    (logitStage rest s ready).val.mem=s.mem := rfl

theorem logit_registers (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    LogitsReady rest (logitStage rest s ready).val := by
  constructor
  · constructor <;> simp [logitStage,State.setReg,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]
  · simp [logitStage,State.setReg,xValues,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,bop] <;> rfl
  · simp [logitStage,State.setReg,logitValues,xValues,widenX,routerValues,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,bop,Function.comp_apply] <;> rfl

theorem logit_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hr : 262144≤bounds "router") (s : State Ext) (ready : Axes s) :
    Safety.traceSafeList (model rest) bounds logitsCode s := by
  simp [logitsCode,VeriTile.Triton.FP.MoETopKRenorm.scoreCode,
    VeriTile.Triton.FP.MoETopKRenorm.program,VeriTile.Triton.FP.MoETopKRenorm.source,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokens,ready.hidden,ready.experts,VeriTile.Triton.FP.MoETopKRenorm.OnExt.dot32_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hr)

open VeriTile.Bench.RoundedExt.Exact in
theorem exact_logit (rest : Algebra Ext) (mem : RegionName→Nat→Cell Ext)
    (token : ∀ i, mem "x" i=Cell.mk .bf16 (value16 (xWord i)))
    (router : ∀ i, mem "router" i=Cell.mk .real (value32 (routerWord i))) :
    logitValues rest mem = fun _ => value32 shiftedLogit := by
  funext t
  rcases t with ⟨row,col,restIndex⟩
  cases restIndex
  have a (i : Fin 2048) : widenX (model rest) mem (row,i,PUnit.unit) =
      Ext.fin (if (row.val*2048+i.val)%2048=0 then 1 else 0) := by
    simp only [widenX,xValues,token,read_word,xWord]
    split_ifs <;> exact back_cast _ _ _ _
  have b (i : Fin 2048) : (model rest).cast p32 .real .real (routerValues (model rest) mem (i,col,PUnit.unit)) =
      Ext.fin 0 := by
    simp only [routerValues,router,read_word,routerWord]
    exact (congrArg (back.cast p32 .real .real) (back_load 0)).trans (back_cast _ _ _ _)
  have out := dot32_fin (widenX (model rest) mem)
    (fun i=>(model rest).cast p32 .real .real (routerValues (model rest) mem i)) row col _ (fun _=>0) a b
  simp only [mul_zero,Finset.sum_const_zero] at out
  show (model rest).cast p32 .real .real (dot32 (widenX (model rest) mem)
    (fun i=>(model rest).cast p32 .real .real (routerValues (model rest) mem i)) (row,col,PUnit.unit))=_
  rw [out]
  exact back_cast _ _ _ _

end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
