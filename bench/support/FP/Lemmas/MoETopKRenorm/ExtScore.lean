import bench.support.FP.PortTable
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


def scores (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [16,128] :=
  let M := profile rest
  let product := dot32 (widenX M mem) (fun i=>M.cast p32 .real .real (routerValues M mem i))
  fun i=>M.unary p32 .sigmoid (M.cast p32 .real .real (product i))

structure RoutingRegisters (s : State Ext) (remaining : Values Ext .real [16,128]) : Prop where
  axes : Axes s
  x : s.regs .bf16 [16,2048] "x"=some (xValues s.mem)
  lanes : s.regs .real [16,128] "remaining"=some remaining

theorem score_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (r : Fin 16) (c : Fin 128) :
    scores rest mem (r,c,PUnit.unit)=value32 half32 := by
  have left (i : Fin 2048) : widenX (profile rest) mem (r,i,PUnit.unit)=Ext.fin (if i.val=0 then 1 else 0) := by
    simp only [widenX,x_lane mem sample r i]
    split_ifs <;> exact VeriTile.Bench.RoundedExt.Exact.back_cast _ _ _ _
  have right (i : Fin 2048) : (profile rest).cast p32 .real .real
      (routerValues (profile rest) mem (i,c,PUnit.unit))=Ext.fin 0 := by
    rw [router_lane rest mem sample (i,c,PUnit.unit)]
    exact VeriTile.Bench.RoundedExt.Exact.back_cast _ _ _ _
  have out := dot32_fin (widenX (profile rest) mem)
    (fun i=>(profile rest).cast p32 .real .real (routerValues (profile rest) mem i)) r c
    (fun i=>if i.val=0 then 1 else 0) (fun _=>0) left right
  simp only [mul_zero,Finset.sum_const_zero] at out
  show (profile rest).unary p32 .sigmoid ((profile rest).cast p32 .real .real (dot32 (widenX (profile rest) mem)
      (fun i=>(profile rest).cast p32 .real .real (routerValues (profile rest) mem i)) (r,c,PUnit.unit)))=_
  rw [out,VeriTile.Bench.RoundedExt.Exact.back_cast]
  exact sigmoid_zero rest

def remainingWords (slot : Nat) : Values Ext .real [16,128] :=
  fun i=>value32 (routeWord slot i.2.1)

theorem initial_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) :
    scores rest mem=remainingWords 0 := by
  funext p
  rcases p with ⟨r,c,t⟩
  cases t
  rw [score_words rest mem sample]
  show value32 half32=(if c.val<0 then inf32 else half32)
  rw [if_neg (Nat.not_lt_zero _)]


end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


def setupStage (M : Algebra Ext) (s : State Ext) :
    {t : State Ext // run M setupCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [setupCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind]
  rfl

theorem setup_memory (M : Algebra Ext) (s : State Ext) : (setupStage M s).val.mem=s.mem := rfl

theorem setup_axes (M : Algebra Ext) (s : State Ext) : Axes (setupStage M s).val := by
  constructor <;> simp [setupStage,State.setReg]

theorem setup_safe (M : Algebra Ext) (bounds : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M bounds setupCode s := by
  simp [setupCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

def scoreStage (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    {t : State Ext // run (profile rest) scoreCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [scoreCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.tokens,ready.hidden,ready.experts,dot32_available]
  rfl

theorem score_memory (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    (scoreStage rest s ready).val.mem=s.mem := rfl

theorem score_registers (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    RoutingRegisters (scoreStage rest s ready).val (scores rest s.mem) := by
  constructor
  · constructor <;> simp [scoreStage,State.setReg,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]
  · simp [scoreStage,State.setReg,xValues,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,bop] <;> rfl
  · simp [scoreStage,State.setReg,scores,xValues,widenX,routerValues,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,bop,Function.comp_apply] <;> rfl

theorem score_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hr : 262144≤bounds "router") (s : State Ext) (ready : Axes s) :
    Safety.traceSafeList (profile rest) bounds scoreCode s := by
  simp [scoreCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokens,ready.hidden,ready.experts,dot32_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hr)

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

