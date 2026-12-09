import bench.support.FP.PortTable
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot32)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

def scores (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) :
    Values Carrier .real [16,128] :=
  let M := profile rest
  let product := dot32 (widenX M mem) (routerValues M mem)
  fun i=>M.unary p32 .sigmoid (M.cast p32 .real .real (product i))

structure RoutingRegisters (s : State Carrier) (remaining : Values Carrier .real [16,128]) : Prop where
  axes : Axes s
  x : s.regs .bf16 [16,2048] "x"=some (xValues s.mem)
  lanes : s.regs .real [16,128] "remaining"=some remaining

theorem zero_or_one (x : FP.Value .fp32) (h : x=zero32∨x=one32) :
    FP.mul .ieeeValue x zero32=zero32 := by
  rcases h with rfl|rfl <;> kernel_decide

theorem score_words (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (r : Fin 16) (c : Fin 128) :
    scores rest mem (r,c,PUnit.unit)=value32 half32 := by
  let M := profile rest
  let a := widenX M mem
  let b := routerValues M mem
  have ax (i : Fin 2048) :
      (a (r,i,PUnit.unit)).2=zero32∨(a (r,i,PUnit.unit)).2=one32 := by
    have load := x_lane mem sample r i
    by_cases h : i.val=0
    · right
      simp only [h,if_true] at load
      have cast : M.cast p32 .bf16 .real (value16 one16)=value32 one32 := congrArg value32 widen_one
      simp only [a,widenX,load,cast]
      rfl
    · left
      simp only [h,if_false] at load
      have cast : M.cast p32 .bf16 .real (value16 zero16)=value32 zero32 := congrArg value32 widen_zero
      simp only [a,widenX,load,cast]
      rfl
  have right (i : Fin 2048) : (b (i,c,PUnit.unit)).2=zero32 :=
    congrArg Prod.snd (router_lane rest mem sample (i,c,PUnit.unit))
  have folded : (List.finRange 2048).foldl (fun acc i=>FP.add .ieeeValue acc
      (FP.mul .ieeeValue (a (r,i,PUnit.unit)).2 (b (i,c,PUnit.unit)).2)) zero32=zero32 := by
    apply fold_fixed
    intro i _
    rw [right i,zero_or_one _ (ax i),zero_add_zero]
  have out : dot32 a b (r,c,PUnit.unit)=value32 zero32 := congrArg value32 folded
  change M.unary p32 .sigmoid (M.cast p32 .real .real (dot32 a b (r,c,PUnit.unit)))=_
  rw [out]
  exact sigmoid_zero rest p32

def remainingWords (slot : Nat) : Values Carrier .real [16,128] :=
  fun i=>value32 (routeWord slot i.2.1)

theorem initial_words (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) (sample : SampleMemory mem) :
    scores rest mem=remainingWords 0 := by
  funext p
  rcases p with ⟨r,c,t⟩
  cases t
  rw [score_words rest mem sample]
  simp [remainingWords,routeWord]

#axiomsClean initial_words
end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot32)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

def setupStage (M : Algebra Carrier) (s : State Carrier) :
    {t : State Carrier // run M setupCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [setupCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind]
  rfl

theorem setup_memory (M : Algebra Carrier) (s : State Carrier) : (setupStage M s).val.mem=s.mem := rfl

theorem setup_axes (M : Algebra Carrier) (s : State Carrier) : Axes (setupStage M s).val := by
  constructor <;> simp [setupStage,State.setReg]

theorem setup_safe (M : Algebra Carrier) (bounds : RegionName → Nat) (s : State Carrier) :
    Safety.traceSafeList M bounds setupCode s := by
  simp [setupCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

def scoreStage (rest : Algebra Carrier) (s : State Carrier) (ready : Axes s) :
    {t : State Carrier // run (profile rest) scoreCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [scoreCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.tokens,ready.hidden,ready.experts,dot32_available]
  rfl

theorem score_memory (rest : Algebra Carrier) (s : State Carrier) (ready : Axes s) :
    (scoreStage rest s ready).val.mem=s.mem := rfl

theorem score_registers (rest : Algebra Carrier) (s : State Carrier) (ready : Axes s) :
    RoutingRegisters (scoreStage rest s ready).val (scores rest s.mem) := by
  constructor
  · constructor <;> simp [scoreStage,State.setReg,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]
  · simp [scoreStage,State.setReg,xValues,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,bop] <;> rfl
  · simp [scoreStage,State.setReg,scores,xValues,widenX,routerValues,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,bop,Function.comp_apply] <;> rfl

theorem score_safe (rest : Algebra Carrier) (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hr : 262144≤bounds "router") (s : State Carrier) (ready : Axes s) :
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

#axiomsClean score_registers
#axiomsClean score_safe
end
end VeriTile.Triton.FP.MoETopKRenorm

