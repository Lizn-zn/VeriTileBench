import bench.support.FP.KernelReplay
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
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot16)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 5800

attribute [local irreducible] dot16 List.finRange TileShape.allIndices

structure SharedReady (s : State Carrier) : Prop where
  axes : Axes s
  input : s.regs .bf16 [16,2048] "x"=some (xValues s.mem)

def sharedGate (mem : RegionName → Nat → Cell Carrier) (r : RegionName) : Values Carrier .bf16 [2048,512] :=
  fun i=>(mem r (i.2.1.val*2048+i.1.val)).read .bf16

def sharedDown (mem : RegionName → Nat → Cell Carrier) : Values Carrier .bf16 [512,2048] :=
  fun i=>(mem "shared_down" (i.2.1.val*512+i.1.val)).read .bf16

def sharedActivation (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) :
    Values Carrier .bf16 [16,512] :=
  let g := dotOutput rest (xValues mem) (sharedGate mem "shared_gate")
  let u := dotOutput rest (xValues mem) (sharedGate mem "shared_up")
  fun i=>activationValue rest (g i) (u i)

def sharedDelta (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) :
    Values Carrier .bf16 [16,2048] :=
  dotOutput rest (sharedActivation rest mem) (sharedDown mem)

def sharedValue (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) :
    Values Carrier .bf16 [16,2048] :=
  let M := profile rest
  let delta := sharedDelta rest mem
  fun i=>
    let old := (mem "out" (i.1.val*2048+i.2.1.val)).read .bf16
    M.cast none .bf16 .bf16 (M.binary p32 .bf16 .add old (delta i))

structure SharedLoaded (s : State Carrier) : Prop where
  setup : SharedReady s
  gate : s.regs .bf16 [2048,512] "sg"=some (sharedGate s.mem "shared_gate")
  up : s.regs .bf16 [2048,512] "su"=some (sharedGate s.mem "shared_up")
  down : s.regs .bf16 [512,2048] "sd"=some (sharedDown s.mem)

structure SharedActivated (rest : Algebra Carrier) (s : State Carrier) : Prop where
  setup : SharedReady s
  activation : s.regs .bf16 [16,512] "a"=some (sharedActivation rest s.mem)
  down : s.regs .bf16 [512,2048] "sd"=some (sharedDown s.mem)

theorem run_append_state {M : Algebra Carrier} {a b : List ComputeStmt} {s t u : State Carrier}
    (first : run M a s=some t) (last : run M b t=some u) : run M (a++b) s=some u := by
  rw [run_append,first]
  exact last

end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot16)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 5800

attribute [local irreducible] dot16 List.finRange TileShape.allIndices

def sharedLoadCode := sharedCode.take 4
def sharedActivationCode := (sharedCode.drop 4).take 4
def sharedFinishCode := sharedCode.drop 8

theorem shared_split : sharedCode=sharedLoadCode++(sharedActivationCode++sharedFinishCode) := rfl

def sharedDotsCode := sharedActivationCode.take 2
def sharedPointwiseCode := sharedActivationCode.drop 2

theorem shared_activation_split : sharedActivationCode = sharedDotsCode ++ sharedPointwiseCode := rfl

def loadShared (rest : Algebra Carrier) (s : State Carrier) (ready : SharedReady s) :
    {t : State Carrier // run (profile rest) sharedLoadCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [sharedLoadCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.axes.hidden,store,State.scatter_regs] <;> rfl

def sharedDots (rest : Algebra Carrier) (s : State Carrier) (ready : SharedLoaded s) :
    {t : State Carrier // run (profile rest) sharedDotsCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [sharedDotsCode,sharedActivationCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.setup.input,ready.gate,ready.up,dot16_available,store,State.scatter_regs] <;> rfl

theorem shared_gate_register (rest : Algebra Carrier) (s : State Carrier) (ready : SharedLoaded s) :
    (sharedDots rest s ready).val.regs .bf16 [16,512] "g" =
      some (dotOutput rest (xValues s.mem) (sharedGate s.mem "shared_gate")) := by
  simp [sharedDots,State.setReg]
  rfl

theorem shared_up_register (rest : Algebra Carrier) (s : State Carrier) (ready : SharedLoaded s) :
    (sharedDots rest s ready).val.regs .bf16 [16,512] "u" =
      some (dotOutput rest (xValues s.mem) (sharedGate s.mem "shared_up")) := by
  simp [sharedDots,State.setReg]
  rfl

def sharedPointwise (M : Algebra Carrier) (s : State Carrier) (g u : Values Carrier .bf16 [16,512])
    (gate : s.regs .bf16 [16,512] "g" = some g) (up : s.regs .bf16 [16,512] "u" = some u) :
    {t : State Carrier // run M sharedPointwiseCode s = some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [sharedPointwiseCode,sharedActivationCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    gate,up] <;> rfl

def activateShared (rest : Algebra Carrier) (s : State Carrier) (ready : SharedLoaded s) :
    {t : State Carrier // run (profile rest) sharedActivationCode s = some t} := by
  let dots := sharedDots rest s ready
  let pointwise := sharedPointwise (profile rest) dots.val _ _
    (shared_gate_register rest s ready) (shared_up_register rest s ready)
  refine ⟨pointwise.val,?_⟩
  rw [shared_activation_split]
  exact run_append_state dots.property pointwise.property

def finishShared (rest : Algebra Carrier) (s : State Carrier) (ready : SharedActivated rest s) :
    {t : State Carrier // run (profile rest) sharedFinishCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [sharedFinishCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.setup.axes.hidden,ready.setup.axes.tokens,ready.activation,ready.down,dot16_available,store,State.scatter_regs] <;> rfl

theorem shared_load_memory (rest : Algebra Carrier) (s : State Carrier) (ready : SharedReady s) :
    (loadShared rest s ready).val.mem=s.mem := rfl

theorem shared_activation_memory (rest : Algebra Carrier) (s : State Carrier) (ready : SharedLoaded s) :
    (activateShared rest s ready).val.mem=s.mem := rfl

theorem shared_loaded (rest : Algebra Carrier) (s : State Carrier) (ready : SharedReady s) :
    SharedLoaded (loadShared rest s ready).val := by
  constructor
  · constructor
    · constructor <;> simp [loadShared,State.setReg,ready.axes.tokens,ready.axes.hidden,
        ready.axes.experts,ready.axes.slots,ready.axes.intermediate]
    · simp [loadShared,State.setReg,ready.input]
  · simp [loadShared,State.setReg,sharedGate,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [loadShared,State.setReg,sharedGate,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [loadShared,State.setReg,sharedDown,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl

theorem shared_activated (rest : Algebra Carrier) (s : State Carrier) (ready : SharedLoaded s) :
    SharedActivated rest (activateShared rest s ready).val := by
  constructor
  · constructor
    · constructor <;> simp [activateShared,sharedDots,sharedPointwise,State.setReg,ready.setup.axes.tokens,ready.setup.axes.hidden,
        ready.setup.axes.experts,ready.setup.axes.slots,ready.setup.axes.intermediate]
    · simp [activateShared,sharedDots,sharedPointwise,State.setReg,ready.setup.input]
  · simp [activateShared,sharedDots,sharedPointwise,State.setReg,sharedActivation,activationValue,siluValue,dotOutput,bop,ofFloat,toFloat,
      Function.comp_apply,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [activateShared,sharedDots,sharedPointwise,State.setReg,ready.down]

def sharedStage (rest : Algebra Carrier) (s : State Carrier) (ready : SharedReady s) :
    {t : State Carrier // run (profile rest) sharedCode s=some t} := by
  let first := loadShared rest s ready
  let doneLoad := shared_loaded rest s ready
  let mid := activateShared rest first.val doneLoad
  let doneMid := shared_activated rest first.val doneLoad
  let last := finishShared rest mid.val doneMid
  refine ⟨last.val,?_⟩
  rw [shared_split]
  exact run_append_state first.property (run_append_state mid.property last.property)

theorem shared_safe_load (rest : Algebra Carrier) (bounds : RegionName → Nat) (s : State Carrier)
    (ready : SharedReady s) (hg : 1048576≤bounds "shared_gate") (hu : 1048576≤bounds "shared_up") (hd : 1048576≤bounds "shared_down") :
    Safety.traceSafeList (profile rest) bounds sharedLoadCode s := by
  simp [sharedLoadCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.hidden]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hg)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hu)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hd)

theorem shared_dots_safe (rest : Algebra Carrier) (bounds : RegionName → Nat) (s : State Carrier)
    (ready : SharedLoaded s)  :
    Safety.traceSafeList (profile rest) bounds sharedDotsCode s := by
  simp [sharedDotsCode,sharedActivationCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.input,ready.gate,ready.up,dot16_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro

theorem shared_pointwise_safe (M : Algebra Carrier) (bounds : RegionName → Nat) (s : State Carrier)
    (g u : Values Carrier .bf16 [16,512])
    (gate : s.regs .bf16 [16,512] "g" = some g) (up : s.regs .bf16 [16,512] "u" = some u) :
    Safety.traceSafeList M bounds sharedPointwiseCode s := by
  simp [sharedPointwiseCode,sharedActivationCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    step,run,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    gate,up]

theorem shared_safe_activation (rest : Algebra Carrier) (bounds : RegionName → Nat) (s : State Carrier)
    (ready : SharedLoaded s) :
    Safety.traceSafeList (profile rest) bounds sharedActivationCode s := by
  inline_lets =>
    let dots := sharedDots rest s ready
    rw [shared_activation_split, Safety.traceSafeList_append]
    refine ⟨shared_dots_safe rest bounds s ready, ?_⟩
    intro middle ran
    have same : middle = dots.val := Option.some.inj (ran.symm.trans dots.property)
    subst middle
    exact shared_pointwise_safe (profile rest) bounds dots.val _ _
      (shared_gate_register rest s ready) (shared_up_register rest s ready)

theorem shared_safe_finish (rest : Algebra Carrier) (bounds : RegionName → Nat) (s : State Carrier)
    (ready : SharedActivated rest s) (hy : 32768≤bounds "out") :
    Safety.traceSafeList (profile rest) bounds sharedFinishCode s := by
  simp [sharedFinishCode,sharedCode,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.axes.hidden,ready.setup.axes.tokens,ready.activation,ready.down,dot16_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hy)

theorem shared_safe (rest : Algebra Carrier) (bounds : RegionName → Nat) (s : State Carrier)
    (ready : SharedReady s) (hg : 1048576≤bounds "shared_gate") (hu : 1048576≤bounds "shared_up")
    (hd : 1048576≤bounds "shared_down") (hy : 32768≤bounds "out") :
    Safety.traceSafeList (profile rest) bounds sharedCode s := by
  inline_lets =>
    let first := loadShared rest s ready
    let doneLoad := shared_loaded rest s ready
    let mid := activateShared rest first.val doneLoad
    let doneMid := shared_activated rest first.val doneLoad
    rw [shared_split,Safety.traceSafeList_append]
    refine ⟨shared_safe_load rest bounds s ready hg hu hd,?_⟩
    intro state loaded
    have eq : state=first.val := Option.some.inj (loaded.symm.trans first.property)
    subst state
    rw [Safety.traceSafeList_append]
    refine ⟨shared_safe_activation rest bounds first.val doneLoad,?_⟩
    intro state active
    have eq : state=mid.val := Option.some.inj (active.symm.trans mid.property)
    subst state
    exact shared_safe_finish rest bounds mid.val doneMid hy

#axiomsClean shared_safe
end
end VeriTile.Triton.FP.MoETopKRenorm

