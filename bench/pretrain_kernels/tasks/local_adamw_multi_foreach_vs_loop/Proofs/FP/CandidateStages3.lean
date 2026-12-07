import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def candidate192 : ComputeKernel :=
  let candidate_vsqrt_ptr : RegionName := "candidate_vsqrt"
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  triton {
    r192_z = tl.arange($(512))
    r192_value = (tl.load($(candidate_vsqrt_ptr) + r192_z, dtype=tl.float32) / 0.031622776601683805)
    r192_value = r192_value.to(tl.float32)
    r192_value = tl.broadcast_to(r192_value, [$(512)])
    tl.store($(candidate_vdiv_ptr) + r192_z, r192_value)
  }

def candidate192Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate192.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate192,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate192Execution

def candidate193 : ComputeKernel :=
  let candidate_vsqrt_1_ptr : RegionName := "candidate_vsqrt_1"
  let candidate_vdiv_1_ptr : RegionName := "candidate_vdiv_1"
  triton {
    r193_z = tl.arange($(512))
    r193_value = (tl.load($(candidate_vsqrt_1_ptr) + r193_z, dtype=tl.float32) / 0.031622776601683805)
    r193_value = r193_value.to(tl.float32)
    r193_value = tl.broadcast_to(r193_value, [$(512)])
    tl.store($(candidate_vdiv_1_ptr) + r193_z, r193_value)
  }

def candidate193Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate193.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate193,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate193Execution

def candidate194 : ComputeKernel :=
  let candidate_vsqrt_2_ptr : RegionName := "candidate_vsqrt_2"
  let candidate_vdiv_2_ptr : RegionName := "candidate_vdiv_2"
  triton {
    r194_z = tl.arange($(512))
    r194_value = (tl.load($(candidate_vsqrt_2_ptr) + r194_z, dtype=tl.float32) / 0.031622776601683805)
    r194_value = r194_value.to(tl.float32)
    r194_value = tl.broadcast_to(r194_value, [$(512)])
    tl.store($(candidate_vdiv_2_ptr) + r194_z, r194_value)
  }

def candidate194Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate194.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate194,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate194Execution

def candidate195 : ComputeKernel :=
  let candidate_vsqrt_3_ptr : RegionName := "candidate_vsqrt_3"
  let candidate_vdiv_3_ptr : RegionName := "candidate_vdiv_3"
  triton {
    r195_z = tl.arange($(512))
    r195_value = (tl.load($(candidate_vsqrt_3_ptr) + r195_z, dtype=tl.float32) / 0.031622776601683805)
    r195_value = r195_value.to(tl.float32)
    r195_value = tl.broadcast_to(r195_value, [$(512)])
    tl.store($(candidate_vdiv_3_ptr) + r195_z, r195_value)
  }

def candidate195Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate195.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate195,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate195Execution

def candidate196 : ComputeKernel :=
  let candidate_vsqrt_4_ptr : RegionName := "candidate_vsqrt_4"
  let candidate_vdiv_4_ptr : RegionName := "candidate_vdiv_4"
  triton {
    r196_z = tl.arange($(512))
    r196_value = (tl.load($(candidate_vsqrt_4_ptr) + r196_z, dtype=tl.float32) / 0.031622776601683805)
    r196_value = r196_value.to(tl.float32)
    r196_value = tl.broadcast_to(r196_value, [$(512)])
    tl.store($(candidate_vdiv_4_ptr) + r196_z, r196_value)
  }

def candidate196Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate196.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate196,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate196Execution

def candidate197 : ComputeKernel :=
  let candidate_vsqrt_5_ptr : RegionName := "candidate_vsqrt_5"
  let candidate_vdiv_5_ptr : RegionName := "candidate_vdiv_5"
  triton {
    r197_z = tl.arange($(512))
    r197_value = (tl.load($(candidate_vsqrt_5_ptr) + r197_z, dtype=tl.float32) / 0.031622776601683805)
    r197_value = r197_value.to(tl.float32)
    r197_value = tl.broadcast_to(r197_value, [$(512)])
    tl.store($(candidate_vdiv_5_ptr) + r197_z, r197_value)
  }

def candidate197Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate197.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate197,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate197Execution

def candidate198 : ComputeKernel :=
  let candidate_vsqrt_6_ptr : RegionName := "candidate_vsqrt_6"
  let candidate_vdiv_6_ptr : RegionName := "candidate_vdiv_6"
  triton {
    r198_z = tl.arange($(512))
    r198_value = (tl.load($(candidate_vsqrt_6_ptr) + r198_z, dtype=tl.float32) / 0.031622776601683805)
    r198_value = r198_value.to(tl.float32)
    r198_value = tl.broadcast_to(r198_value, [$(512)])
    tl.store($(candidate_vdiv_6_ptr) + r198_z, r198_value)
  }

def candidate198Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate198.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate198,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate198Execution

def candidate199 : ComputeKernel :=
  let candidate_vsqrt_7_ptr : RegionName := "candidate_vsqrt_7"
  let candidate_vdiv_7_ptr : RegionName := "candidate_vdiv_7"
  triton {
    r199_z = tl.arange($(512))
    r199_value = (tl.load($(candidate_vsqrt_7_ptr) + r199_z, dtype=tl.float32) / 0.031622776601683805)
    r199_value = r199_value.to(tl.float32)
    r199_value = tl.broadcast_to(r199_value, [$(512)])
    tl.store($(candidate_vdiv_7_ptr) + r199_z, r199_value)
  }

def candidate199Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate199.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate199,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate199Execution

def candidate200 : ComputeKernel :=
  let candidate_vsqrt_8_ptr : RegionName := "candidate_vsqrt_8"
  let candidate_vdiv_8_ptr : RegionName := "candidate_vdiv_8"
  triton {
    r200_z = tl.arange($(512))
    r200_value = (tl.load($(candidate_vsqrt_8_ptr) + r200_z, dtype=tl.float32) / 0.031622776601683805)
    r200_value = r200_value.to(tl.float32)
    r200_value = tl.broadcast_to(r200_value, [$(512)])
    tl.store($(candidate_vdiv_8_ptr) + r200_z, r200_value)
  }

def candidate200Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate200.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate200,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate200Execution

def candidate201 : ComputeKernel :=
  let candidate_vsqrt_9_ptr : RegionName := "candidate_vsqrt_9"
  let candidate_vdiv_9_ptr : RegionName := "candidate_vdiv_9"
  triton {
    r201_z = tl.arange($(512))
    r201_value = (tl.load($(candidate_vsqrt_9_ptr) + r201_z, dtype=tl.float32) / 0.031622776601683805)
    r201_value = r201_value.to(tl.float32)
    r201_value = tl.broadcast_to(r201_value, [$(512)])
    tl.store($(candidate_vdiv_9_ptr) + r201_z, r201_value)
  }

def candidate201Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate201.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate201,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate201Execution

def candidate202 : ComputeKernel :=
  let candidate_vsqrt_10_ptr : RegionName := "candidate_vsqrt_10"
  let candidate_vdiv_10_ptr : RegionName := "candidate_vdiv_10"
  triton {
    r202_z = tl.arange($(512))
    r202_value = (tl.load($(candidate_vsqrt_10_ptr) + r202_z, dtype=tl.float32) / 0.031622776601683805)
    r202_value = r202_value.to(tl.float32)
    r202_value = tl.broadcast_to(r202_value, [$(512)])
    tl.store($(candidate_vdiv_10_ptr) + r202_z, r202_value)
  }

def candidate202Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate202.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate202,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate202Execution

def candidate203 : ComputeKernel :=
  let candidate_vsqrt_11_ptr : RegionName := "candidate_vsqrt_11"
  let candidate_vdiv_11_ptr : RegionName := "candidate_vdiv_11"
  triton {
    r203_z = tl.arange($(512))
    r203_value = (tl.load($(candidate_vsqrt_11_ptr) + r203_z, dtype=tl.float32) / 0.031622776601683805)
    r203_value = r203_value.to(tl.float32)
    r203_value = tl.broadcast_to(r203_value, [$(512)])
    tl.store($(candidate_vdiv_11_ptr) + r203_z, r203_value)
  }

def candidate203Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate203.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate203,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate203Execution

def candidate204 : ComputeKernel :=
  let candidate_vsqrt_12_ptr : RegionName := "candidate_vsqrt_12"
  let candidate_vdiv_12_ptr : RegionName := "candidate_vdiv_12"
  triton {
    r204_z = tl.arange($(512))
    r204_value = (tl.load($(candidate_vsqrt_12_ptr) + r204_z, dtype=tl.float32) / 0.031622776601683805)
    r204_value = r204_value.to(tl.float32)
    r204_value = tl.broadcast_to(r204_value, [$(512)])
    tl.store($(candidate_vdiv_12_ptr) + r204_z, r204_value)
  }

def candidate204Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate204.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate204,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate204Execution

def candidate205 : ComputeKernel :=
  let candidate_vsqrt_13_ptr : RegionName := "candidate_vsqrt_13"
  let candidate_vdiv_13_ptr : RegionName := "candidate_vdiv_13"
  triton {
    r205_z = tl.arange($(512))
    r205_value = (tl.load($(candidate_vsqrt_13_ptr) + r205_z, dtype=tl.float32) / 0.031622776601683805)
    r205_value = r205_value.to(tl.float32)
    r205_value = tl.broadcast_to(r205_value, [$(512)])
    tl.store($(candidate_vdiv_13_ptr) + r205_z, r205_value)
  }

def candidate205Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate205.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate205,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate205Execution

def candidate206 : ComputeKernel :=
  let candidate_vsqrt_14_ptr : RegionName := "candidate_vsqrt_14"
  let candidate_vdiv_14_ptr : RegionName := "candidate_vdiv_14"
  triton {
    r206_z = tl.arange($(512))
    r206_value = (tl.load($(candidate_vsqrt_14_ptr) + r206_z, dtype=tl.float32) / 0.031622776601683805)
    r206_value = r206_value.to(tl.float32)
    r206_value = tl.broadcast_to(r206_value, [$(512)])
    tl.store($(candidate_vdiv_14_ptr) + r206_z, r206_value)
  }

def candidate206Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate206.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate206,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate206Execution

def candidate207 : ComputeKernel :=
  let candidate_vsqrt_15_ptr : RegionName := "candidate_vsqrt_15"
  let candidate_vdiv_15_ptr : RegionName := "candidate_vdiv_15"
  triton {
    r207_z = tl.arange($(512))
    r207_value = (tl.load($(candidate_vsqrt_15_ptr) + r207_z, dtype=tl.float32) / 0.031622776601683805)
    r207_value = r207_value.to(tl.float32)
    r207_value = tl.broadcast_to(r207_value, [$(512)])
    tl.store($(candidate_vdiv_15_ptr) + r207_z, r207_value)
  }

def candidate207Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate207.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate207,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate207Execution

def candidate208 : ComputeKernel :=
  let candidate_vsqrt_16_ptr : RegionName := "candidate_vsqrt_16"
  let candidate_vdiv_16_ptr : RegionName := "candidate_vdiv_16"
  triton {
    r208_z = tl.arange($(512))
    r208_value = (tl.load($(candidate_vsqrt_16_ptr) + r208_z, dtype=tl.float32) / 0.031622776601683805)
    r208_value = r208_value.to(tl.float32)
    r208_value = tl.broadcast_to(r208_value, [$(512)])
    tl.store($(candidate_vdiv_16_ptr) + r208_z, r208_value)
  }

def candidate208Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate208.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate208,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate208Execution

def candidate209 : ComputeKernel :=
  let candidate_vsqrt_17_ptr : RegionName := "candidate_vsqrt_17"
  let candidate_vdiv_17_ptr : RegionName := "candidate_vdiv_17"
  triton {
    r209_z = tl.arange($(512))
    r209_value = (tl.load($(candidate_vsqrt_17_ptr) + r209_z, dtype=tl.float32) / 0.031622776601683805)
    r209_value = r209_value.to(tl.float32)
    r209_value = tl.broadcast_to(r209_value, [$(512)])
    tl.store($(candidate_vdiv_17_ptr) + r209_z, r209_value)
  }

def candidate209Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate209.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate209,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate209Execution

def candidate210 : ComputeKernel :=
  let candidate_vsqrt_18_ptr : RegionName := "candidate_vsqrt_18"
  let candidate_vdiv_18_ptr : RegionName := "candidate_vdiv_18"
  triton {
    r210_z = tl.arange($(512))
    r210_value = (tl.load($(candidate_vsqrt_18_ptr) + r210_z, dtype=tl.float32) / 0.031622776601683805)
    r210_value = r210_value.to(tl.float32)
    r210_value = tl.broadcast_to(r210_value, [$(512)])
    tl.store($(candidate_vdiv_18_ptr) + r210_z, r210_value)
  }

def candidate210Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate210.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate210,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate210Execution

def candidate211 : ComputeKernel :=
  let candidate_vsqrt_19_ptr : RegionName := "candidate_vsqrt_19"
  let candidate_vdiv_19_ptr : RegionName := "candidate_vdiv_19"
  triton {
    r211_z = tl.arange($(512))
    r211_value = (tl.load($(candidate_vsqrt_19_ptr) + r211_z, dtype=tl.float32) / 0.031622776601683805)
    r211_value = r211_value.to(tl.float32)
    r211_value = tl.broadcast_to(r211_value, [$(512)])
    tl.store($(candidate_vdiv_19_ptr) + r211_z, r211_value)
  }

def candidate211Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate211.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate211,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate211Execution

def candidate212 : ComputeKernel :=
  let candidate_vsqrt_20_ptr : RegionName := "candidate_vsqrt_20"
  let candidate_vdiv_20_ptr : RegionName := "candidate_vdiv_20"
  triton {
    r212_z = tl.arange($(512))
    r212_value = (tl.load($(candidate_vsqrt_20_ptr) + r212_z, dtype=tl.float32) / 0.031622776601683805)
    r212_value = r212_value.to(tl.float32)
    r212_value = tl.broadcast_to(r212_value, [$(512)])
    tl.store($(candidate_vdiv_20_ptr) + r212_z, r212_value)
  }

def candidate212Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate212.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate212,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate212Execution

def candidate213 : ComputeKernel :=
  let candidate_vsqrt_21_ptr : RegionName := "candidate_vsqrt_21"
  let candidate_vdiv_21_ptr : RegionName := "candidate_vdiv_21"
  triton {
    r213_z = tl.arange($(512))
    r213_value = (tl.load($(candidate_vsqrt_21_ptr) + r213_z, dtype=tl.float32) / 0.031622776601683805)
    r213_value = r213_value.to(tl.float32)
    r213_value = tl.broadcast_to(r213_value, [$(512)])
    tl.store($(candidate_vdiv_21_ptr) + r213_z, r213_value)
  }

def candidate213Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate213.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate213,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate213Execution

def candidate214 : ComputeKernel :=
  let candidate_vsqrt_22_ptr : RegionName := "candidate_vsqrt_22"
  let candidate_vdiv_22_ptr : RegionName := "candidate_vdiv_22"
  triton {
    r214_z = tl.arange($(512))
    r214_value = (tl.load($(candidate_vsqrt_22_ptr) + r214_z, dtype=tl.float32) / 0.031622776601683805)
    r214_value = r214_value.to(tl.float32)
    r214_value = tl.broadcast_to(r214_value, [$(512)])
    tl.store($(candidate_vdiv_22_ptr) + r214_z, r214_value)
  }

def candidate214Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate214.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate214,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate214Execution

def candidate215 : ComputeKernel :=
  let candidate_vsqrt_23_ptr : RegionName := "candidate_vsqrt_23"
  let candidate_vdiv_23_ptr : RegionName := "candidate_vdiv_23"
  triton {
    r215_z = tl.arange($(512))
    r215_value = (tl.load($(candidate_vsqrt_23_ptr) + r215_z, dtype=tl.float32) / 0.031622776601683805)
    r215_value = r215_value.to(tl.float32)
    r215_value = tl.broadcast_to(r215_value, [$(512)])
    tl.store($(candidate_vdiv_23_ptr) + r215_z, r215_value)
  }

def candidate215Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate215.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate215,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate215Execution

def candidate216 : ComputeKernel :=
  let candidate_vsqrt_24_ptr : RegionName := "candidate_vsqrt_24"
  let candidate_vdiv_24_ptr : RegionName := "candidate_vdiv_24"
  triton {
    r216_z = tl.arange($(512))
    r216_value = (tl.load($(candidate_vsqrt_24_ptr) + r216_z, dtype=tl.float32) / 0.031622776601683805)
    r216_value = r216_value.to(tl.float32)
    r216_value = tl.broadcast_to(r216_value, [$(512)])
    tl.store($(candidate_vdiv_24_ptr) + r216_z, r216_value)
  }

def candidate216Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate216.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate216,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate216Execution

def candidate217 : ComputeKernel :=
  let candidate_vsqrt_25_ptr : RegionName := "candidate_vsqrt_25"
  let candidate_vdiv_25_ptr : RegionName := "candidate_vdiv_25"
  triton {
    r217_z = tl.arange($(512))
    r217_value = (tl.load($(candidate_vsqrt_25_ptr) + r217_z, dtype=tl.float32) / 0.031622776601683805)
    r217_value = r217_value.to(tl.float32)
    r217_value = tl.broadcast_to(r217_value, [$(512)])
    tl.store($(candidate_vdiv_25_ptr) + r217_z, r217_value)
  }

def candidate217Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate217.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate217,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate217Execution

def candidate218 : ComputeKernel :=
  let candidate_vsqrt_26_ptr : RegionName := "candidate_vsqrt_26"
  let candidate_vdiv_26_ptr : RegionName := "candidate_vdiv_26"
  triton {
    r218_z = tl.arange($(512))
    r218_value = (tl.load($(candidate_vsqrt_26_ptr) + r218_z, dtype=tl.float32) / 0.031622776601683805)
    r218_value = r218_value.to(tl.float32)
    r218_value = tl.broadcast_to(r218_value, [$(512)])
    tl.store($(candidate_vdiv_26_ptr) + r218_z, r218_value)
  }

def candidate218Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate218.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate218,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate218Execution

def candidate219 : ComputeKernel :=
  let candidate_vsqrt_27_ptr : RegionName := "candidate_vsqrt_27"
  let candidate_vdiv_27_ptr : RegionName := "candidate_vdiv_27"
  triton {
    r219_z = tl.arange($(512))
    r219_value = (tl.load($(candidate_vsqrt_27_ptr) + r219_z, dtype=tl.float32) / 0.031622776601683805)
    r219_value = r219_value.to(tl.float32)
    r219_value = tl.broadcast_to(r219_value, [$(512)])
    tl.store($(candidate_vdiv_27_ptr) + r219_z, r219_value)
  }

def candidate219Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate219.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate219,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate219Execution

def candidate220 : ComputeKernel :=
  let candidate_vsqrt_28_ptr : RegionName := "candidate_vsqrt_28"
  let candidate_vdiv_28_ptr : RegionName := "candidate_vdiv_28"
  triton {
    r220_z = tl.arange($(512))
    r220_value = (tl.load($(candidate_vsqrt_28_ptr) + r220_z, dtype=tl.float32) / 0.031622776601683805)
    r220_value = r220_value.to(tl.float32)
    r220_value = tl.broadcast_to(r220_value, [$(512)])
    tl.store($(candidate_vdiv_28_ptr) + r220_z, r220_value)
  }

def candidate220Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate220.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate220,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate220Execution

def candidate221 : ComputeKernel :=
  let candidate_vsqrt_29_ptr : RegionName := "candidate_vsqrt_29"
  let candidate_vdiv_29_ptr : RegionName := "candidate_vdiv_29"
  triton {
    r221_z = tl.arange($(512))
    r221_value = (tl.load($(candidate_vsqrt_29_ptr) + r221_z, dtype=tl.float32) / 0.031622776601683805)
    r221_value = r221_value.to(tl.float32)
    r221_value = tl.broadcast_to(r221_value, [$(512)])
    tl.store($(candidate_vdiv_29_ptr) + r221_z, r221_value)
  }

def candidate221Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate221.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate221,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate221Execution

def candidate222 : ComputeKernel :=
  let candidate_vsqrt_30_ptr : RegionName := "candidate_vsqrt_30"
  let candidate_vdiv_30_ptr : RegionName := "candidate_vdiv_30"
  triton {
    r222_z = tl.arange($(512))
    r222_value = (tl.load($(candidate_vsqrt_30_ptr) + r222_z, dtype=tl.float32) / 0.031622776601683805)
    r222_value = r222_value.to(tl.float32)
    r222_value = tl.broadcast_to(r222_value, [$(512)])
    tl.store($(candidate_vdiv_30_ptr) + r222_z, r222_value)
  }

def candidate222Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate222.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate222,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate222Execution

def candidate223 : ComputeKernel :=
  let candidate_vsqrt_31_ptr : RegionName := "candidate_vsqrt_31"
  let candidate_vdiv_31_ptr : RegionName := "candidate_vdiv_31"
  triton {
    r223_z = tl.arange($(512))
    r223_value = (tl.load($(candidate_vsqrt_31_ptr) + r223_z, dtype=tl.float32) / 0.031622776601683805)
    r223_value = r223_value.to(tl.float32)
    r223_value = tl.broadcast_to(r223_value, [$(512)])
    tl.store($(candidate_vdiv_31_ptr) + r223_z, r223_value)
  }

def candidate223Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate223.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate223,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate223Execution

def candidate224 : ComputeKernel :=
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  let candidate_vadd_ptr : RegionName := "candidate_vadd"
  triton {
    r224_z = tl.arange($(512))
    r224_value = (tl.load($(candidate_vdiv_ptr) + r224_z, dtype=tl.float32) + 0.00000001)
    r224_value = r224_value.to(tl.float32)
    r224_value = tl.broadcast_to(r224_value, [$(512)])
    tl.store($(candidate_vadd_ptr) + r224_z, r224_value)
  }

def candidate224Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate224.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate224,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate224Execution

def candidate225 : ComputeKernel :=
  let candidate_vdiv_1_ptr : RegionName := "candidate_vdiv_1"
  let candidate_vadd_1_ptr : RegionName := "candidate_vadd_1"
  triton {
    r225_z = tl.arange($(512))
    r225_value = (tl.load($(candidate_vdiv_1_ptr) + r225_z, dtype=tl.float32) + 0.00000001)
    r225_value = r225_value.to(tl.float32)
    r225_value = tl.broadcast_to(r225_value, [$(512)])
    tl.store($(candidate_vadd_1_ptr) + r225_z, r225_value)
  }

def candidate225Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate225.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate225,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate225Execution

def candidate226 : ComputeKernel :=
  let candidate_vdiv_2_ptr : RegionName := "candidate_vdiv_2"
  let candidate_vadd_2_ptr : RegionName := "candidate_vadd_2"
  triton {
    r226_z = tl.arange($(512))
    r226_value = (tl.load($(candidate_vdiv_2_ptr) + r226_z, dtype=tl.float32) + 0.00000001)
    r226_value = r226_value.to(tl.float32)
    r226_value = tl.broadcast_to(r226_value, [$(512)])
    tl.store($(candidate_vadd_2_ptr) + r226_z, r226_value)
  }

def candidate226Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate226.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate226,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate226Execution

def candidate227 : ComputeKernel :=
  let candidate_vdiv_3_ptr : RegionName := "candidate_vdiv_3"
  let candidate_vadd_3_ptr : RegionName := "candidate_vadd_3"
  triton {
    r227_z = tl.arange($(512))
    r227_value = (tl.load($(candidate_vdiv_3_ptr) + r227_z, dtype=tl.float32) + 0.00000001)
    r227_value = r227_value.to(tl.float32)
    r227_value = tl.broadcast_to(r227_value, [$(512)])
    tl.store($(candidate_vadd_3_ptr) + r227_z, r227_value)
  }

def candidate227Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate227.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate227,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate227Execution

def candidate228 : ComputeKernel :=
  let candidate_vdiv_4_ptr : RegionName := "candidate_vdiv_4"
  let candidate_vadd_4_ptr : RegionName := "candidate_vadd_4"
  triton {
    r228_z = tl.arange($(512))
    r228_value = (tl.load($(candidate_vdiv_4_ptr) + r228_z, dtype=tl.float32) + 0.00000001)
    r228_value = r228_value.to(tl.float32)
    r228_value = tl.broadcast_to(r228_value, [$(512)])
    tl.store($(candidate_vadd_4_ptr) + r228_z, r228_value)
  }

def candidate228Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate228.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate228,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate228Execution

def candidate229 : ComputeKernel :=
  let candidate_vdiv_5_ptr : RegionName := "candidate_vdiv_5"
  let candidate_vadd_5_ptr : RegionName := "candidate_vadd_5"
  triton {
    r229_z = tl.arange($(512))
    r229_value = (tl.load($(candidate_vdiv_5_ptr) + r229_z, dtype=tl.float32) + 0.00000001)
    r229_value = r229_value.to(tl.float32)
    r229_value = tl.broadcast_to(r229_value, [$(512)])
    tl.store($(candidate_vadd_5_ptr) + r229_z, r229_value)
  }

def candidate229Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate229.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate229,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate229Execution

def candidate230 : ComputeKernel :=
  let candidate_vdiv_6_ptr : RegionName := "candidate_vdiv_6"
  let candidate_vadd_6_ptr : RegionName := "candidate_vadd_6"
  triton {
    r230_z = tl.arange($(512))
    r230_value = (tl.load($(candidate_vdiv_6_ptr) + r230_z, dtype=tl.float32) + 0.00000001)
    r230_value = r230_value.to(tl.float32)
    r230_value = tl.broadcast_to(r230_value, [$(512)])
    tl.store($(candidate_vadd_6_ptr) + r230_z, r230_value)
  }

def candidate230Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate230.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate230,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate230Execution

def candidate231 : ComputeKernel :=
  let candidate_vdiv_7_ptr : RegionName := "candidate_vdiv_7"
  let candidate_vadd_7_ptr : RegionName := "candidate_vadd_7"
  triton {
    r231_z = tl.arange($(512))
    r231_value = (tl.load($(candidate_vdiv_7_ptr) + r231_z, dtype=tl.float32) + 0.00000001)
    r231_value = r231_value.to(tl.float32)
    r231_value = tl.broadcast_to(r231_value, [$(512)])
    tl.store($(candidate_vadd_7_ptr) + r231_z, r231_value)
  }

def candidate231Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate231.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate231,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate231Execution

def candidate232 : ComputeKernel :=
  let candidate_vdiv_8_ptr : RegionName := "candidate_vdiv_8"
  let candidate_vadd_8_ptr : RegionName := "candidate_vadd_8"
  triton {
    r232_z = tl.arange($(512))
    r232_value = (tl.load($(candidate_vdiv_8_ptr) + r232_z, dtype=tl.float32) + 0.00000001)
    r232_value = r232_value.to(tl.float32)
    r232_value = tl.broadcast_to(r232_value, [$(512)])
    tl.store($(candidate_vadd_8_ptr) + r232_z, r232_value)
  }

def candidate232Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate232.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate232,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate232Execution

def candidate233 : ComputeKernel :=
  let candidate_vdiv_9_ptr : RegionName := "candidate_vdiv_9"
  let candidate_vadd_9_ptr : RegionName := "candidate_vadd_9"
  triton {
    r233_z = tl.arange($(512))
    r233_value = (tl.load($(candidate_vdiv_9_ptr) + r233_z, dtype=tl.float32) + 0.00000001)
    r233_value = r233_value.to(tl.float32)
    r233_value = tl.broadcast_to(r233_value, [$(512)])
    tl.store($(candidate_vadd_9_ptr) + r233_z, r233_value)
  }

def candidate233Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate233.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate233,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate233Execution

def candidate234 : ComputeKernel :=
  let candidate_vdiv_10_ptr : RegionName := "candidate_vdiv_10"
  let candidate_vadd_10_ptr : RegionName := "candidate_vadd_10"
  triton {
    r234_z = tl.arange($(512))
    r234_value = (tl.load($(candidate_vdiv_10_ptr) + r234_z, dtype=tl.float32) + 0.00000001)
    r234_value = r234_value.to(tl.float32)
    r234_value = tl.broadcast_to(r234_value, [$(512)])
    tl.store($(candidate_vadd_10_ptr) + r234_z, r234_value)
  }

def candidate234Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate234.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate234,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate234Execution

def candidate235 : ComputeKernel :=
  let candidate_vdiv_11_ptr : RegionName := "candidate_vdiv_11"
  let candidate_vadd_11_ptr : RegionName := "candidate_vadd_11"
  triton {
    r235_z = tl.arange($(512))
    r235_value = (tl.load($(candidate_vdiv_11_ptr) + r235_z, dtype=tl.float32) + 0.00000001)
    r235_value = r235_value.to(tl.float32)
    r235_value = tl.broadcast_to(r235_value, [$(512)])
    tl.store($(candidate_vadd_11_ptr) + r235_z, r235_value)
  }

def candidate235Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate235.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate235,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate235Execution

def candidate236 : ComputeKernel :=
  let candidate_vdiv_12_ptr : RegionName := "candidate_vdiv_12"
  let candidate_vadd_12_ptr : RegionName := "candidate_vadd_12"
  triton {
    r236_z = tl.arange($(512))
    r236_value = (tl.load($(candidate_vdiv_12_ptr) + r236_z, dtype=tl.float32) + 0.00000001)
    r236_value = r236_value.to(tl.float32)
    r236_value = tl.broadcast_to(r236_value, [$(512)])
    tl.store($(candidate_vadd_12_ptr) + r236_z, r236_value)
  }

def candidate236Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate236.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate236,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate236Execution

def candidate237 : ComputeKernel :=
  let candidate_vdiv_13_ptr : RegionName := "candidate_vdiv_13"
  let candidate_vadd_13_ptr : RegionName := "candidate_vadd_13"
  triton {
    r237_z = tl.arange($(512))
    r237_value = (tl.load($(candidate_vdiv_13_ptr) + r237_z, dtype=tl.float32) + 0.00000001)
    r237_value = r237_value.to(tl.float32)
    r237_value = tl.broadcast_to(r237_value, [$(512)])
    tl.store($(candidate_vadd_13_ptr) + r237_z, r237_value)
  }

def candidate237Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate237.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate237,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate237Execution

def candidate238 : ComputeKernel :=
  let candidate_vdiv_14_ptr : RegionName := "candidate_vdiv_14"
  let candidate_vadd_14_ptr : RegionName := "candidate_vadd_14"
  triton {
    r238_z = tl.arange($(512))
    r238_value = (tl.load($(candidate_vdiv_14_ptr) + r238_z, dtype=tl.float32) + 0.00000001)
    r238_value = r238_value.to(tl.float32)
    r238_value = tl.broadcast_to(r238_value, [$(512)])
    tl.store($(candidate_vadd_14_ptr) + r238_z, r238_value)
  }

def candidate238Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate238.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate238,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate238Execution

def candidate239 : ComputeKernel :=
  let candidate_vdiv_15_ptr : RegionName := "candidate_vdiv_15"
  let candidate_vadd_15_ptr : RegionName := "candidate_vadd_15"
  triton {
    r239_z = tl.arange($(512))
    r239_value = (tl.load($(candidate_vdiv_15_ptr) + r239_z, dtype=tl.float32) + 0.00000001)
    r239_value = r239_value.to(tl.float32)
    r239_value = tl.broadcast_to(r239_value, [$(512)])
    tl.store($(candidate_vadd_15_ptr) + r239_z, r239_value)
  }

def candidate239Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate239.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate239,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate239Execution

def candidate240 : ComputeKernel :=
  let candidate_vdiv_16_ptr : RegionName := "candidate_vdiv_16"
  let candidate_vadd_16_ptr : RegionName := "candidate_vadd_16"
  triton {
    r240_z = tl.arange($(512))
    r240_value = (tl.load($(candidate_vdiv_16_ptr) + r240_z, dtype=tl.float32) + 0.00000001)
    r240_value = r240_value.to(tl.float32)
    r240_value = tl.broadcast_to(r240_value, [$(512)])
    tl.store($(candidate_vadd_16_ptr) + r240_z, r240_value)
  }

def candidate240Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate240.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate240,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate240Execution

def candidate241 : ComputeKernel :=
  let candidate_vdiv_17_ptr : RegionName := "candidate_vdiv_17"
  let candidate_vadd_17_ptr : RegionName := "candidate_vadd_17"
  triton {
    r241_z = tl.arange($(512))
    r241_value = (tl.load($(candidate_vdiv_17_ptr) + r241_z, dtype=tl.float32) + 0.00000001)
    r241_value = r241_value.to(tl.float32)
    r241_value = tl.broadcast_to(r241_value, [$(512)])
    tl.store($(candidate_vadd_17_ptr) + r241_z, r241_value)
  }

def candidate241Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate241.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate241,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate241Execution

def candidate242 : ComputeKernel :=
  let candidate_vdiv_18_ptr : RegionName := "candidate_vdiv_18"
  let candidate_vadd_18_ptr : RegionName := "candidate_vadd_18"
  triton {
    r242_z = tl.arange($(512))
    r242_value = (tl.load($(candidate_vdiv_18_ptr) + r242_z, dtype=tl.float32) + 0.00000001)
    r242_value = r242_value.to(tl.float32)
    r242_value = tl.broadcast_to(r242_value, [$(512)])
    tl.store($(candidate_vadd_18_ptr) + r242_z, r242_value)
  }

def candidate242Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate242.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate242,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate242Execution

def candidate243 : ComputeKernel :=
  let candidate_vdiv_19_ptr : RegionName := "candidate_vdiv_19"
  let candidate_vadd_19_ptr : RegionName := "candidate_vadd_19"
  triton {
    r243_z = tl.arange($(512))
    r243_value = (tl.load($(candidate_vdiv_19_ptr) + r243_z, dtype=tl.float32) + 0.00000001)
    r243_value = r243_value.to(tl.float32)
    r243_value = tl.broadcast_to(r243_value, [$(512)])
    tl.store($(candidate_vadd_19_ptr) + r243_z, r243_value)
  }

def candidate243Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate243.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate243,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate243Execution

def candidate244 : ComputeKernel :=
  let candidate_vdiv_20_ptr : RegionName := "candidate_vdiv_20"
  let candidate_vadd_20_ptr : RegionName := "candidate_vadd_20"
  triton {
    r244_z = tl.arange($(512))
    r244_value = (tl.load($(candidate_vdiv_20_ptr) + r244_z, dtype=tl.float32) + 0.00000001)
    r244_value = r244_value.to(tl.float32)
    r244_value = tl.broadcast_to(r244_value, [$(512)])
    tl.store($(candidate_vadd_20_ptr) + r244_z, r244_value)
  }

def candidate244Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate244.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate244,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate244Execution

def candidate245 : ComputeKernel :=
  let candidate_vdiv_21_ptr : RegionName := "candidate_vdiv_21"
  let candidate_vadd_21_ptr : RegionName := "candidate_vadd_21"
  triton {
    r245_z = tl.arange($(512))
    r245_value = (tl.load($(candidate_vdiv_21_ptr) + r245_z, dtype=tl.float32) + 0.00000001)
    r245_value = r245_value.to(tl.float32)
    r245_value = tl.broadcast_to(r245_value, [$(512)])
    tl.store($(candidate_vadd_21_ptr) + r245_z, r245_value)
  }

def candidate245Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate245.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate245,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate245Execution

def candidate246 : ComputeKernel :=
  let candidate_vdiv_22_ptr : RegionName := "candidate_vdiv_22"
  let candidate_vadd_22_ptr : RegionName := "candidate_vadd_22"
  triton {
    r246_z = tl.arange($(512))
    r246_value = (tl.load($(candidate_vdiv_22_ptr) + r246_z, dtype=tl.float32) + 0.00000001)
    r246_value = r246_value.to(tl.float32)
    r246_value = tl.broadcast_to(r246_value, [$(512)])
    tl.store($(candidate_vadd_22_ptr) + r246_z, r246_value)
  }

def candidate246Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate246.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate246,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate246Execution

def candidate247 : ComputeKernel :=
  let candidate_vdiv_23_ptr : RegionName := "candidate_vdiv_23"
  let candidate_vadd_23_ptr : RegionName := "candidate_vadd_23"
  triton {
    r247_z = tl.arange($(512))
    r247_value = (tl.load($(candidate_vdiv_23_ptr) + r247_z, dtype=tl.float32) + 0.00000001)
    r247_value = r247_value.to(tl.float32)
    r247_value = tl.broadcast_to(r247_value, [$(512)])
    tl.store($(candidate_vadd_23_ptr) + r247_z, r247_value)
  }

def candidate247Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate247.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate247,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate247Execution

def candidate248 : ComputeKernel :=
  let candidate_vdiv_24_ptr : RegionName := "candidate_vdiv_24"
  let candidate_vadd_24_ptr : RegionName := "candidate_vadd_24"
  triton {
    r248_z = tl.arange($(512))
    r248_value = (tl.load($(candidate_vdiv_24_ptr) + r248_z, dtype=tl.float32) + 0.00000001)
    r248_value = r248_value.to(tl.float32)
    r248_value = tl.broadcast_to(r248_value, [$(512)])
    tl.store($(candidate_vadd_24_ptr) + r248_z, r248_value)
  }

def candidate248Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate248.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate248,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate248Execution

def candidate249 : ComputeKernel :=
  let candidate_vdiv_25_ptr : RegionName := "candidate_vdiv_25"
  let candidate_vadd_25_ptr : RegionName := "candidate_vadd_25"
  triton {
    r249_z = tl.arange($(512))
    r249_value = (tl.load($(candidate_vdiv_25_ptr) + r249_z, dtype=tl.float32) + 0.00000001)
    r249_value = r249_value.to(tl.float32)
    r249_value = tl.broadcast_to(r249_value, [$(512)])
    tl.store($(candidate_vadd_25_ptr) + r249_z, r249_value)
  }

def candidate249Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate249.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate249,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate249Execution

def candidate250 : ComputeKernel :=
  let candidate_vdiv_26_ptr : RegionName := "candidate_vdiv_26"
  let candidate_vadd_26_ptr : RegionName := "candidate_vadd_26"
  triton {
    r250_z = tl.arange($(512))
    r250_value = (tl.load($(candidate_vdiv_26_ptr) + r250_z, dtype=tl.float32) + 0.00000001)
    r250_value = r250_value.to(tl.float32)
    r250_value = tl.broadcast_to(r250_value, [$(512)])
    tl.store($(candidate_vadd_26_ptr) + r250_z, r250_value)
  }

def candidate250Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate250.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate250,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate250Execution

def candidate251 : ComputeKernel :=
  let candidate_vdiv_27_ptr : RegionName := "candidate_vdiv_27"
  let candidate_vadd_27_ptr : RegionName := "candidate_vadd_27"
  triton {
    r251_z = tl.arange($(512))
    r251_value = (tl.load($(candidate_vdiv_27_ptr) + r251_z, dtype=tl.float32) + 0.00000001)
    r251_value = r251_value.to(tl.float32)
    r251_value = tl.broadcast_to(r251_value, [$(512)])
    tl.store($(candidate_vadd_27_ptr) + r251_z, r251_value)
  }

def candidate251Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate251.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate251,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate251Execution

def candidate252 : ComputeKernel :=
  let candidate_vdiv_28_ptr : RegionName := "candidate_vdiv_28"
  let candidate_vadd_28_ptr : RegionName := "candidate_vadd_28"
  triton {
    r252_z = tl.arange($(512))
    r252_value = (tl.load($(candidate_vdiv_28_ptr) + r252_z, dtype=tl.float32) + 0.00000001)
    r252_value = r252_value.to(tl.float32)
    r252_value = tl.broadcast_to(r252_value, [$(512)])
    tl.store($(candidate_vadd_28_ptr) + r252_z, r252_value)
  }

def candidate252Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate252.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate252,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate252Execution

def candidate253 : ComputeKernel :=
  let candidate_vdiv_29_ptr : RegionName := "candidate_vdiv_29"
  let candidate_vadd_29_ptr : RegionName := "candidate_vadd_29"
  triton {
    r253_z = tl.arange($(512))
    r253_value = (tl.load($(candidate_vdiv_29_ptr) + r253_z, dtype=tl.float32) + 0.00000001)
    r253_value = r253_value.to(tl.float32)
    r253_value = tl.broadcast_to(r253_value, [$(512)])
    tl.store($(candidate_vadd_29_ptr) + r253_z, r253_value)
  }

def candidate253Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate253.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate253,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate253Execution

def candidate254 : ComputeKernel :=
  let candidate_vdiv_30_ptr : RegionName := "candidate_vdiv_30"
  let candidate_vadd_30_ptr : RegionName := "candidate_vadd_30"
  triton {
    r254_z = tl.arange($(512))
    r254_value = (tl.load($(candidate_vdiv_30_ptr) + r254_z, dtype=tl.float32) + 0.00000001)
    r254_value = r254_value.to(tl.float32)
    r254_value = tl.broadcast_to(r254_value, [$(512)])
    tl.store($(candidate_vadd_30_ptr) + r254_z, r254_value)
  }

def candidate254Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate254.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate254,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate254Execution

def candidate255 : ComputeKernel :=
  let candidate_vdiv_31_ptr : RegionName := "candidate_vdiv_31"
  let candidate_vadd_31_ptr : RegionName := "candidate_vadd_31"
  triton {
    r255_z = tl.arange($(512))
    r255_value = (tl.load($(candidate_vdiv_31_ptr) + r255_z, dtype=tl.float32) + 0.00000001)
    r255_value = r255_value.to(tl.float32)
    r255_value = tl.broadcast_to(r255_value, [$(512)])
    tl.store($(candidate_vadd_31_ptr) + r255_z, r255_value)
  }

def candidate255Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate255.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate255,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate255Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
