import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def candidate256 : ComputeKernel :=
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  let candidate_vlerp_ptr : RegionName := "candidate_vlerp"
  let candidate_vadd_ptr : RegionName := "candidate_vadd"
  let candidate_vaddcdiv_ptr : RegionName := "candidate_vaddcdiv"
  triton {
    r256_z = tl.arange($(512))
    r256_value = (tl.load($(candidate_vmul_ptr) + r256_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_ptr) + r256_z, dtype=tl.float32) / tl.load($(candidate_vadd_ptr) + r256_z, dtype=tl.float32)))
    r256_value = r256_value.to(tl.float32)
    r256_value = tl.broadcast_to(r256_value, [$(512)])
    tl.store($(candidate_vaddcdiv_ptr) + r256_z, r256_value)
  }

def candidate256Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate256.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate256,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate256Execution

def candidate257 : ComputeKernel :=
  let candidate_vmul_1_ptr : RegionName := "candidate_vmul_1"
  let candidate_vlerp_1_ptr : RegionName := "candidate_vlerp_1"
  let candidate_vadd_1_ptr : RegionName := "candidate_vadd_1"
  let candidate_vaddcdiv_1_ptr : RegionName := "candidate_vaddcdiv_1"
  triton {
    r257_z = tl.arange($(512))
    r257_value = (tl.load($(candidate_vmul_1_ptr) + r257_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_1_ptr) + r257_z, dtype=tl.float32) / tl.load($(candidate_vadd_1_ptr) + r257_z, dtype=tl.float32)))
    r257_value = r257_value.to(tl.float32)
    r257_value = tl.broadcast_to(r257_value, [$(512)])
    tl.store($(candidate_vaddcdiv_1_ptr) + r257_z, r257_value)
  }

def candidate257Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate257.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate257,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate257Execution

def candidate258 : ComputeKernel :=
  let candidate_vmul_2_ptr : RegionName := "candidate_vmul_2"
  let candidate_vlerp_2_ptr : RegionName := "candidate_vlerp_2"
  let candidate_vadd_2_ptr : RegionName := "candidate_vadd_2"
  let candidate_vaddcdiv_2_ptr : RegionName := "candidate_vaddcdiv_2"
  triton {
    r258_z = tl.arange($(512))
    r258_value = (tl.load($(candidate_vmul_2_ptr) + r258_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_2_ptr) + r258_z, dtype=tl.float32) / tl.load($(candidate_vadd_2_ptr) + r258_z, dtype=tl.float32)))
    r258_value = r258_value.to(tl.float32)
    r258_value = tl.broadcast_to(r258_value, [$(512)])
    tl.store($(candidate_vaddcdiv_2_ptr) + r258_z, r258_value)
  }

def candidate258Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate258.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate258,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate258Execution

def candidate259 : ComputeKernel :=
  let candidate_vmul_3_ptr : RegionName := "candidate_vmul_3"
  let candidate_vlerp_3_ptr : RegionName := "candidate_vlerp_3"
  let candidate_vadd_3_ptr : RegionName := "candidate_vadd_3"
  let candidate_vaddcdiv_3_ptr : RegionName := "candidate_vaddcdiv_3"
  triton {
    r259_z = tl.arange($(512))
    r259_value = (tl.load($(candidate_vmul_3_ptr) + r259_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_3_ptr) + r259_z, dtype=tl.float32) / tl.load($(candidate_vadd_3_ptr) + r259_z, dtype=tl.float32)))
    r259_value = r259_value.to(tl.float32)
    r259_value = tl.broadcast_to(r259_value, [$(512)])
    tl.store($(candidate_vaddcdiv_3_ptr) + r259_z, r259_value)
  }

def candidate259Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate259.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate259,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate259Execution

def candidate260 : ComputeKernel :=
  let candidate_vmul_4_ptr : RegionName := "candidate_vmul_4"
  let candidate_vlerp_4_ptr : RegionName := "candidate_vlerp_4"
  let candidate_vadd_4_ptr : RegionName := "candidate_vadd_4"
  let candidate_vaddcdiv_4_ptr : RegionName := "candidate_vaddcdiv_4"
  triton {
    r260_z = tl.arange($(512))
    r260_value = (tl.load($(candidate_vmul_4_ptr) + r260_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_4_ptr) + r260_z, dtype=tl.float32) / tl.load($(candidate_vadd_4_ptr) + r260_z, dtype=tl.float32)))
    r260_value = r260_value.to(tl.float32)
    r260_value = tl.broadcast_to(r260_value, [$(512)])
    tl.store($(candidate_vaddcdiv_4_ptr) + r260_z, r260_value)
  }

def candidate260Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate260.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate260,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate260Execution

def candidate261 : ComputeKernel :=
  let candidate_vmul_5_ptr : RegionName := "candidate_vmul_5"
  let candidate_vlerp_5_ptr : RegionName := "candidate_vlerp_5"
  let candidate_vadd_5_ptr : RegionName := "candidate_vadd_5"
  let candidate_vaddcdiv_5_ptr : RegionName := "candidate_vaddcdiv_5"
  triton {
    r261_z = tl.arange($(512))
    r261_value = (tl.load($(candidate_vmul_5_ptr) + r261_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_5_ptr) + r261_z, dtype=tl.float32) / tl.load($(candidate_vadd_5_ptr) + r261_z, dtype=tl.float32)))
    r261_value = r261_value.to(tl.float32)
    r261_value = tl.broadcast_to(r261_value, [$(512)])
    tl.store($(candidate_vaddcdiv_5_ptr) + r261_z, r261_value)
  }

def candidate261Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate261.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate261,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate261Execution

def candidate262 : ComputeKernel :=
  let candidate_vmul_6_ptr : RegionName := "candidate_vmul_6"
  let candidate_vlerp_6_ptr : RegionName := "candidate_vlerp_6"
  let candidate_vadd_6_ptr : RegionName := "candidate_vadd_6"
  let candidate_vaddcdiv_6_ptr : RegionName := "candidate_vaddcdiv_6"
  triton {
    r262_z = tl.arange($(512))
    r262_value = (tl.load($(candidate_vmul_6_ptr) + r262_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_6_ptr) + r262_z, dtype=tl.float32) / tl.load($(candidate_vadd_6_ptr) + r262_z, dtype=tl.float32)))
    r262_value = r262_value.to(tl.float32)
    r262_value = tl.broadcast_to(r262_value, [$(512)])
    tl.store($(candidate_vaddcdiv_6_ptr) + r262_z, r262_value)
  }

def candidate262Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate262.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate262,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate262Execution

def candidate263 : ComputeKernel :=
  let candidate_vmul_7_ptr : RegionName := "candidate_vmul_7"
  let candidate_vlerp_7_ptr : RegionName := "candidate_vlerp_7"
  let candidate_vadd_7_ptr : RegionName := "candidate_vadd_7"
  let candidate_vaddcdiv_7_ptr : RegionName := "candidate_vaddcdiv_7"
  triton {
    r263_z = tl.arange($(512))
    r263_value = (tl.load($(candidate_vmul_7_ptr) + r263_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_7_ptr) + r263_z, dtype=tl.float32) / tl.load($(candidate_vadd_7_ptr) + r263_z, dtype=tl.float32)))
    r263_value = r263_value.to(tl.float32)
    r263_value = tl.broadcast_to(r263_value, [$(512)])
    tl.store($(candidate_vaddcdiv_7_ptr) + r263_z, r263_value)
  }

def candidate263Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate263.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate263,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate263Execution

def candidate264 : ComputeKernel :=
  let candidate_vmul_8_ptr : RegionName := "candidate_vmul_8"
  let candidate_vlerp_8_ptr : RegionName := "candidate_vlerp_8"
  let candidate_vadd_8_ptr : RegionName := "candidate_vadd_8"
  let candidate_vaddcdiv_8_ptr : RegionName := "candidate_vaddcdiv_8"
  triton {
    r264_z = tl.arange($(512))
    r264_value = (tl.load($(candidate_vmul_8_ptr) + r264_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_8_ptr) + r264_z, dtype=tl.float32) / tl.load($(candidate_vadd_8_ptr) + r264_z, dtype=tl.float32)))
    r264_value = r264_value.to(tl.float32)
    r264_value = tl.broadcast_to(r264_value, [$(512)])
    tl.store($(candidate_vaddcdiv_8_ptr) + r264_z, r264_value)
  }

def candidate264Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate264.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate264,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate264Execution

def candidate265 : ComputeKernel :=
  let candidate_vmul_9_ptr : RegionName := "candidate_vmul_9"
  let candidate_vlerp_9_ptr : RegionName := "candidate_vlerp_9"
  let candidate_vadd_9_ptr : RegionName := "candidate_vadd_9"
  let candidate_vaddcdiv_9_ptr : RegionName := "candidate_vaddcdiv_9"
  triton {
    r265_z = tl.arange($(512))
    r265_value = (tl.load($(candidate_vmul_9_ptr) + r265_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_9_ptr) + r265_z, dtype=tl.float32) / tl.load($(candidate_vadd_9_ptr) + r265_z, dtype=tl.float32)))
    r265_value = r265_value.to(tl.float32)
    r265_value = tl.broadcast_to(r265_value, [$(512)])
    tl.store($(candidate_vaddcdiv_9_ptr) + r265_z, r265_value)
  }

def candidate265Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate265.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate265,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate265Execution

def candidate266 : ComputeKernel :=
  let candidate_vmul_10_ptr : RegionName := "candidate_vmul_10"
  let candidate_vlerp_10_ptr : RegionName := "candidate_vlerp_10"
  let candidate_vadd_10_ptr : RegionName := "candidate_vadd_10"
  let candidate_vaddcdiv_10_ptr : RegionName := "candidate_vaddcdiv_10"
  triton {
    r266_z = tl.arange($(512))
    r266_value = (tl.load($(candidate_vmul_10_ptr) + r266_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_10_ptr) + r266_z, dtype=tl.float32) / tl.load($(candidate_vadd_10_ptr) + r266_z, dtype=tl.float32)))
    r266_value = r266_value.to(tl.float32)
    r266_value = tl.broadcast_to(r266_value, [$(512)])
    tl.store($(candidate_vaddcdiv_10_ptr) + r266_z, r266_value)
  }

def candidate266Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate266.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate266,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate266Execution

def candidate267 : ComputeKernel :=
  let candidate_vmul_11_ptr : RegionName := "candidate_vmul_11"
  let candidate_vlerp_11_ptr : RegionName := "candidate_vlerp_11"
  let candidate_vadd_11_ptr : RegionName := "candidate_vadd_11"
  let candidate_vaddcdiv_11_ptr : RegionName := "candidate_vaddcdiv_11"
  triton {
    r267_z = tl.arange($(512))
    r267_value = (tl.load($(candidate_vmul_11_ptr) + r267_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_11_ptr) + r267_z, dtype=tl.float32) / tl.load($(candidate_vadd_11_ptr) + r267_z, dtype=tl.float32)))
    r267_value = r267_value.to(tl.float32)
    r267_value = tl.broadcast_to(r267_value, [$(512)])
    tl.store($(candidate_vaddcdiv_11_ptr) + r267_z, r267_value)
  }

def candidate267Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate267.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate267,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate267Execution

def candidate268 : ComputeKernel :=
  let candidate_vmul_12_ptr : RegionName := "candidate_vmul_12"
  let candidate_vlerp_12_ptr : RegionName := "candidate_vlerp_12"
  let candidate_vadd_12_ptr : RegionName := "candidate_vadd_12"
  let candidate_vaddcdiv_12_ptr : RegionName := "candidate_vaddcdiv_12"
  triton {
    r268_z = tl.arange($(512))
    r268_value = (tl.load($(candidate_vmul_12_ptr) + r268_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_12_ptr) + r268_z, dtype=tl.float32) / tl.load($(candidate_vadd_12_ptr) + r268_z, dtype=tl.float32)))
    r268_value = r268_value.to(tl.float32)
    r268_value = tl.broadcast_to(r268_value, [$(512)])
    tl.store($(candidate_vaddcdiv_12_ptr) + r268_z, r268_value)
  }

def candidate268Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate268.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate268,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate268Execution

def candidate269 : ComputeKernel :=
  let candidate_vmul_13_ptr : RegionName := "candidate_vmul_13"
  let candidate_vlerp_13_ptr : RegionName := "candidate_vlerp_13"
  let candidate_vadd_13_ptr : RegionName := "candidate_vadd_13"
  let candidate_vaddcdiv_13_ptr : RegionName := "candidate_vaddcdiv_13"
  triton {
    r269_z = tl.arange($(512))
    r269_value = (tl.load($(candidate_vmul_13_ptr) + r269_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_13_ptr) + r269_z, dtype=tl.float32) / tl.load($(candidate_vadd_13_ptr) + r269_z, dtype=tl.float32)))
    r269_value = r269_value.to(tl.float32)
    r269_value = tl.broadcast_to(r269_value, [$(512)])
    tl.store($(candidate_vaddcdiv_13_ptr) + r269_z, r269_value)
  }

def candidate269Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate269.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate269,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate269Execution

def candidate270 : ComputeKernel :=
  let candidate_vmul_14_ptr : RegionName := "candidate_vmul_14"
  let candidate_vlerp_14_ptr : RegionName := "candidate_vlerp_14"
  let candidate_vadd_14_ptr : RegionName := "candidate_vadd_14"
  let candidate_vaddcdiv_14_ptr : RegionName := "candidate_vaddcdiv_14"
  triton {
    r270_z = tl.arange($(512))
    r270_value = (tl.load($(candidate_vmul_14_ptr) + r270_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_14_ptr) + r270_z, dtype=tl.float32) / tl.load($(candidate_vadd_14_ptr) + r270_z, dtype=tl.float32)))
    r270_value = r270_value.to(tl.float32)
    r270_value = tl.broadcast_to(r270_value, [$(512)])
    tl.store($(candidate_vaddcdiv_14_ptr) + r270_z, r270_value)
  }

def candidate270Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate270.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate270,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate270Execution

def candidate271 : ComputeKernel :=
  let candidate_vmul_15_ptr : RegionName := "candidate_vmul_15"
  let candidate_vlerp_15_ptr : RegionName := "candidate_vlerp_15"
  let candidate_vadd_15_ptr : RegionName := "candidate_vadd_15"
  let candidate_vaddcdiv_15_ptr : RegionName := "candidate_vaddcdiv_15"
  triton {
    r271_z = tl.arange($(512))
    r271_value = (tl.load($(candidate_vmul_15_ptr) + r271_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_15_ptr) + r271_z, dtype=tl.float32) / tl.load($(candidate_vadd_15_ptr) + r271_z, dtype=tl.float32)))
    r271_value = r271_value.to(tl.float32)
    r271_value = tl.broadcast_to(r271_value, [$(512)])
    tl.store($(candidate_vaddcdiv_15_ptr) + r271_z, r271_value)
  }

def candidate271Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate271.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate271,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate271Execution

def candidate272 : ComputeKernel :=
  let candidate_vmul_16_ptr : RegionName := "candidate_vmul_16"
  let candidate_vlerp_16_ptr : RegionName := "candidate_vlerp_16"
  let candidate_vadd_16_ptr : RegionName := "candidate_vadd_16"
  let candidate_vaddcdiv_16_ptr : RegionName := "candidate_vaddcdiv_16"
  triton {
    r272_z = tl.arange($(512))
    r272_value = (tl.load($(candidate_vmul_16_ptr) + r272_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_16_ptr) + r272_z, dtype=tl.float32) / tl.load($(candidate_vadd_16_ptr) + r272_z, dtype=tl.float32)))
    r272_value = r272_value.to(tl.float32)
    r272_value = tl.broadcast_to(r272_value, [$(512)])
    tl.store($(candidate_vaddcdiv_16_ptr) + r272_z, r272_value)
  }

def candidate272Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate272.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate272,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate272Execution

def candidate273 : ComputeKernel :=
  let candidate_vmul_17_ptr : RegionName := "candidate_vmul_17"
  let candidate_vlerp_17_ptr : RegionName := "candidate_vlerp_17"
  let candidate_vadd_17_ptr : RegionName := "candidate_vadd_17"
  let candidate_vaddcdiv_17_ptr : RegionName := "candidate_vaddcdiv_17"
  triton {
    r273_z = tl.arange($(512))
    r273_value = (tl.load($(candidate_vmul_17_ptr) + r273_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_17_ptr) + r273_z, dtype=tl.float32) / tl.load($(candidate_vadd_17_ptr) + r273_z, dtype=tl.float32)))
    r273_value = r273_value.to(tl.float32)
    r273_value = tl.broadcast_to(r273_value, [$(512)])
    tl.store($(candidate_vaddcdiv_17_ptr) + r273_z, r273_value)
  }

def candidate273Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate273.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate273,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate273Execution

def candidate274 : ComputeKernel :=
  let candidate_vmul_18_ptr : RegionName := "candidate_vmul_18"
  let candidate_vlerp_18_ptr : RegionName := "candidate_vlerp_18"
  let candidate_vadd_18_ptr : RegionName := "candidate_vadd_18"
  let candidate_vaddcdiv_18_ptr : RegionName := "candidate_vaddcdiv_18"
  triton {
    r274_z = tl.arange($(512))
    r274_value = (tl.load($(candidate_vmul_18_ptr) + r274_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_18_ptr) + r274_z, dtype=tl.float32) / tl.load($(candidate_vadd_18_ptr) + r274_z, dtype=tl.float32)))
    r274_value = r274_value.to(tl.float32)
    r274_value = tl.broadcast_to(r274_value, [$(512)])
    tl.store($(candidate_vaddcdiv_18_ptr) + r274_z, r274_value)
  }

def candidate274Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate274.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate274,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate274Execution

def candidate275 : ComputeKernel :=
  let candidate_vmul_19_ptr : RegionName := "candidate_vmul_19"
  let candidate_vlerp_19_ptr : RegionName := "candidate_vlerp_19"
  let candidate_vadd_19_ptr : RegionName := "candidate_vadd_19"
  let candidate_vaddcdiv_19_ptr : RegionName := "candidate_vaddcdiv_19"
  triton {
    r275_z = tl.arange($(512))
    r275_value = (tl.load($(candidate_vmul_19_ptr) + r275_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_19_ptr) + r275_z, dtype=tl.float32) / tl.load($(candidate_vadd_19_ptr) + r275_z, dtype=tl.float32)))
    r275_value = r275_value.to(tl.float32)
    r275_value = tl.broadcast_to(r275_value, [$(512)])
    tl.store($(candidate_vaddcdiv_19_ptr) + r275_z, r275_value)
  }

def candidate275Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate275.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate275,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate275Execution

def candidate276 : ComputeKernel :=
  let candidate_vmul_20_ptr : RegionName := "candidate_vmul_20"
  let candidate_vlerp_20_ptr : RegionName := "candidate_vlerp_20"
  let candidate_vadd_20_ptr : RegionName := "candidate_vadd_20"
  let candidate_vaddcdiv_20_ptr : RegionName := "candidate_vaddcdiv_20"
  triton {
    r276_z = tl.arange($(512))
    r276_value = (tl.load($(candidate_vmul_20_ptr) + r276_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_20_ptr) + r276_z, dtype=tl.float32) / tl.load($(candidate_vadd_20_ptr) + r276_z, dtype=tl.float32)))
    r276_value = r276_value.to(tl.float32)
    r276_value = tl.broadcast_to(r276_value, [$(512)])
    tl.store($(candidate_vaddcdiv_20_ptr) + r276_z, r276_value)
  }

def candidate276Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate276.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate276,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate276Execution

def candidate277 : ComputeKernel :=
  let candidate_vmul_21_ptr : RegionName := "candidate_vmul_21"
  let candidate_vlerp_21_ptr : RegionName := "candidate_vlerp_21"
  let candidate_vadd_21_ptr : RegionName := "candidate_vadd_21"
  let candidate_vaddcdiv_21_ptr : RegionName := "candidate_vaddcdiv_21"
  triton {
    r277_z = tl.arange($(512))
    r277_value = (tl.load($(candidate_vmul_21_ptr) + r277_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_21_ptr) + r277_z, dtype=tl.float32) / tl.load($(candidate_vadd_21_ptr) + r277_z, dtype=tl.float32)))
    r277_value = r277_value.to(tl.float32)
    r277_value = tl.broadcast_to(r277_value, [$(512)])
    tl.store($(candidate_vaddcdiv_21_ptr) + r277_z, r277_value)
  }

def candidate277Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate277.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate277,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate277Execution

def candidate278 : ComputeKernel :=
  let candidate_vmul_22_ptr : RegionName := "candidate_vmul_22"
  let candidate_vlerp_22_ptr : RegionName := "candidate_vlerp_22"
  let candidate_vadd_22_ptr : RegionName := "candidate_vadd_22"
  let candidate_vaddcdiv_22_ptr : RegionName := "candidate_vaddcdiv_22"
  triton {
    r278_z = tl.arange($(512))
    r278_value = (tl.load($(candidate_vmul_22_ptr) + r278_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_22_ptr) + r278_z, dtype=tl.float32) / tl.load($(candidate_vadd_22_ptr) + r278_z, dtype=tl.float32)))
    r278_value = r278_value.to(tl.float32)
    r278_value = tl.broadcast_to(r278_value, [$(512)])
    tl.store($(candidate_vaddcdiv_22_ptr) + r278_z, r278_value)
  }

def candidate278Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate278.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate278,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate278Execution

def candidate279 : ComputeKernel :=
  let candidate_vmul_23_ptr : RegionName := "candidate_vmul_23"
  let candidate_vlerp_23_ptr : RegionName := "candidate_vlerp_23"
  let candidate_vadd_23_ptr : RegionName := "candidate_vadd_23"
  let candidate_vaddcdiv_23_ptr : RegionName := "candidate_vaddcdiv_23"
  triton {
    r279_z = tl.arange($(512))
    r279_value = (tl.load($(candidate_vmul_23_ptr) + r279_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_23_ptr) + r279_z, dtype=tl.float32) / tl.load($(candidate_vadd_23_ptr) + r279_z, dtype=tl.float32)))
    r279_value = r279_value.to(tl.float32)
    r279_value = tl.broadcast_to(r279_value, [$(512)])
    tl.store($(candidate_vaddcdiv_23_ptr) + r279_z, r279_value)
  }

def candidate279Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate279.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate279,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate279Execution

def candidate280 : ComputeKernel :=
  let candidate_vmul_24_ptr : RegionName := "candidate_vmul_24"
  let candidate_vlerp_24_ptr : RegionName := "candidate_vlerp_24"
  let candidate_vadd_24_ptr : RegionName := "candidate_vadd_24"
  let candidate_vaddcdiv_24_ptr : RegionName := "candidate_vaddcdiv_24"
  triton {
    r280_z = tl.arange($(512))
    r280_value = (tl.load($(candidate_vmul_24_ptr) + r280_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_24_ptr) + r280_z, dtype=tl.float32) / tl.load($(candidate_vadd_24_ptr) + r280_z, dtype=tl.float32)))
    r280_value = r280_value.to(tl.float32)
    r280_value = tl.broadcast_to(r280_value, [$(512)])
    tl.store($(candidate_vaddcdiv_24_ptr) + r280_z, r280_value)
  }

def candidate280Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate280.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate280,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate280Execution

def candidate281 : ComputeKernel :=
  let candidate_vmul_25_ptr : RegionName := "candidate_vmul_25"
  let candidate_vlerp_25_ptr : RegionName := "candidate_vlerp_25"
  let candidate_vadd_25_ptr : RegionName := "candidate_vadd_25"
  let candidate_vaddcdiv_25_ptr : RegionName := "candidate_vaddcdiv_25"
  triton {
    r281_z = tl.arange($(512))
    r281_value = (tl.load($(candidate_vmul_25_ptr) + r281_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_25_ptr) + r281_z, dtype=tl.float32) / tl.load($(candidate_vadd_25_ptr) + r281_z, dtype=tl.float32)))
    r281_value = r281_value.to(tl.float32)
    r281_value = tl.broadcast_to(r281_value, [$(512)])
    tl.store($(candidate_vaddcdiv_25_ptr) + r281_z, r281_value)
  }

def candidate281Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate281.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate281,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate281Execution

def candidate282 : ComputeKernel :=
  let candidate_vmul_26_ptr : RegionName := "candidate_vmul_26"
  let candidate_vlerp_26_ptr : RegionName := "candidate_vlerp_26"
  let candidate_vadd_26_ptr : RegionName := "candidate_vadd_26"
  let candidate_vaddcdiv_26_ptr : RegionName := "candidate_vaddcdiv_26"
  triton {
    r282_z = tl.arange($(512))
    r282_value = (tl.load($(candidate_vmul_26_ptr) + r282_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_26_ptr) + r282_z, dtype=tl.float32) / tl.load($(candidate_vadd_26_ptr) + r282_z, dtype=tl.float32)))
    r282_value = r282_value.to(tl.float32)
    r282_value = tl.broadcast_to(r282_value, [$(512)])
    tl.store($(candidate_vaddcdiv_26_ptr) + r282_z, r282_value)
  }

def candidate282Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate282.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate282,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate282Execution

def candidate283 : ComputeKernel :=
  let candidate_vmul_27_ptr : RegionName := "candidate_vmul_27"
  let candidate_vlerp_27_ptr : RegionName := "candidate_vlerp_27"
  let candidate_vadd_27_ptr : RegionName := "candidate_vadd_27"
  let candidate_vaddcdiv_27_ptr : RegionName := "candidate_vaddcdiv_27"
  triton {
    r283_z = tl.arange($(512))
    r283_value = (tl.load($(candidate_vmul_27_ptr) + r283_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_27_ptr) + r283_z, dtype=tl.float32) / tl.load($(candidate_vadd_27_ptr) + r283_z, dtype=tl.float32)))
    r283_value = r283_value.to(tl.float32)
    r283_value = tl.broadcast_to(r283_value, [$(512)])
    tl.store($(candidate_vaddcdiv_27_ptr) + r283_z, r283_value)
  }

def candidate283Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate283.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate283,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate283Execution

def candidate284 : ComputeKernel :=
  let candidate_vmul_28_ptr : RegionName := "candidate_vmul_28"
  let candidate_vlerp_28_ptr : RegionName := "candidate_vlerp_28"
  let candidate_vadd_28_ptr : RegionName := "candidate_vadd_28"
  let candidate_vaddcdiv_28_ptr : RegionName := "candidate_vaddcdiv_28"
  triton {
    r284_z = tl.arange($(512))
    r284_value = (tl.load($(candidate_vmul_28_ptr) + r284_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_28_ptr) + r284_z, dtype=tl.float32) / tl.load($(candidate_vadd_28_ptr) + r284_z, dtype=tl.float32)))
    r284_value = r284_value.to(tl.float32)
    r284_value = tl.broadcast_to(r284_value, [$(512)])
    tl.store($(candidate_vaddcdiv_28_ptr) + r284_z, r284_value)
  }

def candidate284Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate284.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate284,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate284Execution

def candidate285 : ComputeKernel :=
  let candidate_vmul_29_ptr : RegionName := "candidate_vmul_29"
  let candidate_vlerp_29_ptr : RegionName := "candidate_vlerp_29"
  let candidate_vadd_29_ptr : RegionName := "candidate_vadd_29"
  let candidate_vaddcdiv_29_ptr : RegionName := "candidate_vaddcdiv_29"
  triton {
    r285_z = tl.arange($(512))
    r285_value = (tl.load($(candidate_vmul_29_ptr) + r285_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_29_ptr) + r285_z, dtype=tl.float32) / tl.load($(candidate_vadd_29_ptr) + r285_z, dtype=tl.float32)))
    r285_value = r285_value.to(tl.float32)
    r285_value = tl.broadcast_to(r285_value, [$(512)])
    tl.store($(candidate_vaddcdiv_29_ptr) + r285_z, r285_value)
  }

def candidate285Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate285.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate285,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate285Execution

def candidate286 : ComputeKernel :=
  let candidate_vmul_30_ptr : RegionName := "candidate_vmul_30"
  let candidate_vlerp_30_ptr : RegionName := "candidate_vlerp_30"
  let candidate_vadd_30_ptr : RegionName := "candidate_vadd_30"
  let candidate_vaddcdiv_30_ptr : RegionName := "candidate_vaddcdiv_30"
  triton {
    r286_z = tl.arange($(512))
    r286_value = (tl.load($(candidate_vmul_30_ptr) + r286_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_30_ptr) + r286_z, dtype=tl.float32) / tl.load($(candidate_vadd_30_ptr) + r286_z, dtype=tl.float32)))
    r286_value = r286_value.to(tl.float32)
    r286_value = tl.broadcast_to(r286_value, [$(512)])
    tl.store($(candidate_vaddcdiv_30_ptr) + r286_z, r286_value)
  }

def candidate286Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate286.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate286,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate286Execution

def candidate287 : ComputeKernel :=
  let candidate_vmul_31_ptr : RegionName := "candidate_vmul_31"
  let candidate_vlerp_31_ptr : RegionName := "candidate_vlerp_31"
  let candidate_vadd_31_ptr : RegionName := "candidate_vadd_31"
  let candidate_vaddcdiv_31_ptr : RegionName := "candidate_vaddcdiv_31"
  triton {
    r287_z = tl.arange($(512))
    r287_value = (tl.load($(candidate_vmul_31_ptr) + r287_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(candidate_vlerp_31_ptr) + r287_z, dtype=tl.float32) / tl.load($(candidate_vadd_31_ptr) + r287_z, dtype=tl.float32)))
    r287_value = r287_value.to(tl.float32)
    r287_value = tl.broadcast_to(r287_value, [$(512)])
    tl.store($(candidate_vaddcdiv_31_ptr) + r287_z, r287_value)
  }

def candidate287Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate287.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate287,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate287Execution

def candidate288 : ComputeKernel :=
  let candidate_vaddcdiv_ptr : RegionName := "candidate_vaddcdiv"
  let candidate_vaddcdiv_1_ptr : RegionName := "candidate_vaddcdiv_1"
  let candidate_vaddcdiv_2_ptr : RegionName := "candidate_vaddcdiv_2"
  let candidate_vaddcdiv_3_ptr : RegionName := "candidate_vaddcdiv_3"
  let candidate_vaddcdiv_4_ptr : RegionName := "candidate_vaddcdiv_4"
  let candidate_vaddcdiv_5_ptr : RegionName := "candidate_vaddcdiv_5"
  let candidate_vaddcdiv_6_ptr : RegionName := "candidate_vaddcdiv_6"
  let candidate_vaddcdiv_7_ptr : RegionName := "candidate_vaddcdiv_7"
  let candidate_vaddcdiv_8_ptr : RegionName := "candidate_vaddcdiv_8"
  let candidate_vaddcdiv_9_ptr : RegionName := "candidate_vaddcdiv_9"
  let candidate_vaddcdiv_10_ptr : RegionName := "candidate_vaddcdiv_10"
  let candidate_vaddcdiv_11_ptr : RegionName := "candidate_vaddcdiv_11"
  let candidate_vaddcdiv_12_ptr : RegionName := "candidate_vaddcdiv_12"
  let candidate_vaddcdiv_13_ptr : RegionName := "candidate_vaddcdiv_13"
  let candidate_vaddcdiv_14_ptr : RegionName := "candidate_vaddcdiv_14"
  let candidate_vaddcdiv_15_ptr : RegionName := "candidate_vaddcdiv_15"
  let candidate_vaddcdiv_16_ptr : RegionName := "candidate_vaddcdiv_16"
  let candidate_vaddcdiv_17_ptr : RegionName := "candidate_vaddcdiv_17"
  let candidate_vaddcdiv_18_ptr : RegionName := "candidate_vaddcdiv_18"
  let candidate_vaddcdiv_19_ptr : RegionName := "candidate_vaddcdiv_19"
  let candidate_vaddcdiv_20_ptr : RegionName := "candidate_vaddcdiv_20"
  let candidate_vaddcdiv_21_ptr : RegionName := "candidate_vaddcdiv_21"
  let candidate_vaddcdiv_22_ptr : RegionName := "candidate_vaddcdiv_22"
  let candidate_vaddcdiv_23_ptr : RegionName := "candidate_vaddcdiv_23"
  let candidate_vaddcdiv_24_ptr : RegionName := "candidate_vaddcdiv_24"
  let candidate_vaddcdiv_25_ptr : RegionName := "candidate_vaddcdiv_25"
  let candidate_vaddcdiv_26_ptr : RegionName := "candidate_vaddcdiv_26"
  let candidate_vaddcdiv_27_ptr : RegionName := "candidate_vaddcdiv_27"
  let candidate_vaddcdiv_28_ptr : RegionName := "candidate_vaddcdiv_28"
  let candidate_vaddcdiv_29_ptr : RegionName := "candidate_vaddcdiv_29"
  let candidate_vaddcdiv_30_ptr : RegionName := "candidate_vaddcdiv_30"
  let candidate_vaddcdiv_31_ptr : RegionName := "candidate_vaddcdiv_31"
  let candidate_vstack_ptr : RegionName := "candidate_vstack"
  triton {
    r288_z = tl.arange($(16384))
    r288_value = tl.where(((r288_z / $(512)) % $(32)) < $(1), tl.load($(candidate_vaddcdiv_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(2), tl.load($(candidate_vaddcdiv_1_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(3), tl.load($(candidate_vaddcdiv_2_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(4), tl.load($(candidate_vaddcdiv_3_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(5), tl.load($(candidate_vaddcdiv_4_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(6), tl.load($(candidate_vaddcdiv_5_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(7), tl.load($(candidate_vaddcdiv_6_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(8), tl.load($(candidate_vaddcdiv_7_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(9), tl.load($(candidate_vaddcdiv_8_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(10), tl.load($(candidate_vaddcdiv_9_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(11), tl.load($(candidate_vaddcdiv_10_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(12), tl.load($(candidate_vaddcdiv_11_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(13), tl.load($(candidate_vaddcdiv_12_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(14), tl.load($(candidate_vaddcdiv_13_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(15), tl.load($(candidate_vaddcdiv_14_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(16), tl.load($(candidate_vaddcdiv_15_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(17), tl.load($(candidate_vaddcdiv_16_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(18), tl.load($(candidate_vaddcdiv_17_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(19), tl.load($(candidate_vaddcdiv_18_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(20), tl.load($(candidate_vaddcdiv_19_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(21), tl.load($(candidate_vaddcdiv_20_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(22), tl.load($(candidate_vaddcdiv_21_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(23), tl.load($(candidate_vaddcdiv_22_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(24), tl.load($(candidate_vaddcdiv_23_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(25), tl.load($(candidate_vaddcdiv_24_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(26), tl.load($(candidate_vaddcdiv_25_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(27), tl.load($(candidate_vaddcdiv_26_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(28), tl.load($(candidate_vaddcdiv_27_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(29), tl.load($(candidate_vaddcdiv_28_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(30), tl.load($(candidate_vaddcdiv_29_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(31), tl.load($(candidate_vaddcdiv_30_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.load($(candidate_vaddcdiv_31_ptr) + (r288_z % $(512)), dtype=tl.float32))))))))))))))))))))))))))))))))
    r288_value = r288_value.to(tl.float32)
    r288_value = tl.broadcast_to(r288_value, [$(16384)])
    tl.store($(candidate_vstack_ptr) + r288_z, r288_value)
  }

def candidate288Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate288.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate288,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate288Execution

def candidate289 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let candidate_vstack_ptr : RegionName := "candidate_vstack"
  triton {
    z = tl.arange($(16384))
    value = tl.load($(candidate_vstack_ptr) + ((((z / $(512)) % $(32)) * $(512)) + (z % $(512))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(16384)])
    tl.store($(out_ptr) + z, value)
  }

def candidate289Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate289.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate289,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate289Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
