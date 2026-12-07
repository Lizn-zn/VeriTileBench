import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def original64 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_14_ptr : RegionName := "vmul_14"
  triton {
    r64_z = tl.arange($(512))
    r64_value = (tl.load($(parameter0_ptr) + (r64_z + $(3584)), dtype=tl.float32) * 0.99999)
    r64_value = r64_value.to(tl.float32)
    r64_value = tl.broadcast_to(r64_value, [$(512)])
    tl.store($(vmul_14_ptr) + r64_z, r64_value)
  }

def original64Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original64.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original64,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original64Execution

def original65 : ComputeKernel :=
  let vto_copy_7_ptr : RegionName := "vto_copy_7"
  let vlerp_7_ptr : RegionName := "vlerp_7"
  triton {
    r65_z = tl.arange($(512))
    r65_value = (0.0 + (tl.load($(vto_copy_7_ptr) + r65_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r65_value = r65_value.to(tl.float32)
    r65_value = tl.broadcast_to(r65_value, [$(512)])
    tl.store($(vlerp_7_ptr) + r65_z, r65_value)
  }

def original65Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original65.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original65,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original65Execution

def original66 : ComputeKernel :=
  let vmul_15_ptr : RegionName := "vmul_15"
  triton {
    r66_z = tl.arange($(512))
    r66_value = (0.0 * 0.999)
    r66_value = r66_value.to(tl.float32)
    r66_value = tl.broadcast_to(r66_value, [$(512)])
    tl.store($(vmul_15_ptr) + r66_z, r66_value)
  }

def original66Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original66.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original66,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original66Execution

def original67 : ComputeKernel :=
  let vto_copy_7_ptr : RegionName := "vto_copy_7"
  let vmul_15_ptr : RegionName := "vmul_15"
  let vaddcmul_7_ptr : RegionName := "vaddcmul_7"
  triton {
    r67_z = tl.arange($(512))
    r67_value = (tl.load($(vmul_15_ptr) + r67_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_7_ptr) + r67_z, dtype=tl.float32) * tl.load($(vto_copy_7_ptr) + r67_z, dtype=tl.float32))
    r67_value = r67_value.to(tl.float32)
    r67_value = tl.broadcast_to(r67_value, [$(512)])
    tl.store($(vaddcmul_7_ptr) + r67_z, r67_value)
  }

def original67Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original67.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original67,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original67Execution

def original68 : ComputeKernel :=
  let vaddcmul_7_ptr : RegionName := "vaddcmul_7"
  let vsqrt_7_ptr : RegionName := "vsqrt_7"
  triton {
    r68_z = tl.arange($(512))
    r68_value = tl.sqrt(tl.load($(vaddcmul_7_ptr) + r68_z, dtype=tl.float32))
    r68_value = r68_value.to(tl.float32)
    r68_value = tl.broadcast_to(r68_value, [$(512)])
    tl.store($(vsqrt_7_ptr) + r68_z, r68_value)
  }

def original68Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original68.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original68,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original68Execution

def original69 : ComputeKernel :=
  let vsqrt_7_ptr : RegionName := "vsqrt_7"
  let vdiv_7_ptr : RegionName := "vdiv_7"
  triton {
    r69_z = tl.arange($(512))
    r69_value = (tl.load($(vsqrt_7_ptr) + r69_z, dtype=tl.float32) / 0.031622776601683805)
    r69_value = r69_value.to(tl.float32)
    r69_value = tl.broadcast_to(r69_value, [$(512)])
    tl.store($(vdiv_7_ptr) + r69_z, r69_value)
  }

def original69Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original69.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original69,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original69Execution

def original70 : ComputeKernel :=
  let vdiv_7_ptr : RegionName := "vdiv_7"
  let vadd_7_ptr : RegionName := "vadd_7"
  triton {
    r70_z = tl.arange($(512))
    r70_value = (tl.load($(vdiv_7_ptr) + r70_z, dtype=tl.float32) + 0.00000001)
    r70_value = r70_value.to(tl.float32)
    r70_value = tl.broadcast_to(r70_value, [$(512)])
    tl.store($(vadd_7_ptr) + r70_z, r70_value)
  }

def original70Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original70.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original70,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original70Execution

def original71 : ComputeKernel :=
  let vmul_14_ptr : RegionName := "vmul_14"
  let vlerp_7_ptr : RegionName := "vlerp_7"
  let vadd_7_ptr : RegionName := "vadd_7"
  let vaddcdiv_7_ptr : RegionName := "vaddcdiv_7"
  triton {
    r71_z = tl.arange($(512))
    r71_value = (tl.load($(vmul_14_ptr) + r71_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_7_ptr) + r71_z, dtype=tl.float32) / tl.load($(vadd_7_ptr) + r71_z, dtype=tl.float32)))
    r71_value = r71_value.to(tl.float32)
    r71_value = tl.broadcast_to(r71_value, [$(512)])
    tl.store($(vaddcdiv_7_ptr) + r71_z, r71_value)
  }

def original71Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original71.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original71,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original71Execution

def original72 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_8_ptr : RegionName := "vto_copy_8"
  triton {
    r72_z = tl.arange($(512))
    r72_value = tl.load($(input0_ptr) + (r72_z + $(4096)), dtype=tl.bfloat16)
    r72_value = r72_value.to(tl.float32)
    r72_value = tl.broadcast_to(r72_value, [$(512)])
    tl.store($(vto_copy_8_ptr) + r72_z, r72_value)
  }

def original72Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original72.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original72,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original72Execution

def original73 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_16_ptr : RegionName := "vmul_16"
  triton {
    r73_z = tl.arange($(512))
    r73_value = (tl.load($(parameter0_ptr) + (r73_z + $(4096)), dtype=tl.float32) * 0.99999)
    r73_value = r73_value.to(tl.float32)
    r73_value = tl.broadcast_to(r73_value, [$(512)])
    tl.store($(vmul_16_ptr) + r73_z, r73_value)
  }

def original73Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original73.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original73,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original73Execution

def original74 : ComputeKernel :=
  let vto_copy_8_ptr : RegionName := "vto_copy_8"
  let vlerp_8_ptr : RegionName := "vlerp_8"
  triton {
    r74_z = tl.arange($(512))
    r74_value = (0.0 + (tl.load($(vto_copy_8_ptr) + r74_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r74_value = r74_value.to(tl.float32)
    r74_value = tl.broadcast_to(r74_value, [$(512)])
    tl.store($(vlerp_8_ptr) + r74_z, r74_value)
  }

def original74Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original74.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original74,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original74Execution

def original75 : ComputeKernel :=
  let vmul_17_ptr : RegionName := "vmul_17"
  triton {
    r75_z = tl.arange($(512))
    r75_value = (0.0 * 0.999)
    r75_value = r75_value.to(tl.float32)
    r75_value = tl.broadcast_to(r75_value, [$(512)])
    tl.store($(vmul_17_ptr) + r75_z, r75_value)
  }

def original75Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original75.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original75,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original75Execution

def original76 : ComputeKernel :=
  let vto_copy_8_ptr : RegionName := "vto_copy_8"
  let vmul_17_ptr : RegionName := "vmul_17"
  let vaddcmul_8_ptr : RegionName := "vaddcmul_8"
  triton {
    r76_z = tl.arange($(512))
    r76_value = (tl.load($(vmul_17_ptr) + r76_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_8_ptr) + r76_z, dtype=tl.float32) * tl.load($(vto_copy_8_ptr) + r76_z, dtype=tl.float32))
    r76_value = r76_value.to(tl.float32)
    r76_value = tl.broadcast_to(r76_value, [$(512)])
    tl.store($(vaddcmul_8_ptr) + r76_z, r76_value)
  }

def original76Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original76.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original76,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original76Execution

def original77 : ComputeKernel :=
  let vaddcmul_8_ptr : RegionName := "vaddcmul_8"
  let vsqrt_8_ptr : RegionName := "vsqrt_8"
  triton {
    r77_z = tl.arange($(512))
    r77_value = tl.sqrt(tl.load($(vaddcmul_8_ptr) + r77_z, dtype=tl.float32))
    r77_value = r77_value.to(tl.float32)
    r77_value = tl.broadcast_to(r77_value, [$(512)])
    tl.store($(vsqrt_8_ptr) + r77_z, r77_value)
  }

def original77Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original77.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original77,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original77Execution

def original78 : ComputeKernel :=
  let vsqrt_8_ptr : RegionName := "vsqrt_8"
  let vdiv_8_ptr : RegionName := "vdiv_8"
  triton {
    r78_z = tl.arange($(512))
    r78_value = (tl.load($(vsqrt_8_ptr) + r78_z, dtype=tl.float32) / 0.031622776601683805)
    r78_value = r78_value.to(tl.float32)
    r78_value = tl.broadcast_to(r78_value, [$(512)])
    tl.store($(vdiv_8_ptr) + r78_z, r78_value)
  }

def original78Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original78.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original78,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original78Execution

def original79 : ComputeKernel :=
  let vdiv_8_ptr : RegionName := "vdiv_8"
  let vadd_8_ptr : RegionName := "vadd_8"
  triton {
    r79_z = tl.arange($(512))
    r79_value = (tl.load($(vdiv_8_ptr) + r79_z, dtype=tl.float32) + 0.00000001)
    r79_value = r79_value.to(tl.float32)
    r79_value = tl.broadcast_to(r79_value, [$(512)])
    tl.store($(vadd_8_ptr) + r79_z, r79_value)
  }

def original79Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original79.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original79,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original79Execution

def original80 : ComputeKernel :=
  let vmul_16_ptr : RegionName := "vmul_16"
  let vlerp_8_ptr : RegionName := "vlerp_8"
  let vadd_8_ptr : RegionName := "vadd_8"
  let vaddcdiv_8_ptr : RegionName := "vaddcdiv_8"
  triton {
    r80_z = tl.arange($(512))
    r80_value = (tl.load($(vmul_16_ptr) + r80_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_8_ptr) + r80_z, dtype=tl.float32) / tl.load($(vadd_8_ptr) + r80_z, dtype=tl.float32)))
    r80_value = r80_value.to(tl.float32)
    r80_value = tl.broadcast_to(r80_value, [$(512)])
    tl.store($(vaddcdiv_8_ptr) + r80_z, r80_value)
  }

def original80Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original80.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original80,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original80Execution

def original81 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_9_ptr : RegionName := "vto_copy_9"
  triton {
    r81_z = tl.arange($(512))
    r81_value = tl.load($(input0_ptr) + (r81_z + $(4608)), dtype=tl.bfloat16)
    r81_value = r81_value.to(tl.float32)
    r81_value = tl.broadcast_to(r81_value, [$(512)])
    tl.store($(vto_copy_9_ptr) + r81_z, r81_value)
  }

def original81Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original81.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original81,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original81Execution

def original82 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_18_ptr : RegionName := "vmul_18"
  triton {
    r82_z = tl.arange($(512))
    r82_value = (tl.load($(parameter0_ptr) + (r82_z + $(4608)), dtype=tl.float32) * 0.99999)
    r82_value = r82_value.to(tl.float32)
    r82_value = tl.broadcast_to(r82_value, [$(512)])
    tl.store($(vmul_18_ptr) + r82_z, r82_value)
  }

def original82Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original82.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original82,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original82Execution

def original83 : ComputeKernel :=
  let vto_copy_9_ptr : RegionName := "vto_copy_9"
  let vlerp_9_ptr : RegionName := "vlerp_9"
  triton {
    r83_z = tl.arange($(512))
    r83_value = (0.0 + (tl.load($(vto_copy_9_ptr) + r83_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r83_value = r83_value.to(tl.float32)
    r83_value = tl.broadcast_to(r83_value, [$(512)])
    tl.store($(vlerp_9_ptr) + r83_z, r83_value)
  }

def original83Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original83.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original83,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original83Execution

def original84 : ComputeKernel :=
  let vmul_19_ptr : RegionName := "vmul_19"
  triton {
    r84_z = tl.arange($(512))
    r84_value = (0.0 * 0.999)
    r84_value = r84_value.to(tl.float32)
    r84_value = tl.broadcast_to(r84_value, [$(512)])
    tl.store($(vmul_19_ptr) + r84_z, r84_value)
  }

def original84Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original84.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original84,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original84Execution

def original85 : ComputeKernel :=
  let vto_copy_9_ptr : RegionName := "vto_copy_9"
  let vmul_19_ptr : RegionName := "vmul_19"
  let vaddcmul_9_ptr : RegionName := "vaddcmul_9"
  triton {
    r85_z = tl.arange($(512))
    r85_value = (tl.load($(vmul_19_ptr) + r85_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_9_ptr) + r85_z, dtype=tl.float32) * tl.load($(vto_copy_9_ptr) + r85_z, dtype=tl.float32))
    r85_value = r85_value.to(tl.float32)
    r85_value = tl.broadcast_to(r85_value, [$(512)])
    tl.store($(vaddcmul_9_ptr) + r85_z, r85_value)
  }

def original85Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original85.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original85,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original85Execution

def original86 : ComputeKernel :=
  let vaddcmul_9_ptr : RegionName := "vaddcmul_9"
  let vsqrt_9_ptr : RegionName := "vsqrt_9"
  triton {
    r86_z = tl.arange($(512))
    r86_value = tl.sqrt(tl.load($(vaddcmul_9_ptr) + r86_z, dtype=tl.float32))
    r86_value = r86_value.to(tl.float32)
    r86_value = tl.broadcast_to(r86_value, [$(512)])
    tl.store($(vsqrt_9_ptr) + r86_z, r86_value)
  }

def original86Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original86.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original86,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original86Execution

def original87 : ComputeKernel :=
  let vsqrt_9_ptr : RegionName := "vsqrt_9"
  let vdiv_9_ptr : RegionName := "vdiv_9"
  triton {
    r87_z = tl.arange($(512))
    r87_value = (tl.load($(vsqrt_9_ptr) + r87_z, dtype=tl.float32) / 0.031622776601683805)
    r87_value = r87_value.to(tl.float32)
    r87_value = tl.broadcast_to(r87_value, [$(512)])
    tl.store($(vdiv_9_ptr) + r87_z, r87_value)
  }

def original87Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original87.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original87,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original87Execution

def original88 : ComputeKernel :=
  let vdiv_9_ptr : RegionName := "vdiv_9"
  let vadd_9_ptr : RegionName := "vadd_9"
  triton {
    r88_z = tl.arange($(512))
    r88_value = (tl.load($(vdiv_9_ptr) + r88_z, dtype=tl.float32) + 0.00000001)
    r88_value = r88_value.to(tl.float32)
    r88_value = tl.broadcast_to(r88_value, [$(512)])
    tl.store($(vadd_9_ptr) + r88_z, r88_value)
  }

def original88Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original88.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original88,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original88Execution

def original89 : ComputeKernel :=
  let vmul_18_ptr : RegionName := "vmul_18"
  let vlerp_9_ptr : RegionName := "vlerp_9"
  let vadd_9_ptr : RegionName := "vadd_9"
  let vaddcdiv_9_ptr : RegionName := "vaddcdiv_9"
  triton {
    r89_z = tl.arange($(512))
    r89_value = (tl.load($(vmul_18_ptr) + r89_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_9_ptr) + r89_z, dtype=tl.float32) / tl.load($(vadd_9_ptr) + r89_z, dtype=tl.float32)))
    r89_value = r89_value.to(tl.float32)
    r89_value = tl.broadcast_to(r89_value, [$(512)])
    tl.store($(vaddcdiv_9_ptr) + r89_z, r89_value)
  }

def original89Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original89.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original89,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original89Execution

def original90 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_10_ptr : RegionName := "vto_copy_10"
  triton {
    r90_z = tl.arange($(512))
    r90_value = tl.load($(input0_ptr) + (r90_z + $(5120)), dtype=tl.bfloat16)
    r90_value = r90_value.to(tl.float32)
    r90_value = tl.broadcast_to(r90_value, [$(512)])
    tl.store($(vto_copy_10_ptr) + r90_z, r90_value)
  }

def original90Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original90.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original90,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original90Execution

def original91 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_20_ptr : RegionName := "vmul_20"
  triton {
    r91_z = tl.arange($(512))
    r91_value = (tl.load($(parameter0_ptr) + (r91_z + $(5120)), dtype=tl.float32) * 0.99999)
    r91_value = r91_value.to(tl.float32)
    r91_value = tl.broadcast_to(r91_value, [$(512)])
    tl.store($(vmul_20_ptr) + r91_z, r91_value)
  }

def original91Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original91.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original91,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original91Execution

def original92 : ComputeKernel :=
  let vto_copy_10_ptr : RegionName := "vto_copy_10"
  let vlerp_10_ptr : RegionName := "vlerp_10"
  triton {
    r92_z = tl.arange($(512))
    r92_value = (0.0 + (tl.load($(vto_copy_10_ptr) + r92_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r92_value = r92_value.to(tl.float32)
    r92_value = tl.broadcast_to(r92_value, [$(512)])
    tl.store($(vlerp_10_ptr) + r92_z, r92_value)
  }

def original92Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original92.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original92,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original92Execution

def original93 : ComputeKernel :=
  let vmul_21_ptr : RegionName := "vmul_21"
  triton {
    r93_z = tl.arange($(512))
    r93_value = (0.0 * 0.999)
    r93_value = r93_value.to(tl.float32)
    r93_value = tl.broadcast_to(r93_value, [$(512)])
    tl.store($(vmul_21_ptr) + r93_z, r93_value)
  }

def original93Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original93.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original93,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original93Execution

def original94 : ComputeKernel :=
  let vto_copy_10_ptr : RegionName := "vto_copy_10"
  let vmul_21_ptr : RegionName := "vmul_21"
  let vaddcmul_10_ptr : RegionName := "vaddcmul_10"
  triton {
    r94_z = tl.arange($(512))
    r94_value = (tl.load($(vmul_21_ptr) + r94_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_10_ptr) + r94_z, dtype=tl.float32) * tl.load($(vto_copy_10_ptr) + r94_z, dtype=tl.float32))
    r94_value = r94_value.to(tl.float32)
    r94_value = tl.broadcast_to(r94_value, [$(512)])
    tl.store($(vaddcmul_10_ptr) + r94_z, r94_value)
  }

def original94Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original94.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original94,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original94Execution

def original95 : ComputeKernel :=
  let vaddcmul_10_ptr : RegionName := "vaddcmul_10"
  let vsqrt_10_ptr : RegionName := "vsqrt_10"
  triton {
    r95_z = tl.arange($(512))
    r95_value = tl.sqrt(tl.load($(vaddcmul_10_ptr) + r95_z, dtype=tl.float32))
    r95_value = r95_value.to(tl.float32)
    r95_value = tl.broadcast_to(r95_value, [$(512)])
    tl.store($(vsqrt_10_ptr) + r95_z, r95_value)
  }

def original95Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original95.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original95,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original95Execution

def original96 : ComputeKernel :=
  let vsqrt_10_ptr : RegionName := "vsqrt_10"
  let vdiv_10_ptr : RegionName := "vdiv_10"
  triton {
    r96_z = tl.arange($(512))
    r96_value = (tl.load($(vsqrt_10_ptr) + r96_z, dtype=tl.float32) / 0.031622776601683805)
    r96_value = r96_value.to(tl.float32)
    r96_value = tl.broadcast_to(r96_value, [$(512)])
    tl.store($(vdiv_10_ptr) + r96_z, r96_value)
  }

def original96Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original96.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original96,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original96Execution

def original97 : ComputeKernel :=
  let vdiv_10_ptr : RegionName := "vdiv_10"
  let vadd_10_ptr : RegionName := "vadd_10"
  triton {
    r97_z = tl.arange($(512))
    r97_value = (tl.load($(vdiv_10_ptr) + r97_z, dtype=tl.float32) + 0.00000001)
    r97_value = r97_value.to(tl.float32)
    r97_value = tl.broadcast_to(r97_value, [$(512)])
    tl.store($(vadd_10_ptr) + r97_z, r97_value)
  }

def original97Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original97.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original97,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original97Execution

def original98 : ComputeKernel :=
  let vmul_20_ptr : RegionName := "vmul_20"
  let vlerp_10_ptr : RegionName := "vlerp_10"
  let vadd_10_ptr : RegionName := "vadd_10"
  let vaddcdiv_10_ptr : RegionName := "vaddcdiv_10"
  triton {
    r98_z = tl.arange($(512))
    r98_value = (tl.load($(vmul_20_ptr) + r98_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_10_ptr) + r98_z, dtype=tl.float32) / tl.load($(vadd_10_ptr) + r98_z, dtype=tl.float32)))
    r98_value = r98_value.to(tl.float32)
    r98_value = tl.broadcast_to(r98_value, [$(512)])
    tl.store($(vaddcdiv_10_ptr) + r98_z, r98_value)
  }

def original98Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original98.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original98,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original98Execution

def original99 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_11_ptr : RegionName := "vto_copy_11"
  triton {
    r99_z = tl.arange($(512))
    r99_value = tl.load($(input0_ptr) + (r99_z + $(5632)), dtype=tl.bfloat16)
    r99_value = r99_value.to(tl.float32)
    r99_value = tl.broadcast_to(r99_value, [$(512)])
    tl.store($(vto_copy_11_ptr) + r99_z, r99_value)
  }

def original99Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original99.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original99,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original99Execution

def original100 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_22_ptr : RegionName := "vmul_22"
  triton {
    r100_z = tl.arange($(512))
    r100_value = (tl.load($(parameter0_ptr) + (r100_z + $(5632)), dtype=tl.float32) * 0.99999)
    r100_value = r100_value.to(tl.float32)
    r100_value = tl.broadcast_to(r100_value, [$(512)])
    tl.store($(vmul_22_ptr) + r100_z, r100_value)
  }

def original100Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original100.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original100,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original100Execution

def original101 : ComputeKernel :=
  let vto_copy_11_ptr : RegionName := "vto_copy_11"
  let vlerp_11_ptr : RegionName := "vlerp_11"
  triton {
    r101_z = tl.arange($(512))
    r101_value = (0.0 + (tl.load($(vto_copy_11_ptr) + r101_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r101_value = r101_value.to(tl.float32)
    r101_value = tl.broadcast_to(r101_value, [$(512)])
    tl.store($(vlerp_11_ptr) + r101_z, r101_value)
  }

def original101Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original101.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original101,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original101Execution

def original102 : ComputeKernel :=
  let vmul_23_ptr : RegionName := "vmul_23"
  triton {
    r102_z = tl.arange($(512))
    r102_value = (0.0 * 0.999)
    r102_value = r102_value.to(tl.float32)
    r102_value = tl.broadcast_to(r102_value, [$(512)])
    tl.store($(vmul_23_ptr) + r102_z, r102_value)
  }

def original102Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original102.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original102,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original102Execution

def original103 : ComputeKernel :=
  let vto_copy_11_ptr : RegionName := "vto_copy_11"
  let vmul_23_ptr : RegionName := "vmul_23"
  let vaddcmul_11_ptr : RegionName := "vaddcmul_11"
  triton {
    r103_z = tl.arange($(512))
    r103_value = (tl.load($(vmul_23_ptr) + r103_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_11_ptr) + r103_z, dtype=tl.float32) * tl.load($(vto_copy_11_ptr) + r103_z, dtype=tl.float32))
    r103_value = r103_value.to(tl.float32)
    r103_value = tl.broadcast_to(r103_value, [$(512)])
    tl.store($(vaddcmul_11_ptr) + r103_z, r103_value)
  }

def original103Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original103.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original103,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original103Execution

def original104 : ComputeKernel :=
  let vaddcmul_11_ptr : RegionName := "vaddcmul_11"
  let vsqrt_11_ptr : RegionName := "vsqrt_11"
  triton {
    r104_z = tl.arange($(512))
    r104_value = tl.sqrt(tl.load($(vaddcmul_11_ptr) + r104_z, dtype=tl.float32))
    r104_value = r104_value.to(tl.float32)
    r104_value = tl.broadcast_to(r104_value, [$(512)])
    tl.store($(vsqrt_11_ptr) + r104_z, r104_value)
  }

def original104Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original104.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original104,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original104Execution

def original105 : ComputeKernel :=
  let vsqrt_11_ptr : RegionName := "vsqrt_11"
  let vdiv_11_ptr : RegionName := "vdiv_11"
  triton {
    r105_z = tl.arange($(512))
    r105_value = (tl.load($(vsqrt_11_ptr) + r105_z, dtype=tl.float32) / 0.031622776601683805)
    r105_value = r105_value.to(tl.float32)
    r105_value = tl.broadcast_to(r105_value, [$(512)])
    tl.store($(vdiv_11_ptr) + r105_z, r105_value)
  }

def original105Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original105.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original105,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original105Execution

def original106 : ComputeKernel :=
  let vdiv_11_ptr : RegionName := "vdiv_11"
  let vadd_11_ptr : RegionName := "vadd_11"
  triton {
    r106_z = tl.arange($(512))
    r106_value = (tl.load($(vdiv_11_ptr) + r106_z, dtype=tl.float32) + 0.00000001)
    r106_value = r106_value.to(tl.float32)
    r106_value = tl.broadcast_to(r106_value, [$(512)])
    tl.store($(vadd_11_ptr) + r106_z, r106_value)
  }

def original106Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original106.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original106,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original106Execution

def original107 : ComputeKernel :=
  let vmul_22_ptr : RegionName := "vmul_22"
  let vlerp_11_ptr : RegionName := "vlerp_11"
  let vadd_11_ptr : RegionName := "vadd_11"
  let vaddcdiv_11_ptr : RegionName := "vaddcdiv_11"
  triton {
    r107_z = tl.arange($(512))
    r107_value = (tl.load($(vmul_22_ptr) + r107_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_11_ptr) + r107_z, dtype=tl.float32) / tl.load($(vadd_11_ptr) + r107_z, dtype=tl.float32)))
    r107_value = r107_value.to(tl.float32)
    r107_value = tl.broadcast_to(r107_value, [$(512)])
    tl.store($(vaddcdiv_11_ptr) + r107_z, r107_value)
  }

def original107Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original107.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original107,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original107Execution

def original108 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_12_ptr : RegionName := "vto_copy_12"
  triton {
    r108_z = tl.arange($(512))
    r108_value = tl.load($(input0_ptr) + (r108_z + $(6144)), dtype=tl.bfloat16)
    r108_value = r108_value.to(tl.float32)
    r108_value = tl.broadcast_to(r108_value, [$(512)])
    tl.store($(vto_copy_12_ptr) + r108_z, r108_value)
  }

def original108Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original108.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original108,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original108Execution

def original109 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_24_ptr : RegionName := "vmul_24"
  triton {
    r109_z = tl.arange($(512))
    r109_value = (tl.load($(parameter0_ptr) + (r109_z + $(6144)), dtype=tl.float32) * 0.99999)
    r109_value = r109_value.to(tl.float32)
    r109_value = tl.broadcast_to(r109_value, [$(512)])
    tl.store($(vmul_24_ptr) + r109_z, r109_value)
  }

def original109Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original109.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original109,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original109Execution

def original110 : ComputeKernel :=
  let vto_copy_12_ptr : RegionName := "vto_copy_12"
  let vlerp_12_ptr : RegionName := "vlerp_12"
  triton {
    r110_z = tl.arange($(512))
    r110_value = (0.0 + (tl.load($(vto_copy_12_ptr) + r110_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r110_value = r110_value.to(tl.float32)
    r110_value = tl.broadcast_to(r110_value, [$(512)])
    tl.store($(vlerp_12_ptr) + r110_z, r110_value)
  }

def original110Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original110.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original110,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original110Execution

def original111 : ComputeKernel :=
  let vmul_25_ptr : RegionName := "vmul_25"
  triton {
    r111_z = tl.arange($(512))
    r111_value = (0.0 * 0.999)
    r111_value = r111_value.to(tl.float32)
    r111_value = tl.broadcast_to(r111_value, [$(512)])
    tl.store($(vmul_25_ptr) + r111_z, r111_value)
  }

def original111Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original111.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original111,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original111Execution

def original112 : ComputeKernel :=
  let vto_copy_12_ptr : RegionName := "vto_copy_12"
  let vmul_25_ptr : RegionName := "vmul_25"
  let vaddcmul_12_ptr : RegionName := "vaddcmul_12"
  triton {
    r112_z = tl.arange($(512))
    r112_value = (tl.load($(vmul_25_ptr) + r112_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_12_ptr) + r112_z, dtype=tl.float32) * tl.load($(vto_copy_12_ptr) + r112_z, dtype=tl.float32))
    r112_value = r112_value.to(tl.float32)
    r112_value = tl.broadcast_to(r112_value, [$(512)])
    tl.store($(vaddcmul_12_ptr) + r112_z, r112_value)
  }

def original112Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original112.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original112,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original112Execution

def original113 : ComputeKernel :=
  let vaddcmul_12_ptr : RegionName := "vaddcmul_12"
  let vsqrt_12_ptr : RegionName := "vsqrt_12"
  triton {
    r113_z = tl.arange($(512))
    r113_value = tl.sqrt(tl.load($(vaddcmul_12_ptr) + r113_z, dtype=tl.float32))
    r113_value = r113_value.to(tl.float32)
    r113_value = tl.broadcast_to(r113_value, [$(512)])
    tl.store($(vsqrt_12_ptr) + r113_z, r113_value)
  }

def original113Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original113.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original113,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original113Execution

def original114 : ComputeKernel :=
  let vsqrt_12_ptr : RegionName := "vsqrt_12"
  let vdiv_12_ptr : RegionName := "vdiv_12"
  triton {
    r114_z = tl.arange($(512))
    r114_value = (tl.load($(vsqrt_12_ptr) + r114_z, dtype=tl.float32) / 0.031622776601683805)
    r114_value = r114_value.to(tl.float32)
    r114_value = tl.broadcast_to(r114_value, [$(512)])
    tl.store($(vdiv_12_ptr) + r114_z, r114_value)
  }

def original114Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original114.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original114,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original114Execution

def original115 : ComputeKernel :=
  let vdiv_12_ptr : RegionName := "vdiv_12"
  let vadd_12_ptr : RegionName := "vadd_12"
  triton {
    r115_z = tl.arange($(512))
    r115_value = (tl.load($(vdiv_12_ptr) + r115_z, dtype=tl.float32) + 0.00000001)
    r115_value = r115_value.to(tl.float32)
    r115_value = tl.broadcast_to(r115_value, [$(512)])
    tl.store($(vadd_12_ptr) + r115_z, r115_value)
  }

def original115Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original115.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original115,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original115Execution

def original116 : ComputeKernel :=
  let vmul_24_ptr : RegionName := "vmul_24"
  let vlerp_12_ptr : RegionName := "vlerp_12"
  let vadd_12_ptr : RegionName := "vadd_12"
  let vaddcdiv_12_ptr : RegionName := "vaddcdiv_12"
  triton {
    r116_z = tl.arange($(512))
    r116_value = (tl.load($(vmul_24_ptr) + r116_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_12_ptr) + r116_z, dtype=tl.float32) / tl.load($(vadd_12_ptr) + r116_z, dtype=tl.float32)))
    r116_value = r116_value.to(tl.float32)
    r116_value = tl.broadcast_to(r116_value, [$(512)])
    tl.store($(vaddcdiv_12_ptr) + r116_z, r116_value)
  }

def original116Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original116.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original116,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original116Execution

def original117 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_13_ptr : RegionName := "vto_copy_13"
  triton {
    r117_z = tl.arange($(512))
    r117_value = tl.load($(input0_ptr) + (r117_z + $(6656)), dtype=tl.bfloat16)
    r117_value = r117_value.to(tl.float32)
    r117_value = tl.broadcast_to(r117_value, [$(512)])
    tl.store($(vto_copy_13_ptr) + r117_z, r117_value)
  }

def original117Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original117.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original117,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original117Execution

def original118 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_26_ptr : RegionName := "vmul_26"
  triton {
    r118_z = tl.arange($(512))
    r118_value = (tl.load($(parameter0_ptr) + (r118_z + $(6656)), dtype=tl.float32) * 0.99999)
    r118_value = r118_value.to(tl.float32)
    r118_value = tl.broadcast_to(r118_value, [$(512)])
    tl.store($(vmul_26_ptr) + r118_z, r118_value)
  }

def original118Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original118.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original118,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original118Execution

def original119 : ComputeKernel :=
  let vto_copy_13_ptr : RegionName := "vto_copy_13"
  let vlerp_13_ptr : RegionName := "vlerp_13"
  triton {
    r119_z = tl.arange($(512))
    r119_value = (0.0 + (tl.load($(vto_copy_13_ptr) + r119_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r119_value = r119_value.to(tl.float32)
    r119_value = tl.broadcast_to(r119_value, [$(512)])
    tl.store($(vlerp_13_ptr) + r119_z, r119_value)
  }

def original119Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original119.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original119,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original119Execution

def original120 : ComputeKernel :=
  let vmul_27_ptr : RegionName := "vmul_27"
  triton {
    r120_z = tl.arange($(512))
    r120_value = (0.0 * 0.999)
    r120_value = r120_value.to(tl.float32)
    r120_value = tl.broadcast_to(r120_value, [$(512)])
    tl.store($(vmul_27_ptr) + r120_z, r120_value)
  }

def original120Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original120.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original120,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original120Execution

def original121 : ComputeKernel :=
  let vto_copy_13_ptr : RegionName := "vto_copy_13"
  let vmul_27_ptr : RegionName := "vmul_27"
  let vaddcmul_13_ptr : RegionName := "vaddcmul_13"
  triton {
    r121_z = tl.arange($(512))
    r121_value = (tl.load($(vmul_27_ptr) + r121_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_13_ptr) + r121_z, dtype=tl.float32) * tl.load($(vto_copy_13_ptr) + r121_z, dtype=tl.float32))
    r121_value = r121_value.to(tl.float32)
    r121_value = tl.broadcast_to(r121_value, [$(512)])
    tl.store($(vaddcmul_13_ptr) + r121_z, r121_value)
  }

def original121Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original121.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original121,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original121Execution

def original122 : ComputeKernel :=
  let vaddcmul_13_ptr : RegionName := "vaddcmul_13"
  let vsqrt_13_ptr : RegionName := "vsqrt_13"
  triton {
    r122_z = tl.arange($(512))
    r122_value = tl.sqrt(tl.load($(vaddcmul_13_ptr) + r122_z, dtype=tl.float32))
    r122_value = r122_value.to(tl.float32)
    r122_value = tl.broadcast_to(r122_value, [$(512)])
    tl.store($(vsqrt_13_ptr) + r122_z, r122_value)
  }

def original122Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original122.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original122,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original122Execution

def original123 : ComputeKernel :=
  let vsqrt_13_ptr : RegionName := "vsqrt_13"
  let vdiv_13_ptr : RegionName := "vdiv_13"
  triton {
    r123_z = tl.arange($(512))
    r123_value = (tl.load($(vsqrt_13_ptr) + r123_z, dtype=tl.float32) / 0.031622776601683805)
    r123_value = r123_value.to(tl.float32)
    r123_value = tl.broadcast_to(r123_value, [$(512)])
    tl.store($(vdiv_13_ptr) + r123_z, r123_value)
  }

def original123Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original123.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original123,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original123Execution

def original124 : ComputeKernel :=
  let vdiv_13_ptr : RegionName := "vdiv_13"
  let vadd_13_ptr : RegionName := "vadd_13"
  triton {
    r124_z = tl.arange($(512))
    r124_value = (tl.load($(vdiv_13_ptr) + r124_z, dtype=tl.float32) + 0.00000001)
    r124_value = r124_value.to(tl.float32)
    r124_value = tl.broadcast_to(r124_value, [$(512)])
    tl.store($(vadd_13_ptr) + r124_z, r124_value)
  }

def original124Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original124.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original124,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original124Execution

def original125 : ComputeKernel :=
  let vmul_26_ptr : RegionName := "vmul_26"
  let vlerp_13_ptr : RegionName := "vlerp_13"
  let vadd_13_ptr : RegionName := "vadd_13"
  let vaddcdiv_13_ptr : RegionName := "vaddcdiv_13"
  triton {
    r125_z = tl.arange($(512))
    r125_value = (tl.load($(vmul_26_ptr) + r125_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_13_ptr) + r125_z, dtype=tl.float32) / tl.load($(vadd_13_ptr) + r125_z, dtype=tl.float32)))
    r125_value = r125_value.to(tl.float32)
    r125_value = tl.broadcast_to(r125_value, [$(512)])
    tl.store($(vaddcdiv_13_ptr) + r125_z, r125_value)
  }

def original125Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original125.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original125,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original125Execution

def original126 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_14_ptr : RegionName := "vto_copy_14"
  triton {
    r126_z = tl.arange($(512))
    r126_value = tl.load($(input0_ptr) + (r126_z + $(7168)), dtype=tl.bfloat16)
    r126_value = r126_value.to(tl.float32)
    r126_value = tl.broadcast_to(r126_value, [$(512)])
    tl.store($(vto_copy_14_ptr) + r126_z, r126_value)
  }

def original126Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original126.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original126,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original126Execution

def original127 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_28_ptr : RegionName := "vmul_28"
  triton {
    r127_z = tl.arange($(512))
    r127_value = (tl.load($(parameter0_ptr) + (r127_z + $(7168)), dtype=tl.float32) * 0.99999)
    r127_value = r127_value.to(tl.float32)
    r127_value = tl.broadcast_to(r127_value, [$(512)])
    tl.store($(vmul_28_ptr) + r127_z, r127_value)
  }

def original127Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original127.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original127,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original127Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
