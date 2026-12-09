import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def original128 : ComputeKernel :=
  let vto_copy_14_ptr : RegionName := "vto_copy_14"
  let vlerp_14_ptr : RegionName := "vlerp_14"
  triton {
    r128_z = tl.arange($(512))
    r128_value = (0.0 + (tl.load($(vto_copy_14_ptr) + r128_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r128_value = r128_value.to(tl.float32)
    r128_value = tl.broadcast_to(r128_value, [$(512)])
    tl.store($(vlerp_14_ptr) + r128_z, r128_value)
  }

def original128Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original128.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original128,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original128Execution

def original129 : ComputeKernel :=
  let vmul_29_ptr : RegionName := "vmul_29"
  triton {
    r129_z = tl.arange($(512))
    r129_value = (0.0 * 0.999)
    r129_value = r129_value.to(tl.float32)
    r129_value = tl.broadcast_to(r129_value, [$(512)])
    tl.store($(vmul_29_ptr) + r129_z, r129_value)
  }

def original129Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original129.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original129,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original129Execution

def original130 : ComputeKernel :=
  let vto_copy_14_ptr : RegionName := "vto_copy_14"
  let vmul_29_ptr : RegionName := "vmul_29"
  let vaddcmul_14_ptr : RegionName := "vaddcmul_14"
  triton {
    r130_z = tl.arange($(512))
    r130_value = (tl.load($(vmul_29_ptr) + r130_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_14_ptr) + r130_z, dtype=tl.float32) * tl.load($(vto_copy_14_ptr) + r130_z, dtype=tl.float32))
    r130_value = r130_value.to(tl.float32)
    r130_value = tl.broadcast_to(r130_value, [$(512)])
    tl.store($(vaddcmul_14_ptr) + r130_z, r130_value)
  }

def original130Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original130.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original130,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original130Execution

def original131 : ComputeKernel :=
  let vaddcmul_14_ptr : RegionName := "vaddcmul_14"
  let vsqrt_14_ptr : RegionName := "vsqrt_14"
  triton {
    r131_z = tl.arange($(512))
    r131_value = tl.sqrt(tl.load($(vaddcmul_14_ptr) + r131_z, dtype=tl.float32))
    r131_value = r131_value.to(tl.float32)
    r131_value = tl.broadcast_to(r131_value, [$(512)])
    tl.store($(vsqrt_14_ptr) + r131_z, r131_value)
  }

def original131Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original131.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original131,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original131Execution

def original132 : ComputeKernel :=
  let vsqrt_14_ptr : RegionName := "vsqrt_14"
  let vdiv_14_ptr : RegionName := "vdiv_14"
  triton {
    r132_z = tl.arange($(512))
    r132_value = (tl.load($(vsqrt_14_ptr) + r132_z, dtype=tl.float32) / 0.031622776601683805)
    r132_value = r132_value.to(tl.float32)
    r132_value = tl.broadcast_to(r132_value, [$(512)])
    tl.store($(vdiv_14_ptr) + r132_z, r132_value)
  }

def original132Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original132.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original132,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original132Execution

def original133 : ComputeKernel :=
  let vdiv_14_ptr : RegionName := "vdiv_14"
  let vadd_14_ptr : RegionName := "vadd_14"
  triton {
    r133_z = tl.arange($(512))
    r133_value = (tl.load($(vdiv_14_ptr) + r133_z, dtype=tl.float32) + 0.00000001)
    r133_value = r133_value.to(tl.float32)
    r133_value = tl.broadcast_to(r133_value, [$(512)])
    tl.store($(vadd_14_ptr) + r133_z, r133_value)
  }

def original133Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original133.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original133,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original133Execution

def original134 : ComputeKernel :=
  let vmul_28_ptr : RegionName := "vmul_28"
  let vlerp_14_ptr : RegionName := "vlerp_14"
  let vadd_14_ptr : RegionName := "vadd_14"
  let vaddcdiv_14_ptr : RegionName := "vaddcdiv_14"
  triton {
    r134_z = tl.arange($(512))
    r134_value = (tl.load($(vmul_28_ptr) + r134_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_14_ptr) + r134_z, dtype=tl.float32) / tl.load($(vadd_14_ptr) + r134_z, dtype=tl.float32)))
    r134_value = r134_value.to(tl.float32)
    r134_value = tl.broadcast_to(r134_value, [$(512)])
    tl.store($(vaddcdiv_14_ptr) + r134_z, r134_value)
  }

def original134Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original134.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original134,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original134Execution

def original135 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_15_ptr : RegionName := "vto_copy_15"
  triton {
    r135_z = tl.arange($(512))
    r135_value = tl.load($(input0_ptr) + (r135_z + $(7680)), dtype=tl.bfloat16)
    r135_value = r135_value.to(tl.float32)
    r135_value = tl.broadcast_to(r135_value, [$(512)])
    tl.store($(vto_copy_15_ptr) + r135_z, r135_value)
  }

def original135Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original135.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original135,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original135Execution

def original136 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_30_ptr : RegionName := "vmul_30"
  triton {
    r136_z = tl.arange($(512))
    r136_value = (tl.load($(parameter0_ptr) + (r136_z + $(7680)), dtype=tl.float32) * 0.99999)
    r136_value = r136_value.to(tl.float32)
    r136_value = tl.broadcast_to(r136_value, [$(512)])
    tl.store($(vmul_30_ptr) + r136_z, r136_value)
  }

def original136Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original136.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original136,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original136Execution

def original137 : ComputeKernel :=
  let vto_copy_15_ptr : RegionName := "vto_copy_15"
  let vlerp_15_ptr : RegionName := "vlerp_15"
  triton {
    r137_z = tl.arange($(512))
    r137_value = (0.0 + (tl.load($(vto_copy_15_ptr) + r137_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r137_value = r137_value.to(tl.float32)
    r137_value = tl.broadcast_to(r137_value, [$(512)])
    tl.store($(vlerp_15_ptr) + r137_z, r137_value)
  }

def original137Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original137.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original137,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original137Execution

def original138 : ComputeKernel :=
  let vmul_31_ptr : RegionName := "vmul_31"
  triton {
    r138_z = tl.arange($(512))
    r138_value = (0.0 * 0.999)
    r138_value = r138_value.to(tl.float32)
    r138_value = tl.broadcast_to(r138_value, [$(512)])
    tl.store($(vmul_31_ptr) + r138_z, r138_value)
  }

def original138Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original138.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original138,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original138Execution

def original139 : ComputeKernel :=
  let vto_copy_15_ptr : RegionName := "vto_copy_15"
  let vmul_31_ptr : RegionName := "vmul_31"
  let vaddcmul_15_ptr : RegionName := "vaddcmul_15"
  triton {
    r139_z = tl.arange($(512))
    r139_value = (tl.load($(vmul_31_ptr) + r139_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_15_ptr) + r139_z, dtype=tl.float32) * tl.load($(vto_copy_15_ptr) + r139_z, dtype=tl.float32))
    r139_value = r139_value.to(tl.float32)
    r139_value = tl.broadcast_to(r139_value, [$(512)])
    tl.store($(vaddcmul_15_ptr) + r139_z, r139_value)
  }

def original139Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original139.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original139,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original139Execution

def original140 : ComputeKernel :=
  let vaddcmul_15_ptr : RegionName := "vaddcmul_15"
  let vsqrt_15_ptr : RegionName := "vsqrt_15"
  triton {
    r140_z = tl.arange($(512))
    r140_value = tl.sqrt(tl.load($(vaddcmul_15_ptr) + r140_z, dtype=tl.float32))
    r140_value = r140_value.to(tl.float32)
    r140_value = tl.broadcast_to(r140_value, [$(512)])
    tl.store($(vsqrt_15_ptr) + r140_z, r140_value)
  }

def original140Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original140.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original140,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original140Execution

def original141 : ComputeKernel :=
  let vsqrt_15_ptr : RegionName := "vsqrt_15"
  let vdiv_15_ptr : RegionName := "vdiv_15"
  triton {
    r141_z = tl.arange($(512))
    r141_value = (tl.load($(vsqrt_15_ptr) + r141_z, dtype=tl.float32) / 0.031622776601683805)
    r141_value = r141_value.to(tl.float32)
    r141_value = tl.broadcast_to(r141_value, [$(512)])
    tl.store($(vdiv_15_ptr) + r141_z, r141_value)
  }

def original141Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original141.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original141,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original141Execution

def original142 : ComputeKernel :=
  let vdiv_15_ptr : RegionName := "vdiv_15"
  let vadd_15_ptr : RegionName := "vadd_15"
  triton {
    r142_z = tl.arange($(512))
    r142_value = (tl.load($(vdiv_15_ptr) + r142_z, dtype=tl.float32) + 0.00000001)
    r142_value = r142_value.to(tl.float32)
    r142_value = tl.broadcast_to(r142_value, [$(512)])
    tl.store($(vadd_15_ptr) + r142_z, r142_value)
  }

def original142Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original142.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original142,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original142Execution

def original143 : ComputeKernel :=
  let vmul_30_ptr : RegionName := "vmul_30"
  let vlerp_15_ptr : RegionName := "vlerp_15"
  let vadd_15_ptr : RegionName := "vadd_15"
  let vaddcdiv_15_ptr : RegionName := "vaddcdiv_15"
  triton {
    r143_z = tl.arange($(512))
    r143_value = (tl.load($(vmul_30_ptr) + r143_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_15_ptr) + r143_z, dtype=tl.float32) / tl.load($(vadd_15_ptr) + r143_z, dtype=tl.float32)))
    r143_value = r143_value.to(tl.float32)
    r143_value = tl.broadcast_to(r143_value, [$(512)])
    tl.store($(vaddcdiv_15_ptr) + r143_z, r143_value)
  }

def original143Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original143.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original143,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original143Execution

def original144 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_16_ptr : RegionName := "vto_copy_16"
  triton {
    r144_z = tl.arange($(512))
    r144_value = tl.load($(input0_ptr) + (r144_z + $(8192)), dtype=tl.bfloat16)
    r144_value = r144_value.to(tl.float32)
    r144_value = tl.broadcast_to(r144_value, [$(512)])
    tl.store($(vto_copy_16_ptr) + r144_z, r144_value)
  }

def original144Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original144.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original144,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original144Execution

def original145 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_32_ptr : RegionName := "vmul_32"
  triton {
    r145_z = tl.arange($(512))
    r145_value = (tl.load($(parameter0_ptr) + (r145_z + $(8192)), dtype=tl.float32) * 0.99999)
    r145_value = r145_value.to(tl.float32)
    r145_value = tl.broadcast_to(r145_value, [$(512)])
    tl.store($(vmul_32_ptr) + r145_z, r145_value)
  }

def original145Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original145.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original145,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original145Execution

def original146 : ComputeKernel :=
  let vto_copy_16_ptr : RegionName := "vto_copy_16"
  let vlerp_16_ptr : RegionName := "vlerp_16"
  triton {
    r146_z = tl.arange($(512))
    r146_value = (0.0 + (tl.load($(vto_copy_16_ptr) + r146_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r146_value = r146_value.to(tl.float32)
    r146_value = tl.broadcast_to(r146_value, [$(512)])
    tl.store($(vlerp_16_ptr) + r146_z, r146_value)
  }

def original146Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original146.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original146,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original146Execution

def original147 : ComputeKernel :=
  let vmul_33_ptr : RegionName := "vmul_33"
  triton {
    r147_z = tl.arange($(512))
    r147_value = (0.0 * 0.999)
    r147_value = r147_value.to(tl.float32)
    r147_value = tl.broadcast_to(r147_value, [$(512)])
    tl.store($(vmul_33_ptr) + r147_z, r147_value)
  }

def original147Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original147.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original147,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original147Execution

def original148 : ComputeKernel :=
  let vto_copy_16_ptr : RegionName := "vto_copy_16"
  let vmul_33_ptr : RegionName := "vmul_33"
  let vaddcmul_16_ptr : RegionName := "vaddcmul_16"
  triton {
    r148_z = tl.arange($(512))
    r148_value = (tl.load($(vmul_33_ptr) + r148_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_16_ptr) + r148_z, dtype=tl.float32) * tl.load($(vto_copy_16_ptr) + r148_z, dtype=tl.float32))
    r148_value = r148_value.to(tl.float32)
    r148_value = tl.broadcast_to(r148_value, [$(512)])
    tl.store($(vaddcmul_16_ptr) + r148_z, r148_value)
  }

def original148Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original148.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original148,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original148Execution

def original149 : ComputeKernel :=
  let vaddcmul_16_ptr : RegionName := "vaddcmul_16"
  let vsqrt_16_ptr : RegionName := "vsqrt_16"
  triton {
    r149_z = tl.arange($(512))
    r149_value = tl.sqrt(tl.load($(vaddcmul_16_ptr) + r149_z, dtype=tl.float32))
    r149_value = r149_value.to(tl.float32)
    r149_value = tl.broadcast_to(r149_value, [$(512)])
    tl.store($(vsqrt_16_ptr) + r149_z, r149_value)
  }

def original149Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original149.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original149,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original149Execution

def original150 : ComputeKernel :=
  let vsqrt_16_ptr : RegionName := "vsqrt_16"
  let vdiv_16_ptr : RegionName := "vdiv_16"
  triton {
    r150_z = tl.arange($(512))
    r150_value = (tl.load($(vsqrt_16_ptr) + r150_z, dtype=tl.float32) / 0.031622776601683805)
    r150_value = r150_value.to(tl.float32)
    r150_value = tl.broadcast_to(r150_value, [$(512)])
    tl.store($(vdiv_16_ptr) + r150_z, r150_value)
  }

def original150Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original150.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original150,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original150Execution

def original151 : ComputeKernel :=
  let vdiv_16_ptr : RegionName := "vdiv_16"
  let vadd_16_ptr : RegionName := "vadd_16"
  triton {
    r151_z = tl.arange($(512))
    r151_value = (tl.load($(vdiv_16_ptr) + r151_z, dtype=tl.float32) + 0.00000001)
    r151_value = r151_value.to(tl.float32)
    r151_value = tl.broadcast_to(r151_value, [$(512)])
    tl.store($(vadd_16_ptr) + r151_z, r151_value)
  }

def original151Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original151.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original151,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original151Execution

def original152 : ComputeKernel :=
  let vmul_32_ptr : RegionName := "vmul_32"
  let vlerp_16_ptr : RegionName := "vlerp_16"
  let vadd_16_ptr : RegionName := "vadd_16"
  let vaddcdiv_16_ptr : RegionName := "vaddcdiv_16"
  triton {
    r152_z = tl.arange($(512))
    r152_value = (tl.load($(vmul_32_ptr) + r152_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_16_ptr) + r152_z, dtype=tl.float32) / tl.load($(vadd_16_ptr) + r152_z, dtype=tl.float32)))
    r152_value = r152_value.to(tl.float32)
    r152_value = tl.broadcast_to(r152_value, [$(512)])
    tl.store($(vaddcdiv_16_ptr) + r152_z, r152_value)
  }

def original152Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original152.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original152,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original152Execution

def original153 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_17_ptr : RegionName := "vto_copy_17"
  triton {
    r153_z = tl.arange($(512))
    r153_value = tl.load($(input0_ptr) + (r153_z + $(8704)), dtype=tl.bfloat16)
    r153_value = r153_value.to(tl.float32)
    r153_value = tl.broadcast_to(r153_value, [$(512)])
    tl.store($(vto_copy_17_ptr) + r153_z, r153_value)
  }

def original153Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original153.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original153,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original153Execution

def original154 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_34_ptr : RegionName := "vmul_34"
  triton {
    r154_z = tl.arange($(512))
    r154_value = (tl.load($(parameter0_ptr) + (r154_z + $(8704)), dtype=tl.float32) * 0.99999)
    r154_value = r154_value.to(tl.float32)
    r154_value = tl.broadcast_to(r154_value, [$(512)])
    tl.store($(vmul_34_ptr) + r154_z, r154_value)
  }

def original154Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original154.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original154,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original154Execution

def original155 : ComputeKernel :=
  let vto_copy_17_ptr : RegionName := "vto_copy_17"
  let vlerp_17_ptr : RegionName := "vlerp_17"
  triton {
    r155_z = tl.arange($(512))
    r155_value = (0.0 + (tl.load($(vto_copy_17_ptr) + r155_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r155_value = r155_value.to(tl.float32)
    r155_value = tl.broadcast_to(r155_value, [$(512)])
    tl.store($(vlerp_17_ptr) + r155_z, r155_value)
  }

def original155Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original155.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original155,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original155Execution

def original156 : ComputeKernel :=
  let vmul_35_ptr : RegionName := "vmul_35"
  triton {
    r156_z = tl.arange($(512))
    r156_value = (0.0 * 0.999)
    r156_value = r156_value.to(tl.float32)
    r156_value = tl.broadcast_to(r156_value, [$(512)])
    tl.store($(vmul_35_ptr) + r156_z, r156_value)
  }

def original156Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original156.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original156,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original156Execution

def original157 : ComputeKernel :=
  let vto_copy_17_ptr : RegionName := "vto_copy_17"
  let vmul_35_ptr : RegionName := "vmul_35"
  let vaddcmul_17_ptr : RegionName := "vaddcmul_17"
  triton {
    r157_z = tl.arange($(512))
    r157_value = (tl.load($(vmul_35_ptr) + r157_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_17_ptr) + r157_z, dtype=tl.float32) * tl.load($(vto_copy_17_ptr) + r157_z, dtype=tl.float32))
    r157_value = r157_value.to(tl.float32)
    r157_value = tl.broadcast_to(r157_value, [$(512)])
    tl.store($(vaddcmul_17_ptr) + r157_z, r157_value)
  }

def original157Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original157.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original157,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original157Execution

def original158 : ComputeKernel :=
  let vaddcmul_17_ptr : RegionName := "vaddcmul_17"
  let vsqrt_17_ptr : RegionName := "vsqrt_17"
  triton {
    r158_z = tl.arange($(512))
    r158_value = tl.sqrt(tl.load($(vaddcmul_17_ptr) + r158_z, dtype=tl.float32))
    r158_value = r158_value.to(tl.float32)
    r158_value = tl.broadcast_to(r158_value, [$(512)])
    tl.store($(vsqrt_17_ptr) + r158_z, r158_value)
  }

def original158Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original158.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original158,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original158Execution

def original159 : ComputeKernel :=
  let vsqrt_17_ptr : RegionName := "vsqrt_17"
  let vdiv_17_ptr : RegionName := "vdiv_17"
  triton {
    r159_z = tl.arange($(512))
    r159_value = (tl.load($(vsqrt_17_ptr) + r159_z, dtype=tl.float32) / 0.031622776601683805)
    r159_value = r159_value.to(tl.float32)
    r159_value = tl.broadcast_to(r159_value, [$(512)])
    tl.store($(vdiv_17_ptr) + r159_z, r159_value)
  }

def original159Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original159.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original159,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original159Execution

def original160 : ComputeKernel :=
  let vdiv_17_ptr : RegionName := "vdiv_17"
  let vadd_17_ptr : RegionName := "vadd_17"
  triton {
    r160_z = tl.arange($(512))
    r160_value = (tl.load($(vdiv_17_ptr) + r160_z, dtype=tl.float32) + 0.00000001)
    r160_value = r160_value.to(tl.float32)
    r160_value = tl.broadcast_to(r160_value, [$(512)])
    tl.store($(vadd_17_ptr) + r160_z, r160_value)
  }

def original160Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original160.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original160,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original160Execution

def original161 : ComputeKernel :=
  let vmul_34_ptr : RegionName := "vmul_34"
  let vlerp_17_ptr : RegionName := "vlerp_17"
  let vadd_17_ptr : RegionName := "vadd_17"
  let vaddcdiv_17_ptr : RegionName := "vaddcdiv_17"
  triton {
    r161_z = tl.arange($(512))
    r161_value = (tl.load($(vmul_34_ptr) + r161_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_17_ptr) + r161_z, dtype=tl.float32) / tl.load($(vadd_17_ptr) + r161_z, dtype=tl.float32)))
    r161_value = r161_value.to(tl.float32)
    r161_value = tl.broadcast_to(r161_value, [$(512)])
    tl.store($(vaddcdiv_17_ptr) + r161_z, r161_value)
  }

def original161Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original161.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original161,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original161Execution

def original162 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_18_ptr : RegionName := "vto_copy_18"
  triton {
    r162_z = tl.arange($(512))
    r162_value = tl.load($(input0_ptr) + (r162_z + $(9216)), dtype=tl.bfloat16)
    r162_value = r162_value.to(tl.float32)
    r162_value = tl.broadcast_to(r162_value, [$(512)])
    tl.store($(vto_copy_18_ptr) + r162_z, r162_value)
  }

def original162Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original162.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original162,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original162Execution

def original163 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_36_ptr : RegionName := "vmul_36"
  triton {
    r163_z = tl.arange($(512))
    r163_value = (tl.load($(parameter0_ptr) + (r163_z + $(9216)), dtype=tl.float32) * 0.99999)
    r163_value = r163_value.to(tl.float32)
    r163_value = tl.broadcast_to(r163_value, [$(512)])
    tl.store($(vmul_36_ptr) + r163_z, r163_value)
  }

def original163Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original163.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original163,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original163Execution

def original164 : ComputeKernel :=
  let vto_copy_18_ptr : RegionName := "vto_copy_18"
  let vlerp_18_ptr : RegionName := "vlerp_18"
  triton {
    r164_z = tl.arange($(512))
    r164_value = (0.0 + (tl.load($(vto_copy_18_ptr) + r164_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r164_value = r164_value.to(tl.float32)
    r164_value = tl.broadcast_to(r164_value, [$(512)])
    tl.store($(vlerp_18_ptr) + r164_z, r164_value)
  }

def original164Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original164.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original164,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original164Execution

def original165 : ComputeKernel :=
  let vmul_37_ptr : RegionName := "vmul_37"
  triton {
    r165_z = tl.arange($(512))
    r165_value = (0.0 * 0.999)
    r165_value = r165_value.to(tl.float32)
    r165_value = tl.broadcast_to(r165_value, [$(512)])
    tl.store($(vmul_37_ptr) + r165_z, r165_value)
  }

def original165Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original165.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original165,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original165Execution

def original166 : ComputeKernel :=
  let vto_copy_18_ptr : RegionName := "vto_copy_18"
  let vmul_37_ptr : RegionName := "vmul_37"
  let vaddcmul_18_ptr : RegionName := "vaddcmul_18"
  triton {
    r166_z = tl.arange($(512))
    r166_value = (tl.load($(vmul_37_ptr) + r166_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_18_ptr) + r166_z, dtype=tl.float32) * tl.load($(vto_copy_18_ptr) + r166_z, dtype=tl.float32))
    r166_value = r166_value.to(tl.float32)
    r166_value = tl.broadcast_to(r166_value, [$(512)])
    tl.store($(vaddcmul_18_ptr) + r166_z, r166_value)
  }

def original166Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original166.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original166,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original166Execution

def original167 : ComputeKernel :=
  let vaddcmul_18_ptr : RegionName := "vaddcmul_18"
  let vsqrt_18_ptr : RegionName := "vsqrt_18"
  triton {
    r167_z = tl.arange($(512))
    r167_value = tl.sqrt(tl.load($(vaddcmul_18_ptr) + r167_z, dtype=tl.float32))
    r167_value = r167_value.to(tl.float32)
    r167_value = tl.broadcast_to(r167_value, [$(512)])
    tl.store($(vsqrt_18_ptr) + r167_z, r167_value)
  }

def original167Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original167.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original167,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original167Execution

def original168 : ComputeKernel :=
  let vsqrt_18_ptr : RegionName := "vsqrt_18"
  let vdiv_18_ptr : RegionName := "vdiv_18"
  triton {
    r168_z = tl.arange($(512))
    r168_value = (tl.load($(vsqrt_18_ptr) + r168_z, dtype=tl.float32) / 0.031622776601683805)
    r168_value = r168_value.to(tl.float32)
    r168_value = tl.broadcast_to(r168_value, [$(512)])
    tl.store($(vdiv_18_ptr) + r168_z, r168_value)
  }

def original168Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original168.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original168,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original168Execution

def original169 : ComputeKernel :=
  let vdiv_18_ptr : RegionName := "vdiv_18"
  let vadd_18_ptr : RegionName := "vadd_18"
  triton {
    r169_z = tl.arange($(512))
    r169_value = (tl.load($(vdiv_18_ptr) + r169_z, dtype=tl.float32) + 0.00000001)
    r169_value = r169_value.to(tl.float32)
    r169_value = tl.broadcast_to(r169_value, [$(512)])
    tl.store($(vadd_18_ptr) + r169_z, r169_value)
  }

def original169Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original169.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original169,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original169Execution

def original170 : ComputeKernel :=
  let vmul_36_ptr : RegionName := "vmul_36"
  let vlerp_18_ptr : RegionName := "vlerp_18"
  let vadd_18_ptr : RegionName := "vadd_18"
  let vaddcdiv_18_ptr : RegionName := "vaddcdiv_18"
  triton {
    r170_z = tl.arange($(512))
    r170_value = (tl.load($(vmul_36_ptr) + r170_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_18_ptr) + r170_z, dtype=tl.float32) / tl.load($(vadd_18_ptr) + r170_z, dtype=tl.float32)))
    r170_value = r170_value.to(tl.float32)
    r170_value = tl.broadcast_to(r170_value, [$(512)])
    tl.store($(vaddcdiv_18_ptr) + r170_z, r170_value)
  }

def original170Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original170.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original170,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original170Execution

def original171 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_19_ptr : RegionName := "vto_copy_19"
  triton {
    r171_z = tl.arange($(512))
    r171_value = tl.load($(input0_ptr) + (r171_z + $(9728)), dtype=tl.bfloat16)
    r171_value = r171_value.to(tl.float32)
    r171_value = tl.broadcast_to(r171_value, [$(512)])
    tl.store($(vto_copy_19_ptr) + r171_z, r171_value)
  }

def original171Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original171.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original171,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original171Execution

def original172 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_38_ptr : RegionName := "vmul_38"
  triton {
    r172_z = tl.arange($(512))
    r172_value = (tl.load($(parameter0_ptr) + (r172_z + $(9728)), dtype=tl.float32) * 0.99999)
    r172_value = r172_value.to(tl.float32)
    r172_value = tl.broadcast_to(r172_value, [$(512)])
    tl.store($(vmul_38_ptr) + r172_z, r172_value)
  }

def original172Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original172.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original172,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original172Execution

def original173 : ComputeKernel :=
  let vto_copy_19_ptr : RegionName := "vto_copy_19"
  let vlerp_19_ptr : RegionName := "vlerp_19"
  triton {
    r173_z = tl.arange($(512))
    r173_value = (0.0 + (tl.load($(vto_copy_19_ptr) + r173_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r173_value = r173_value.to(tl.float32)
    r173_value = tl.broadcast_to(r173_value, [$(512)])
    tl.store($(vlerp_19_ptr) + r173_z, r173_value)
  }

def original173Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original173.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original173,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original173Execution

def original174 : ComputeKernel :=
  let vmul_39_ptr : RegionName := "vmul_39"
  triton {
    r174_z = tl.arange($(512))
    r174_value = (0.0 * 0.999)
    r174_value = r174_value.to(tl.float32)
    r174_value = tl.broadcast_to(r174_value, [$(512)])
    tl.store($(vmul_39_ptr) + r174_z, r174_value)
  }

def original174Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original174.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original174,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original174Execution

def original175 : ComputeKernel :=
  let vto_copy_19_ptr : RegionName := "vto_copy_19"
  let vmul_39_ptr : RegionName := "vmul_39"
  let vaddcmul_19_ptr : RegionName := "vaddcmul_19"
  triton {
    r175_z = tl.arange($(512))
    r175_value = (tl.load($(vmul_39_ptr) + r175_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_19_ptr) + r175_z, dtype=tl.float32) * tl.load($(vto_copy_19_ptr) + r175_z, dtype=tl.float32))
    r175_value = r175_value.to(tl.float32)
    r175_value = tl.broadcast_to(r175_value, [$(512)])
    tl.store($(vaddcmul_19_ptr) + r175_z, r175_value)
  }

def original175Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original175.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original175,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original175Execution

def original176 : ComputeKernel :=
  let vaddcmul_19_ptr : RegionName := "vaddcmul_19"
  let vsqrt_19_ptr : RegionName := "vsqrt_19"
  triton {
    r176_z = tl.arange($(512))
    r176_value = tl.sqrt(tl.load($(vaddcmul_19_ptr) + r176_z, dtype=tl.float32))
    r176_value = r176_value.to(tl.float32)
    r176_value = tl.broadcast_to(r176_value, [$(512)])
    tl.store($(vsqrt_19_ptr) + r176_z, r176_value)
  }

def original176Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original176.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original176,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original176Execution

def original177 : ComputeKernel :=
  let vsqrt_19_ptr : RegionName := "vsqrt_19"
  let vdiv_19_ptr : RegionName := "vdiv_19"
  triton {
    r177_z = tl.arange($(512))
    r177_value = (tl.load($(vsqrt_19_ptr) + r177_z, dtype=tl.float32) / 0.031622776601683805)
    r177_value = r177_value.to(tl.float32)
    r177_value = tl.broadcast_to(r177_value, [$(512)])
    tl.store($(vdiv_19_ptr) + r177_z, r177_value)
  }

def original177Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original177.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original177,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original177Execution

def original178 : ComputeKernel :=
  let vdiv_19_ptr : RegionName := "vdiv_19"
  let vadd_19_ptr : RegionName := "vadd_19"
  triton {
    r178_z = tl.arange($(512))
    r178_value = (tl.load($(vdiv_19_ptr) + r178_z, dtype=tl.float32) + 0.00000001)
    r178_value = r178_value.to(tl.float32)
    r178_value = tl.broadcast_to(r178_value, [$(512)])
    tl.store($(vadd_19_ptr) + r178_z, r178_value)
  }

def original178Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original178.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original178,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original178Execution

def original179 : ComputeKernel :=
  let vmul_38_ptr : RegionName := "vmul_38"
  let vlerp_19_ptr : RegionName := "vlerp_19"
  let vadd_19_ptr : RegionName := "vadd_19"
  let vaddcdiv_19_ptr : RegionName := "vaddcdiv_19"
  triton {
    r179_z = tl.arange($(512))
    r179_value = (tl.load($(vmul_38_ptr) + r179_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_19_ptr) + r179_z, dtype=tl.float32) / tl.load($(vadd_19_ptr) + r179_z, dtype=tl.float32)))
    r179_value = r179_value.to(tl.float32)
    r179_value = tl.broadcast_to(r179_value, [$(512)])
    tl.store($(vaddcdiv_19_ptr) + r179_z, r179_value)
  }

def original179Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original179.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original179,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original179Execution

def original180 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_20_ptr : RegionName := "vto_copy_20"
  triton {
    r180_z = tl.arange($(512))
    r180_value = tl.load($(input0_ptr) + (r180_z + $(10240)), dtype=tl.bfloat16)
    r180_value = r180_value.to(tl.float32)
    r180_value = tl.broadcast_to(r180_value, [$(512)])
    tl.store($(vto_copy_20_ptr) + r180_z, r180_value)
  }

def original180Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original180.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original180,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original180Execution

def original181 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_40_ptr : RegionName := "vmul_40"
  triton {
    r181_z = tl.arange($(512))
    r181_value = (tl.load($(parameter0_ptr) + (r181_z + $(10240)), dtype=tl.float32) * 0.99999)
    r181_value = r181_value.to(tl.float32)
    r181_value = tl.broadcast_to(r181_value, [$(512)])
    tl.store($(vmul_40_ptr) + r181_z, r181_value)
  }

def original181Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original181.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original181,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original181Execution

def original182 : ComputeKernel :=
  let vto_copy_20_ptr : RegionName := "vto_copy_20"
  let vlerp_20_ptr : RegionName := "vlerp_20"
  triton {
    r182_z = tl.arange($(512))
    r182_value = (0.0 + (tl.load($(vto_copy_20_ptr) + r182_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r182_value = r182_value.to(tl.float32)
    r182_value = tl.broadcast_to(r182_value, [$(512)])
    tl.store($(vlerp_20_ptr) + r182_z, r182_value)
  }

def original182Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original182.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original182,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original182Execution

def original183 : ComputeKernel :=
  let vmul_41_ptr : RegionName := "vmul_41"
  triton {
    r183_z = tl.arange($(512))
    r183_value = (0.0 * 0.999)
    r183_value = r183_value.to(tl.float32)
    r183_value = tl.broadcast_to(r183_value, [$(512)])
    tl.store($(vmul_41_ptr) + r183_z, r183_value)
  }

def original183Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original183.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original183,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original183Execution

def original184 : ComputeKernel :=
  let vto_copy_20_ptr : RegionName := "vto_copy_20"
  let vmul_41_ptr : RegionName := "vmul_41"
  let vaddcmul_20_ptr : RegionName := "vaddcmul_20"
  triton {
    r184_z = tl.arange($(512))
    r184_value = (tl.load($(vmul_41_ptr) + r184_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_20_ptr) + r184_z, dtype=tl.float32) * tl.load($(vto_copy_20_ptr) + r184_z, dtype=tl.float32))
    r184_value = r184_value.to(tl.float32)
    r184_value = tl.broadcast_to(r184_value, [$(512)])
    tl.store($(vaddcmul_20_ptr) + r184_z, r184_value)
  }

def original184Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original184.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original184,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original184Execution

def original185 : ComputeKernel :=
  let vaddcmul_20_ptr : RegionName := "vaddcmul_20"
  let vsqrt_20_ptr : RegionName := "vsqrt_20"
  triton {
    r185_z = tl.arange($(512))
    r185_value = tl.sqrt(tl.load($(vaddcmul_20_ptr) + r185_z, dtype=tl.float32))
    r185_value = r185_value.to(tl.float32)
    r185_value = tl.broadcast_to(r185_value, [$(512)])
    tl.store($(vsqrt_20_ptr) + r185_z, r185_value)
  }

def original185Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original185.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original185,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original185Execution

def original186 : ComputeKernel :=
  let vsqrt_20_ptr : RegionName := "vsqrt_20"
  let vdiv_20_ptr : RegionName := "vdiv_20"
  triton {
    r186_z = tl.arange($(512))
    r186_value = (tl.load($(vsqrt_20_ptr) + r186_z, dtype=tl.float32) / 0.031622776601683805)
    r186_value = r186_value.to(tl.float32)
    r186_value = tl.broadcast_to(r186_value, [$(512)])
    tl.store($(vdiv_20_ptr) + r186_z, r186_value)
  }

def original186Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original186.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original186,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original186Execution

def original187 : ComputeKernel :=
  let vdiv_20_ptr : RegionName := "vdiv_20"
  let vadd_20_ptr : RegionName := "vadd_20"
  triton {
    r187_z = tl.arange($(512))
    r187_value = (tl.load($(vdiv_20_ptr) + r187_z, dtype=tl.float32) + 0.00000001)
    r187_value = r187_value.to(tl.float32)
    r187_value = tl.broadcast_to(r187_value, [$(512)])
    tl.store($(vadd_20_ptr) + r187_z, r187_value)
  }

def original187Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original187.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original187,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original187Execution

def original188 : ComputeKernel :=
  let vmul_40_ptr : RegionName := "vmul_40"
  let vlerp_20_ptr : RegionName := "vlerp_20"
  let vadd_20_ptr : RegionName := "vadd_20"
  let vaddcdiv_20_ptr : RegionName := "vaddcdiv_20"
  triton {
    r188_z = tl.arange($(512))
    r188_value = (tl.load($(vmul_40_ptr) + r188_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_20_ptr) + r188_z, dtype=tl.float32) / tl.load($(vadd_20_ptr) + r188_z, dtype=tl.float32)))
    r188_value = r188_value.to(tl.float32)
    r188_value = tl.broadcast_to(r188_value, [$(512)])
    tl.store($(vaddcdiv_20_ptr) + r188_z, r188_value)
  }

def original188Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original188.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original188,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original188Execution

def original189 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_21_ptr : RegionName := "vto_copy_21"
  triton {
    r189_z = tl.arange($(512))
    r189_value = tl.load($(input0_ptr) + (r189_z + $(10752)), dtype=tl.bfloat16)
    r189_value = r189_value.to(tl.float32)
    r189_value = tl.broadcast_to(r189_value, [$(512)])
    tl.store($(vto_copy_21_ptr) + r189_z, r189_value)
  }

def original189Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original189.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original189,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original189Execution

def original190 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_42_ptr : RegionName := "vmul_42"
  triton {
    r190_z = tl.arange($(512))
    r190_value = (tl.load($(parameter0_ptr) + (r190_z + $(10752)), dtype=tl.float32) * 0.99999)
    r190_value = r190_value.to(tl.float32)
    r190_value = tl.broadcast_to(r190_value, [$(512)])
    tl.store($(vmul_42_ptr) + r190_z, r190_value)
  }

def original190Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original190.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original190,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original190Execution

def original191 : ComputeKernel :=
  let vto_copy_21_ptr : RegionName := "vto_copy_21"
  let vlerp_21_ptr : RegionName := "vlerp_21"
  triton {
    r191_z = tl.arange($(512))
    r191_value = (0.0 + (tl.load($(vto_copy_21_ptr) + r191_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r191_value = r191_value.to(tl.float32)
    r191_value = tl.broadcast_to(r191_value, [$(512)])
    tl.store($(vlerp_21_ptr) + r191_z, r191_value)
  }

def original191Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original191.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original191,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original191Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
