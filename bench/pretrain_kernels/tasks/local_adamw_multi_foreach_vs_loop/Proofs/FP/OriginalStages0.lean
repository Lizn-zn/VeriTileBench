import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def originalSource : ComputeKernel := VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.Kernels.original

def original0 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r0_z = tl.arange($(512))
    r0_value = tl.load($(input0_ptr) + r0_z, dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(512)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
  }

def original0Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original0.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original0,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original0Execution

def original1 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_ptr : RegionName := "vmul"
  triton {
    r1_z = tl.arange($(512))
    r1_value = (tl.load($(parameter0_ptr) + r1_z, dtype=tl.float32) * 0.99999)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(512)])
    tl.store($(vmul_ptr) + r1_z, r1_value)
  }

def original1Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original1.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original1,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original1Execution

def original2 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vlerp_ptr : RegionName := "vlerp"
  triton {
    r2_z = tl.arange($(512))
    r2_value = (0.0 + (tl.load($(vto_copy_ptr) + r2_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(512)])
    tl.store($(vlerp_ptr) + r2_z, r2_value)
  }

def original2Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original2.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original2,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original2Execution

def original3 : ComputeKernel :=
  let vmul_1_ptr : RegionName := "vmul_1"
  triton {
    r3_z = tl.arange($(512))
    r3_value = (0.0 * 0.999)
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(512)])
    tl.store($(vmul_1_ptr) + r3_z, r3_value)
  }

def original3Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original3.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original3,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original3Execution

def original4 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vmul_1_ptr : RegionName := "vmul_1"
  let vaddcmul_ptr : RegionName := "vaddcmul"
  triton {
    r4_z = tl.arange($(512))
    r4_value = (tl.load($(vmul_1_ptr) + r4_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_ptr) + r4_z, dtype=tl.float32) * tl.load($(vto_copy_ptr) + r4_z, dtype=tl.float32))
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(512)])
    tl.store($(vaddcmul_ptr) + r4_z, r4_value)
  }

def original4Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original4.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original4,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original4Execution

def original5 : ComputeKernel :=
  let vaddcmul_ptr : RegionName := "vaddcmul"
  let vsqrt_ptr : RegionName := "vsqrt"
  triton {
    r5_z = tl.arange($(512))
    r5_value = tl.sqrt(tl.load($(vaddcmul_ptr) + r5_z, dtype=tl.float32))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(512)])
    tl.store($(vsqrt_ptr) + r5_z, r5_value)
  }

def original5Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original5.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original5,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original5Execution

def original6 : ComputeKernel :=
  let vsqrt_ptr : RegionName := "vsqrt"
  let vdiv_ptr : RegionName := "vdiv"
  triton {
    r6_z = tl.arange($(512))
    r6_value = (tl.load($(vsqrt_ptr) + r6_z, dtype=tl.float32) / 0.031622776601683805)
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(512)])
    tl.store($(vdiv_ptr) + r6_z, r6_value)
  }

def original6Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original6.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original6,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original6Execution

def original7 : ComputeKernel :=
  let vdiv_ptr : RegionName := "vdiv"
  let vadd_ptr : RegionName := "vadd"
  triton {
    r7_z = tl.arange($(512))
    r7_value = (tl.load($(vdiv_ptr) + r7_z, dtype=tl.float32) + 0.00000001)
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(512)])
    tl.store($(vadd_ptr) + r7_z, r7_value)
  }

def original7Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original7.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original7,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original7Execution

def original8 : ComputeKernel :=
  let vmul_ptr : RegionName := "vmul"
  let vlerp_ptr : RegionName := "vlerp"
  let vadd_ptr : RegionName := "vadd"
  let vaddcdiv_ptr : RegionName := "vaddcdiv"
  triton {
    r8_z = tl.arange($(512))
    r8_value = (tl.load($(vmul_ptr) + r8_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_ptr) + r8_z, dtype=tl.float32) / tl.load($(vadd_ptr) + r8_z, dtype=tl.float32)))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(512)])
    tl.store($(vaddcdiv_ptr) + r8_z, r8_value)
  }

def original8Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original8.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original8,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original8Execution

def original9 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r9_z = tl.arange($(512))
    r9_value = tl.load($(input0_ptr) + (r9_z + $(512)), dtype=tl.bfloat16)
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(512)])
    tl.store($(vto_copy_1_ptr) + r9_z, r9_value)
  }

def original9Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original9.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original9,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original9Execution

def original10 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_2_ptr : RegionName := "vmul_2"
  triton {
    r10_z = tl.arange($(512))
    r10_value = (tl.load($(parameter0_ptr) + (r10_z + $(512)), dtype=tl.float32) * 0.99999)
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(512)])
    tl.store($(vmul_2_ptr) + r10_z, r10_value)
  }

def original10Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original10.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original10,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original10Execution

def original11 : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vlerp_1_ptr : RegionName := "vlerp_1"
  triton {
    r11_z = tl.arange($(512))
    r11_value = (0.0 + (tl.load($(vto_copy_1_ptr) + r11_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(512)])
    tl.store($(vlerp_1_ptr) + r11_z, r11_value)
  }

def original11Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original11.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original11,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original11Execution

def original12 : ComputeKernel :=
  let vmul_3_ptr : RegionName := "vmul_3"
  triton {
    r12_z = tl.arange($(512))
    r12_value = (0.0 * 0.999)
    r12_value = r12_value.to(tl.float32)
    r12_value = tl.broadcast_to(r12_value, [$(512)])
    tl.store($(vmul_3_ptr) + r12_z, r12_value)
  }

def original12Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original12.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original12,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original12Execution

def original13 : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vmul_3_ptr : RegionName := "vmul_3"
  let vaddcmul_1_ptr : RegionName := "vaddcmul_1"
  triton {
    r13_z = tl.arange($(512))
    r13_value = (tl.load($(vmul_3_ptr) + r13_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_1_ptr) + r13_z, dtype=tl.float32) * tl.load($(vto_copy_1_ptr) + r13_z, dtype=tl.float32))
    r13_value = r13_value.to(tl.float32)
    r13_value = tl.broadcast_to(r13_value, [$(512)])
    tl.store($(vaddcmul_1_ptr) + r13_z, r13_value)
  }

def original13Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original13.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original13,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original13Execution

def original14 : ComputeKernel :=
  let vaddcmul_1_ptr : RegionName := "vaddcmul_1"
  let vsqrt_1_ptr : RegionName := "vsqrt_1"
  triton {
    r14_z = tl.arange($(512))
    r14_value = tl.sqrt(tl.load($(vaddcmul_1_ptr) + r14_z, dtype=tl.float32))
    r14_value = r14_value.to(tl.float32)
    r14_value = tl.broadcast_to(r14_value, [$(512)])
    tl.store($(vsqrt_1_ptr) + r14_z, r14_value)
  }

def original14Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original14.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original14,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original14Execution

def original15 : ComputeKernel :=
  let vsqrt_1_ptr : RegionName := "vsqrt_1"
  let vdiv_1_ptr : RegionName := "vdiv_1"
  triton {
    r15_z = tl.arange($(512))
    r15_value = (tl.load($(vsqrt_1_ptr) + r15_z, dtype=tl.float32) / 0.031622776601683805)
    r15_value = r15_value.to(tl.float32)
    r15_value = tl.broadcast_to(r15_value, [$(512)])
    tl.store($(vdiv_1_ptr) + r15_z, r15_value)
  }

def original15Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original15.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original15,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original15Execution

def original16 : ComputeKernel :=
  let vdiv_1_ptr : RegionName := "vdiv_1"
  let vadd_1_ptr : RegionName := "vadd_1"
  triton {
    r16_z = tl.arange($(512))
    r16_value = (tl.load($(vdiv_1_ptr) + r16_z, dtype=tl.float32) + 0.00000001)
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(512)])
    tl.store($(vadd_1_ptr) + r16_z, r16_value)
  }

def original16Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original16.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original16,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original16Execution

def original17 : ComputeKernel :=
  let vmul_2_ptr : RegionName := "vmul_2"
  let vlerp_1_ptr : RegionName := "vlerp_1"
  let vadd_1_ptr : RegionName := "vadd_1"
  let vaddcdiv_1_ptr : RegionName := "vaddcdiv_1"
  triton {
    r17_z = tl.arange($(512))
    r17_value = (tl.load($(vmul_2_ptr) + r17_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_1_ptr) + r17_z, dtype=tl.float32) / tl.load($(vadd_1_ptr) + r17_z, dtype=tl.float32)))
    r17_value = r17_value.to(tl.float32)
    r17_value = tl.broadcast_to(r17_value, [$(512)])
    tl.store($(vaddcdiv_1_ptr) + r17_z, r17_value)
  }

def original17Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original17.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original17,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original17Execution

def original18 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_2_ptr : RegionName := "vto_copy_2"
  triton {
    r18_z = tl.arange($(512))
    r18_value = tl.load($(input0_ptr) + (r18_z + $(1024)), dtype=tl.bfloat16)
    r18_value = r18_value.to(tl.float32)
    r18_value = tl.broadcast_to(r18_value, [$(512)])
    tl.store($(vto_copy_2_ptr) + r18_z, r18_value)
  }

def original18Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original18.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original18,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original18Execution

def original19 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_4_ptr : RegionName := "vmul_4"
  triton {
    r19_z = tl.arange($(512))
    r19_value = (tl.load($(parameter0_ptr) + (r19_z + $(1024)), dtype=tl.float32) * 0.99999)
    r19_value = r19_value.to(tl.float32)
    r19_value = tl.broadcast_to(r19_value, [$(512)])
    tl.store($(vmul_4_ptr) + r19_z, r19_value)
  }

def original19Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original19.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original19,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original19Execution

def original20 : ComputeKernel :=
  let vto_copy_2_ptr : RegionName := "vto_copy_2"
  let vlerp_2_ptr : RegionName := "vlerp_2"
  triton {
    r20_z = tl.arange($(512))
    r20_value = (0.0 + (tl.load($(vto_copy_2_ptr) + r20_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r20_value = r20_value.to(tl.float32)
    r20_value = tl.broadcast_to(r20_value, [$(512)])
    tl.store($(vlerp_2_ptr) + r20_z, r20_value)
  }

def original20Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original20.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original20,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original20Execution

def original21 : ComputeKernel :=
  let vmul_5_ptr : RegionName := "vmul_5"
  triton {
    r21_z = tl.arange($(512))
    r21_value = (0.0 * 0.999)
    r21_value = r21_value.to(tl.float32)
    r21_value = tl.broadcast_to(r21_value, [$(512)])
    tl.store($(vmul_5_ptr) + r21_z, r21_value)
  }

def original21Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original21.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original21,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original21Execution

def original22 : ComputeKernel :=
  let vto_copy_2_ptr : RegionName := "vto_copy_2"
  let vmul_5_ptr : RegionName := "vmul_5"
  let vaddcmul_2_ptr : RegionName := "vaddcmul_2"
  triton {
    r22_z = tl.arange($(512))
    r22_value = (tl.load($(vmul_5_ptr) + r22_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_2_ptr) + r22_z, dtype=tl.float32) * tl.load($(vto_copy_2_ptr) + r22_z, dtype=tl.float32))
    r22_value = r22_value.to(tl.float32)
    r22_value = tl.broadcast_to(r22_value, [$(512)])
    tl.store($(vaddcmul_2_ptr) + r22_z, r22_value)
  }

def original22Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original22.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original22,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original22Execution

def original23 : ComputeKernel :=
  let vaddcmul_2_ptr : RegionName := "vaddcmul_2"
  let vsqrt_2_ptr : RegionName := "vsqrt_2"
  triton {
    r23_z = tl.arange($(512))
    r23_value = tl.sqrt(tl.load($(vaddcmul_2_ptr) + r23_z, dtype=tl.float32))
    r23_value = r23_value.to(tl.float32)
    r23_value = tl.broadcast_to(r23_value, [$(512)])
    tl.store($(vsqrt_2_ptr) + r23_z, r23_value)
  }

def original23Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original23.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original23,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original23Execution

def original24 : ComputeKernel :=
  let vsqrt_2_ptr : RegionName := "vsqrt_2"
  let vdiv_2_ptr : RegionName := "vdiv_2"
  triton {
    r24_z = tl.arange($(512))
    r24_value = (tl.load($(vsqrt_2_ptr) + r24_z, dtype=tl.float32) / 0.031622776601683805)
    r24_value = r24_value.to(tl.float32)
    r24_value = tl.broadcast_to(r24_value, [$(512)])
    tl.store($(vdiv_2_ptr) + r24_z, r24_value)
  }

def original24Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original24.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original24,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original24Execution

def original25 : ComputeKernel :=
  let vdiv_2_ptr : RegionName := "vdiv_2"
  let vadd_2_ptr : RegionName := "vadd_2"
  triton {
    r25_z = tl.arange($(512))
    r25_value = (tl.load($(vdiv_2_ptr) + r25_z, dtype=tl.float32) + 0.00000001)
    r25_value = r25_value.to(tl.float32)
    r25_value = tl.broadcast_to(r25_value, [$(512)])
    tl.store($(vadd_2_ptr) + r25_z, r25_value)
  }

def original25Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original25.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original25,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original25Execution

def original26 : ComputeKernel :=
  let vmul_4_ptr : RegionName := "vmul_4"
  let vlerp_2_ptr : RegionName := "vlerp_2"
  let vadd_2_ptr : RegionName := "vadd_2"
  let vaddcdiv_2_ptr : RegionName := "vaddcdiv_2"
  triton {
    r26_z = tl.arange($(512))
    r26_value = (tl.load($(vmul_4_ptr) + r26_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_2_ptr) + r26_z, dtype=tl.float32) / tl.load($(vadd_2_ptr) + r26_z, dtype=tl.float32)))
    r26_value = r26_value.to(tl.float32)
    r26_value = tl.broadcast_to(r26_value, [$(512)])
    tl.store($(vaddcdiv_2_ptr) + r26_z, r26_value)
  }

def original26Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original26.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original26,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original26Execution

def original27 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_3_ptr : RegionName := "vto_copy_3"
  triton {
    r27_z = tl.arange($(512))
    r27_value = tl.load($(input0_ptr) + (r27_z + $(1536)), dtype=tl.bfloat16)
    r27_value = r27_value.to(tl.float32)
    r27_value = tl.broadcast_to(r27_value, [$(512)])
    tl.store($(vto_copy_3_ptr) + r27_z, r27_value)
  }

def original27Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original27.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original27,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original27Execution

def original28 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_6_ptr : RegionName := "vmul_6"
  triton {
    r28_z = tl.arange($(512))
    r28_value = (tl.load($(parameter0_ptr) + (r28_z + $(1536)), dtype=tl.float32) * 0.99999)
    r28_value = r28_value.to(tl.float32)
    r28_value = tl.broadcast_to(r28_value, [$(512)])
    tl.store($(vmul_6_ptr) + r28_z, r28_value)
  }

def original28Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original28.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original28,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original28Execution

def original29 : ComputeKernel :=
  let vto_copy_3_ptr : RegionName := "vto_copy_3"
  let vlerp_3_ptr : RegionName := "vlerp_3"
  triton {
    r29_z = tl.arange($(512))
    r29_value = (0.0 + (tl.load($(vto_copy_3_ptr) + r29_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r29_value = r29_value.to(tl.float32)
    r29_value = tl.broadcast_to(r29_value, [$(512)])
    tl.store($(vlerp_3_ptr) + r29_z, r29_value)
  }

def original29Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original29.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original29,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original29Execution

def original30 : ComputeKernel :=
  let vmul_7_ptr : RegionName := "vmul_7"
  triton {
    r30_z = tl.arange($(512))
    r30_value = (0.0 * 0.999)
    r30_value = r30_value.to(tl.float32)
    r30_value = tl.broadcast_to(r30_value, [$(512)])
    tl.store($(vmul_7_ptr) + r30_z, r30_value)
  }

def original30Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original30.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original30,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original30Execution

def original31 : ComputeKernel :=
  let vto_copy_3_ptr : RegionName := "vto_copy_3"
  let vmul_7_ptr : RegionName := "vmul_7"
  let vaddcmul_3_ptr : RegionName := "vaddcmul_3"
  triton {
    r31_z = tl.arange($(512))
    r31_value = (tl.load($(vmul_7_ptr) + r31_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_3_ptr) + r31_z, dtype=tl.float32) * tl.load($(vto_copy_3_ptr) + r31_z, dtype=tl.float32))
    r31_value = r31_value.to(tl.float32)
    r31_value = tl.broadcast_to(r31_value, [$(512)])
    tl.store($(vaddcmul_3_ptr) + r31_z, r31_value)
  }

def original31Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original31.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original31,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original31Execution

def original32 : ComputeKernel :=
  let vaddcmul_3_ptr : RegionName := "vaddcmul_3"
  let vsqrt_3_ptr : RegionName := "vsqrt_3"
  triton {
    r32_z = tl.arange($(512))
    r32_value = tl.sqrt(tl.load($(vaddcmul_3_ptr) + r32_z, dtype=tl.float32))
    r32_value = r32_value.to(tl.float32)
    r32_value = tl.broadcast_to(r32_value, [$(512)])
    tl.store($(vsqrt_3_ptr) + r32_z, r32_value)
  }

def original32Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original32.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original32,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original32Execution

def original33 : ComputeKernel :=
  let vsqrt_3_ptr : RegionName := "vsqrt_3"
  let vdiv_3_ptr : RegionName := "vdiv_3"
  triton {
    r33_z = tl.arange($(512))
    r33_value = (tl.load($(vsqrt_3_ptr) + r33_z, dtype=tl.float32) / 0.031622776601683805)
    r33_value = r33_value.to(tl.float32)
    r33_value = tl.broadcast_to(r33_value, [$(512)])
    tl.store($(vdiv_3_ptr) + r33_z, r33_value)
  }

def original33Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original33.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original33,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original33Execution

def original34 : ComputeKernel :=
  let vdiv_3_ptr : RegionName := "vdiv_3"
  let vadd_3_ptr : RegionName := "vadd_3"
  triton {
    r34_z = tl.arange($(512))
    r34_value = (tl.load($(vdiv_3_ptr) + r34_z, dtype=tl.float32) + 0.00000001)
    r34_value = r34_value.to(tl.float32)
    r34_value = tl.broadcast_to(r34_value, [$(512)])
    tl.store($(vadd_3_ptr) + r34_z, r34_value)
  }

def original34Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original34.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original34,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original34Execution

def original35 : ComputeKernel :=
  let vmul_6_ptr : RegionName := "vmul_6"
  let vlerp_3_ptr : RegionName := "vlerp_3"
  let vadd_3_ptr : RegionName := "vadd_3"
  let vaddcdiv_3_ptr : RegionName := "vaddcdiv_3"
  triton {
    r35_z = tl.arange($(512))
    r35_value = (tl.load($(vmul_6_ptr) + r35_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_3_ptr) + r35_z, dtype=tl.float32) / tl.load($(vadd_3_ptr) + r35_z, dtype=tl.float32)))
    r35_value = r35_value.to(tl.float32)
    r35_value = tl.broadcast_to(r35_value, [$(512)])
    tl.store($(vaddcdiv_3_ptr) + r35_z, r35_value)
  }

def original35Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original35.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original35,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original35Execution

def original36 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_4_ptr : RegionName := "vto_copy_4"
  triton {
    r36_z = tl.arange($(512))
    r36_value = tl.load($(input0_ptr) + (r36_z + $(2048)), dtype=tl.bfloat16)
    r36_value = r36_value.to(tl.float32)
    r36_value = tl.broadcast_to(r36_value, [$(512)])
    tl.store($(vto_copy_4_ptr) + r36_z, r36_value)
  }

def original36Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original36.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original36,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original36Execution

def original37 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_8_ptr : RegionName := "vmul_8"
  triton {
    r37_z = tl.arange($(512))
    r37_value = (tl.load($(parameter0_ptr) + (r37_z + $(2048)), dtype=tl.float32) * 0.99999)
    r37_value = r37_value.to(tl.float32)
    r37_value = tl.broadcast_to(r37_value, [$(512)])
    tl.store($(vmul_8_ptr) + r37_z, r37_value)
  }

def original37Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original37.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original37,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original37Execution

def original38 : ComputeKernel :=
  let vto_copy_4_ptr : RegionName := "vto_copy_4"
  let vlerp_4_ptr : RegionName := "vlerp_4"
  triton {
    r38_z = tl.arange($(512))
    r38_value = (0.0 + (tl.load($(vto_copy_4_ptr) + r38_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r38_value = r38_value.to(tl.float32)
    r38_value = tl.broadcast_to(r38_value, [$(512)])
    tl.store($(vlerp_4_ptr) + r38_z, r38_value)
  }

def original38Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original38.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original38,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original38Execution

def original39 : ComputeKernel :=
  let vmul_9_ptr : RegionName := "vmul_9"
  triton {
    r39_z = tl.arange($(512))
    r39_value = (0.0 * 0.999)
    r39_value = r39_value.to(tl.float32)
    r39_value = tl.broadcast_to(r39_value, [$(512)])
    tl.store($(vmul_9_ptr) + r39_z, r39_value)
  }

def original39Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original39.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original39,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original39Execution

def original40 : ComputeKernel :=
  let vto_copy_4_ptr : RegionName := "vto_copy_4"
  let vmul_9_ptr : RegionName := "vmul_9"
  let vaddcmul_4_ptr : RegionName := "vaddcmul_4"
  triton {
    r40_z = tl.arange($(512))
    r40_value = (tl.load($(vmul_9_ptr) + r40_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_4_ptr) + r40_z, dtype=tl.float32) * tl.load($(vto_copy_4_ptr) + r40_z, dtype=tl.float32))
    r40_value = r40_value.to(tl.float32)
    r40_value = tl.broadcast_to(r40_value, [$(512)])
    tl.store($(vaddcmul_4_ptr) + r40_z, r40_value)
  }

def original40Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original40.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original40,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original40Execution

def original41 : ComputeKernel :=
  let vaddcmul_4_ptr : RegionName := "vaddcmul_4"
  let vsqrt_4_ptr : RegionName := "vsqrt_4"
  triton {
    r41_z = tl.arange($(512))
    r41_value = tl.sqrt(tl.load($(vaddcmul_4_ptr) + r41_z, dtype=tl.float32))
    r41_value = r41_value.to(tl.float32)
    r41_value = tl.broadcast_to(r41_value, [$(512)])
    tl.store($(vsqrt_4_ptr) + r41_z, r41_value)
  }

def original41Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original41.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original41,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original41Execution

def original42 : ComputeKernel :=
  let vsqrt_4_ptr : RegionName := "vsqrt_4"
  let vdiv_4_ptr : RegionName := "vdiv_4"
  triton {
    r42_z = tl.arange($(512))
    r42_value = (tl.load($(vsqrt_4_ptr) + r42_z, dtype=tl.float32) / 0.031622776601683805)
    r42_value = r42_value.to(tl.float32)
    r42_value = tl.broadcast_to(r42_value, [$(512)])
    tl.store($(vdiv_4_ptr) + r42_z, r42_value)
  }

def original42Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original42.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original42,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original42Execution

def original43 : ComputeKernel :=
  let vdiv_4_ptr : RegionName := "vdiv_4"
  let vadd_4_ptr : RegionName := "vadd_4"
  triton {
    r43_z = tl.arange($(512))
    r43_value = (tl.load($(vdiv_4_ptr) + r43_z, dtype=tl.float32) + 0.00000001)
    r43_value = r43_value.to(tl.float32)
    r43_value = tl.broadcast_to(r43_value, [$(512)])
    tl.store($(vadd_4_ptr) + r43_z, r43_value)
  }

def original43Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original43.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original43,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original43Execution

def original44 : ComputeKernel :=
  let vmul_8_ptr : RegionName := "vmul_8"
  let vlerp_4_ptr : RegionName := "vlerp_4"
  let vadd_4_ptr : RegionName := "vadd_4"
  let vaddcdiv_4_ptr : RegionName := "vaddcdiv_4"
  triton {
    r44_z = tl.arange($(512))
    r44_value = (tl.load($(vmul_8_ptr) + r44_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_4_ptr) + r44_z, dtype=tl.float32) / tl.load($(vadd_4_ptr) + r44_z, dtype=tl.float32)))
    r44_value = r44_value.to(tl.float32)
    r44_value = tl.broadcast_to(r44_value, [$(512)])
    tl.store($(vaddcdiv_4_ptr) + r44_z, r44_value)
  }

def original44Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original44.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original44,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original44Execution

def original45 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  triton {
    r45_z = tl.arange($(512))
    r45_value = tl.load($(input0_ptr) + (r45_z + $(2560)), dtype=tl.bfloat16)
    r45_value = r45_value.to(tl.float32)
    r45_value = tl.broadcast_to(r45_value, [$(512)])
    tl.store($(vto_copy_5_ptr) + r45_z, r45_value)
  }

def original45Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original45.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original45,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original45Execution

def original46 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_10_ptr : RegionName := "vmul_10"
  triton {
    r46_z = tl.arange($(512))
    r46_value = (tl.load($(parameter0_ptr) + (r46_z + $(2560)), dtype=tl.float32) * 0.99999)
    r46_value = r46_value.to(tl.float32)
    r46_value = tl.broadcast_to(r46_value, [$(512)])
    tl.store($(vmul_10_ptr) + r46_z, r46_value)
  }

def original46Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original46.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original46,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original46Execution

def original47 : ComputeKernel :=
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  let vlerp_5_ptr : RegionName := "vlerp_5"
  triton {
    r47_z = tl.arange($(512))
    r47_value = (0.0 + (tl.load($(vto_copy_5_ptr) + r47_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r47_value = r47_value.to(tl.float32)
    r47_value = tl.broadcast_to(r47_value, [$(512)])
    tl.store($(vlerp_5_ptr) + r47_z, r47_value)
  }

def original47Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original47.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original47,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original47Execution

def original48 : ComputeKernel :=
  let vmul_11_ptr : RegionName := "vmul_11"
  triton {
    r48_z = tl.arange($(512))
    r48_value = (0.0 * 0.999)
    r48_value = r48_value.to(tl.float32)
    r48_value = tl.broadcast_to(r48_value, [$(512)])
    tl.store($(vmul_11_ptr) + r48_z, r48_value)
  }

def original48Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original48.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original48,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original48Execution

def original49 : ComputeKernel :=
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  let vmul_11_ptr : RegionName := "vmul_11"
  let vaddcmul_5_ptr : RegionName := "vaddcmul_5"
  triton {
    r49_z = tl.arange($(512))
    r49_value = (tl.load($(vmul_11_ptr) + r49_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_5_ptr) + r49_z, dtype=tl.float32) * tl.load($(vto_copy_5_ptr) + r49_z, dtype=tl.float32))
    r49_value = r49_value.to(tl.float32)
    r49_value = tl.broadcast_to(r49_value, [$(512)])
    tl.store($(vaddcmul_5_ptr) + r49_z, r49_value)
  }

def original49Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original49.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original49,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original49Execution

def original50 : ComputeKernel :=
  let vaddcmul_5_ptr : RegionName := "vaddcmul_5"
  let vsqrt_5_ptr : RegionName := "vsqrt_5"
  triton {
    r50_z = tl.arange($(512))
    r50_value = tl.sqrt(tl.load($(vaddcmul_5_ptr) + r50_z, dtype=tl.float32))
    r50_value = r50_value.to(tl.float32)
    r50_value = tl.broadcast_to(r50_value, [$(512)])
    tl.store($(vsqrt_5_ptr) + r50_z, r50_value)
  }

def original50Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original50.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original50,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original50Execution

def original51 : ComputeKernel :=
  let vsqrt_5_ptr : RegionName := "vsqrt_5"
  let vdiv_5_ptr : RegionName := "vdiv_5"
  triton {
    r51_z = tl.arange($(512))
    r51_value = (tl.load($(vsqrt_5_ptr) + r51_z, dtype=tl.float32) / 0.031622776601683805)
    r51_value = r51_value.to(tl.float32)
    r51_value = tl.broadcast_to(r51_value, [$(512)])
    tl.store($(vdiv_5_ptr) + r51_z, r51_value)
  }

def original51Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original51.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original51,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original51Execution

def original52 : ComputeKernel :=
  let vdiv_5_ptr : RegionName := "vdiv_5"
  let vadd_5_ptr : RegionName := "vadd_5"
  triton {
    r52_z = tl.arange($(512))
    r52_value = (tl.load($(vdiv_5_ptr) + r52_z, dtype=tl.float32) + 0.00000001)
    r52_value = r52_value.to(tl.float32)
    r52_value = tl.broadcast_to(r52_value, [$(512)])
    tl.store($(vadd_5_ptr) + r52_z, r52_value)
  }

def original52Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original52.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original52,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original52Execution

def original53 : ComputeKernel :=
  let vmul_10_ptr : RegionName := "vmul_10"
  let vlerp_5_ptr : RegionName := "vlerp_5"
  let vadd_5_ptr : RegionName := "vadd_5"
  let vaddcdiv_5_ptr : RegionName := "vaddcdiv_5"
  triton {
    r53_z = tl.arange($(512))
    r53_value = (tl.load($(vmul_10_ptr) + r53_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_5_ptr) + r53_z, dtype=tl.float32) / tl.load($(vadd_5_ptr) + r53_z, dtype=tl.float32)))
    r53_value = r53_value.to(tl.float32)
    r53_value = tl.broadcast_to(r53_value, [$(512)])
    tl.store($(vaddcdiv_5_ptr) + r53_z, r53_value)
  }

def original53Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original53.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original53,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original53Execution

def original54 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_6_ptr : RegionName := "vto_copy_6"
  triton {
    r54_z = tl.arange($(512))
    r54_value = tl.load($(input0_ptr) + (r54_z + $(3072)), dtype=tl.bfloat16)
    r54_value = r54_value.to(tl.float32)
    r54_value = tl.broadcast_to(r54_value, [$(512)])
    tl.store($(vto_copy_6_ptr) + r54_z, r54_value)
  }

def original54Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original54.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original54,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original54Execution

def original55 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_12_ptr : RegionName := "vmul_12"
  triton {
    r55_z = tl.arange($(512))
    r55_value = (tl.load($(parameter0_ptr) + (r55_z + $(3072)), dtype=tl.float32) * 0.99999)
    r55_value = r55_value.to(tl.float32)
    r55_value = tl.broadcast_to(r55_value, [$(512)])
    tl.store($(vmul_12_ptr) + r55_z, r55_value)
  }

def original55Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original55.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original55,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original55Execution

def original56 : ComputeKernel :=
  let vto_copy_6_ptr : RegionName := "vto_copy_6"
  let vlerp_6_ptr : RegionName := "vlerp_6"
  triton {
    r56_z = tl.arange($(512))
    r56_value = (0.0 + (tl.load($(vto_copy_6_ptr) + r56_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r56_value = r56_value.to(tl.float32)
    r56_value = tl.broadcast_to(r56_value, [$(512)])
    tl.store($(vlerp_6_ptr) + r56_z, r56_value)
  }

def original56Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original56.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original56,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original56Execution

def original57 : ComputeKernel :=
  let vmul_13_ptr : RegionName := "vmul_13"
  triton {
    r57_z = tl.arange($(512))
    r57_value = (0.0 * 0.999)
    r57_value = r57_value.to(tl.float32)
    r57_value = tl.broadcast_to(r57_value, [$(512)])
    tl.store($(vmul_13_ptr) + r57_z, r57_value)
  }

def original57Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original57.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original57,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original57Execution

def original58 : ComputeKernel :=
  let vto_copy_6_ptr : RegionName := "vto_copy_6"
  let vmul_13_ptr : RegionName := "vmul_13"
  let vaddcmul_6_ptr : RegionName := "vaddcmul_6"
  triton {
    r58_z = tl.arange($(512))
    r58_value = (tl.load($(vmul_13_ptr) + r58_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_6_ptr) + r58_z, dtype=tl.float32) * tl.load($(vto_copy_6_ptr) + r58_z, dtype=tl.float32))
    r58_value = r58_value.to(tl.float32)
    r58_value = tl.broadcast_to(r58_value, [$(512)])
    tl.store($(vaddcmul_6_ptr) + r58_z, r58_value)
  }

def original58Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original58.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original58,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original58Execution

def original59 : ComputeKernel :=
  let vaddcmul_6_ptr : RegionName := "vaddcmul_6"
  let vsqrt_6_ptr : RegionName := "vsqrt_6"
  triton {
    r59_z = tl.arange($(512))
    r59_value = tl.sqrt(tl.load($(vaddcmul_6_ptr) + r59_z, dtype=tl.float32))
    r59_value = r59_value.to(tl.float32)
    r59_value = tl.broadcast_to(r59_value, [$(512)])
    tl.store($(vsqrt_6_ptr) + r59_z, r59_value)
  }

def original59Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original59.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original59,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original59Execution

def original60 : ComputeKernel :=
  let vsqrt_6_ptr : RegionName := "vsqrt_6"
  let vdiv_6_ptr : RegionName := "vdiv_6"
  triton {
    r60_z = tl.arange($(512))
    r60_value = (tl.load($(vsqrt_6_ptr) + r60_z, dtype=tl.float32) / 0.031622776601683805)
    r60_value = r60_value.to(tl.float32)
    r60_value = tl.broadcast_to(r60_value, [$(512)])
    tl.store($(vdiv_6_ptr) + r60_z, r60_value)
  }

def original60Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original60.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original60,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original60Execution

def original61 : ComputeKernel :=
  let vdiv_6_ptr : RegionName := "vdiv_6"
  let vadd_6_ptr : RegionName := "vadd_6"
  triton {
    r61_z = tl.arange($(512))
    r61_value = (tl.load($(vdiv_6_ptr) + r61_z, dtype=tl.float32) + 0.00000001)
    r61_value = r61_value.to(tl.float32)
    r61_value = tl.broadcast_to(r61_value, [$(512)])
    tl.store($(vadd_6_ptr) + r61_z, r61_value)
  }

def original61Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original61.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original61,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original61Execution

def original62 : ComputeKernel :=
  let vmul_12_ptr : RegionName := "vmul_12"
  let vlerp_6_ptr : RegionName := "vlerp_6"
  let vadd_6_ptr : RegionName := "vadd_6"
  let vaddcdiv_6_ptr : RegionName := "vaddcdiv_6"
  triton {
    r62_z = tl.arange($(512))
    r62_value = (tl.load($(vmul_12_ptr) + r62_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_6_ptr) + r62_z, dtype=tl.float32) / tl.load($(vadd_6_ptr) + r62_z, dtype=tl.float32)))
    r62_value = r62_value.to(tl.float32)
    r62_value = tl.broadcast_to(r62_value, [$(512)])
    tl.store($(vaddcdiv_6_ptr) + r62_z, r62_value)
  }

def original62Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original62.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original62,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original62Execution

def original63 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_7_ptr : RegionName := "vto_copy_7"
  triton {
    r63_z = tl.arange($(512))
    r63_value = tl.load($(input0_ptr) + (r63_z + $(3584)), dtype=tl.bfloat16)
    r63_value = r63_value.to(tl.float32)
    r63_value = tl.broadcast_to(r63_value, [$(512)])
    tl.store($(vto_copy_7_ptr) + r63_z, r63_value)
  }

def original63Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original63.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original63,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original63Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
