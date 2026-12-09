import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def candidateSource : ComputeKernel := VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.Kernels.candidate

def candidate0 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  triton {
    r0_z = tl.arange($(512))
    r0_value = tl.load($(input0_ptr) + r0_z, dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(512)])
    tl.store($(candidate_vto_copy_ptr) + r0_z, r0_value)
  }

def candidate0Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate0.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate0,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate0Execution

def candidate1 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  triton {
    r1_z = tl.arange($(512))
    r1_value = tl.load($(input0_ptr) + (r1_z + $(512)), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(512)])
    tl.store($(candidate_vto_copy_1_ptr) + r1_z, r1_value)
  }

def candidate1Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate1.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate1,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate1Execution

def candidate2 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  triton {
    r2_z = tl.arange($(512))
    r2_value = tl.load($(input0_ptr) + (r2_z + $(1024)), dtype=tl.bfloat16)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(512)])
    tl.store($(candidate_vto_copy_2_ptr) + r2_z, r2_value)
  }

def candidate2Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate2.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate2,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate2Execution

def candidate3 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_3_ptr : RegionName := "candidate_vto_copy_3"
  triton {
    r3_z = tl.arange($(512))
    r3_value = tl.load($(input0_ptr) + (r3_z + $(1536)), dtype=tl.bfloat16)
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(512)])
    tl.store($(candidate_vto_copy_3_ptr) + r3_z, r3_value)
  }

def candidate3Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate3.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate3,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate3Execution

def candidate4 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_4_ptr : RegionName := "candidate_vto_copy_4"
  triton {
    r4_z = tl.arange($(512))
    r4_value = tl.load($(input0_ptr) + (r4_z + $(2048)), dtype=tl.bfloat16)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(512)])
    tl.store($(candidate_vto_copy_4_ptr) + r4_z, r4_value)
  }

def candidate4Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate4.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate4,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate4Execution

def candidate5 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_5_ptr : RegionName := "candidate_vto_copy_5"
  triton {
    r5_z = tl.arange($(512))
    r5_value = tl.load($(input0_ptr) + (r5_z + $(2560)), dtype=tl.bfloat16)
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(512)])
    tl.store($(candidate_vto_copy_5_ptr) + r5_z, r5_value)
  }

def candidate5Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate5.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate5,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate5Execution

def candidate6 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_6_ptr : RegionName := "candidate_vto_copy_6"
  triton {
    r6_z = tl.arange($(512))
    r6_value = tl.load($(input0_ptr) + (r6_z + $(3072)), dtype=tl.bfloat16)
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(512)])
    tl.store($(candidate_vto_copy_6_ptr) + r6_z, r6_value)
  }

def candidate6Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate6.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate6,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate6Execution

def candidate7 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_7_ptr : RegionName := "candidate_vto_copy_7"
  triton {
    r7_z = tl.arange($(512))
    r7_value = tl.load($(input0_ptr) + (r7_z + $(3584)), dtype=tl.bfloat16)
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(512)])
    tl.store($(candidate_vto_copy_7_ptr) + r7_z, r7_value)
  }

def candidate7Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate7.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate7,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate7Execution

def candidate8 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_8_ptr : RegionName := "candidate_vto_copy_8"
  triton {
    r8_z = tl.arange($(512))
    r8_value = tl.load($(input0_ptr) + (r8_z + $(4096)), dtype=tl.bfloat16)
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(512)])
    tl.store($(candidate_vto_copy_8_ptr) + r8_z, r8_value)
  }

def candidate8Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate8.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate8,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate8Execution

def candidate9 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_9_ptr : RegionName := "candidate_vto_copy_9"
  triton {
    r9_z = tl.arange($(512))
    r9_value = tl.load($(input0_ptr) + (r9_z + $(4608)), dtype=tl.bfloat16)
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(512)])
    tl.store($(candidate_vto_copy_9_ptr) + r9_z, r9_value)
  }

def candidate9Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate9.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate9,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate9Execution

def candidate10 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_10_ptr : RegionName := "candidate_vto_copy_10"
  triton {
    r10_z = tl.arange($(512))
    r10_value = tl.load($(input0_ptr) + (r10_z + $(5120)), dtype=tl.bfloat16)
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(512)])
    tl.store($(candidate_vto_copy_10_ptr) + r10_z, r10_value)
  }

def candidate10Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate10.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate10,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate10Execution

def candidate11 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_11_ptr : RegionName := "candidate_vto_copy_11"
  triton {
    r11_z = tl.arange($(512))
    r11_value = tl.load($(input0_ptr) + (r11_z + $(5632)), dtype=tl.bfloat16)
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(512)])
    tl.store($(candidate_vto_copy_11_ptr) + r11_z, r11_value)
  }

def candidate11Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate11.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate11,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate11Execution

def candidate12 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_12_ptr : RegionName := "candidate_vto_copy_12"
  triton {
    r12_z = tl.arange($(512))
    r12_value = tl.load($(input0_ptr) + (r12_z + $(6144)), dtype=tl.bfloat16)
    r12_value = r12_value.to(tl.float32)
    r12_value = tl.broadcast_to(r12_value, [$(512)])
    tl.store($(candidate_vto_copy_12_ptr) + r12_z, r12_value)
  }

def candidate12Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate12.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate12,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate12Execution

def candidate13 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_13_ptr : RegionName := "candidate_vto_copy_13"
  triton {
    r13_z = tl.arange($(512))
    r13_value = tl.load($(input0_ptr) + (r13_z + $(6656)), dtype=tl.bfloat16)
    r13_value = r13_value.to(tl.float32)
    r13_value = tl.broadcast_to(r13_value, [$(512)])
    tl.store($(candidate_vto_copy_13_ptr) + r13_z, r13_value)
  }

def candidate13Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate13.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate13,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate13Execution

def candidate14 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_14_ptr : RegionName := "candidate_vto_copy_14"
  triton {
    r14_z = tl.arange($(512))
    r14_value = tl.load($(input0_ptr) + (r14_z + $(7168)), dtype=tl.bfloat16)
    r14_value = r14_value.to(tl.float32)
    r14_value = tl.broadcast_to(r14_value, [$(512)])
    tl.store($(candidate_vto_copy_14_ptr) + r14_z, r14_value)
  }

def candidate14Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate14.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate14,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate14Execution

def candidate15 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_15_ptr : RegionName := "candidate_vto_copy_15"
  triton {
    r15_z = tl.arange($(512))
    r15_value = tl.load($(input0_ptr) + (r15_z + $(7680)), dtype=tl.bfloat16)
    r15_value = r15_value.to(tl.float32)
    r15_value = tl.broadcast_to(r15_value, [$(512)])
    tl.store($(candidate_vto_copy_15_ptr) + r15_z, r15_value)
  }

def candidate15Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate15.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate15,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate15Execution

def candidate16 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_16_ptr : RegionName := "candidate_vto_copy_16"
  triton {
    r16_z = tl.arange($(512))
    r16_value = tl.load($(input0_ptr) + (r16_z + $(8192)), dtype=tl.bfloat16)
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(512)])
    tl.store($(candidate_vto_copy_16_ptr) + r16_z, r16_value)
  }

def candidate16Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate16.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate16,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate16Execution

def candidate17 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_17_ptr : RegionName := "candidate_vto_copy_17"
  triton {
    r17_z = tl.arange($(512))
    r17_value = tl.load($(input0_ptr) + (r17_z + $(8704)), dtype=tl.bfloat16)
    r17_value = r17_value.to(tl.float32)
    r17_value = tl.broadcast_to(r17_value, [$(512)])
    tl.store($(candidate_vto_copy_17_ptr) + r17_z, r17_value)
  }

def candidate17Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate17.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate17,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate17Execution

def candidate18 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_18_ptr : RegionName := "candidate_vto_copy_18"
  triton {
    r18_z = tl.arange($(512))
    r18_value = tl.load($(input0_ptr) + (r18_z + $(9216)), dtype=tl.bfloat16)
    r18_value = r18_value.to(tl.float32)
    r18_value = tl.broadcast_to(r18_value, [$(512)])
    tl.store($(candidate_vto_copy_18_ptr) + r18_z, r18_value)
  }

def candidate18Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate18.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate18,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate18Execution

def candidate19 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_19_ptr : RegionName := "candidate_vto_copy_19"
  triton {
    r19_z = tl.arange($(512))
    r19_value = tl.load($(input0_ptr) + (r19_z + $(9728)), dtype=tl.bfloat16)
    r19_value = r19_value.to(tl.float32)
    r19_value = tl.broadcast_to(r19_value, [$(512)])
    tl.store($(candidate_vto_copy_19_ptr) + r19_z, r19_value)
  }

def candidate19Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate19.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate19,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate19Execution

def candidate20 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_20_ptr : RegionName := "candidate_vto_copy_20"
  triton {
    r20_z = tl.arange($(512))
    r20_value = tl.load($(input0_ptr) + (r20_z + $(10240)), dtype=tl.bfloat16)
    r20_value = r20_value.to(tl.float32)
    r20_value = tl.broadcast_to(r20_value, [$(512)])
    tl.store($(candidate_vto_copy_20_ptr) + r20_z, r20_value)
  }

def candidate20Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate20.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate20,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate20Execution

def candidate21 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_21_ptr : RegionName := "candidate_vto_copy_21"
  triton {
    r21_z = tl.arange($(512))
    r21_value = tl.load($(input0_ptr) + (r21_z + $(10752)), dtype=tl.bfloat16)
    r21_value = r21_value.to(tl.float32)
    r21_value = tl.broadcast_to(r21_value, [$(512)])
    tl.store($(candidate_vto_copy_21_ptr) + r21_z, r21_value)
  }

def candidate21Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate21.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate21,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate21Execution

def candidate22 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_22_ptr : RegionName := "candidate_vto_copy_22"
  triton {
    r22_z = tl.arange($(512))
    r22_value = tl.load($(input0_ptr) + (r22_z + $(11264)), dtype=tl.bfloat16)
    r22_value = r22_value.to(tl.float32)
    r22_value = tl.broadcast_to(r22_value, [$(512)])
    tl.store($(candidate_vto_copy_22_ptr) + r22_z, r22_value)
  }

def candidate22Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate22.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate22,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate22Execution

def candidate23 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_23_ptr : RegionName := "candidate_vto_copy_23"
  triton {
    r23_z = tl.arange($(512))
    r23_value = tl.load($(input0_ptr) + (r23_z + $(11776)), dtype=tl.bfloat16)
    r23_value = r23_value.to(tl.float32)
    r23_value = tl.broadcast_to(r23_value, [$(512)])
    tl.store($(candidate_vto_copy_23_ptr) + r23_z, r23_value)
  }

def candidate23Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate23.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate23,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate23Execution

def candidate24 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_24_ptr : RegionName := "candidate_vto_copy_24"
  triton {
    r24_z = tl.arange($(512))
    r24_value = tl.load($(input0_ptr) + (r24_z + $(12288)), dtype=tl.bfloat16)
    r24_value = r24_value.to(tl.float32)
    r24_value = tl.broadcast_to(r24_value, [$(512)])
    tl.store($(candidate_vto_copy_24_ptr) + r24_z, r24_value)
  }

def candidate24Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate24.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate24,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate24Execution

def candidate25 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_25_ptr : RegionName := "candidate_vto_copy_25"
  triton {
    r25_z = tl.arange($(512))
    r25_value = tl.load($(input0_ptr) + (r25_z + $(12800)), dtype=tl.bfloat16)
    r25_value = r25_value.to(tl.float32)
    r25_value = tl.broadcast_to(r25_value, [$(512)])
    tl.store($(candidate_vto_copy_25_ptr) + r25_z, r25_value)
  }

def candidate25Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate25.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate25,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate25Execution

def candidate26 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_26_ptr : RegionName := "candidate_vto_copy_26"
  triton {
    r26_z = tl.arange($(512))
    r26_value = tl.load($(input0_ptr) + (r26_z + $(13312)), dtype=tl.bfloat16)
    r26_value = r26_value.to(tl.float32)
    r26_value = tl.broadcast_to(r26_value, [$(512)])
    tl.store($(candidate_vto_copy_26_ptr) + r26_z, r26_value)
  }

def candidate26Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate26.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate26,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate26Execution

def candidate27 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_27_ptr : RegionName := "candidate_vto_copy_27"
  triton {
    r27_z = tl.arange($(512))
    r27_value = tl.load($(input0_ptr) + (r27_z + $(13824)), dtype=tl.bfloat16)
    r27_value = r27_value.to(tl.float32)
    r27_value = tl.broadcast_to(r27_value, [$(512)])
    tl.store($(candidate_vto_copy_27_ptr) + r27_z, r27_value)
  }

def candidate27Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate27.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate27,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate27Execution

def candidate28 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_28_ptr : RegionName := "candidate_vto_copy_28"
  triton {
    r28_z = tl.arange($(512))
    r28_value = tl.load($(input0_ptr) + (r28_z + $(14336)), dtype=tl.bfloat16)
    r28_value = r28_value.to(tl.float32)
    r28_value = tl.broadcast_to(r28_value, [$(512)])
    tl.store($(candidate_vto_copy_28_ptr) + r28_z, r28_value)
  }

def candidate28Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate28.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate28,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate28Execution

def candidate29 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_29_ptr : RegionName := "candidate_vto_copy_29"
  triton {
    r29_z = tl.arange($(512))
    r29_value = tl.load($(input0_ptr) + (r29_z + $(14848)), dtype=tl.bfloat16)
    r29_value = r29_value.to(tl.float32)
    r29_value = tl.broadcast_to(r29_value, [$(512)])
    tl.store($(candidate_vto_copy_29_ptr) + r29_z, r29_value)
  }

def candidate29Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate29.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate29,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate29Execution

def candidate30 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_30_ptr : RegionName := "candidate_vto_copy_30"
  triton {
    r30_z = tl.arange($(512))
    r30_value = tl.load($(input0_ptr) + (r30_z + $(15360)), dtype=tl.bfloat16)
    r30_value = r30_value.to(tl.float32)
    r30_value = tl.broadcast_to(r30_value, [$(512)])
    tl.store($(candidate_vto_copy_30_ptr) + r30_z, r30_value)
  }

def candidate30Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate30.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate30,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate30Execution

def candidate31 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_31_ptr : RegionName := "candidate_vto_copy_31"
  triton {
    r31_z = tl.arange($(512))
    r31_value = tl.load($(input0_ptr) + (r31_z + $(15872)), dtype=tl.bfloat16)
    r31_value = r31_value.to(tl.float32)
    r31_value = tl.broadcast_to(r31_value, [$(512)])
    tl.store($(candidate_vto_copy_31_ptr) + r31_z, r31_value)
  }

def candidate31Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate31.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate31,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate31Execution

def candidate32 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  triton {
    r32_z = tl.arange($(512))
    r32_value = (tl.load($(parameter0_ptr) + r32_z, dtype=tl.float32) * 0.99999)
    r32_value = r32_value.to(tl.float32)
    r32_value = tl.broadcast_to(r32_value, [$(512)])
    tl.store($(candidate_vmul_ptr) + r32_z, r32_value)
  }

def candidate32Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate32.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate32,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate32Execution

def candidate33 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_1_ptr : RegionName := "candidate_vmul_1"
  triton {
    r33_z = tl.arange($(512))
    r33_value = (tl.load($(parameter0_ptr) + (r33_z + $(512)), dtype=tl.float32) * 0.99999)
    r33_value = r33_value.to(tl.float32)
    r33_value = tl.broadcast_to(r33_value, [$(512)])
    tl.store($(candidate_vmul_1_ptr) + r33_z, r33_value)
  }

def candidate33Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate33.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate33,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate33Execution

def candidate34 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_2_ptr : RegionName := "candidate_vmul_2"
  triton {
    r34_z = tl.arange($(512))
    r34_value = (tl.load($(parameter0_ptr) + (r34_z + $(1024)), dtype=tl.float32) * 0.99999)
    r34_value = r34_value.to(tl.float32)
    r34_value = tl.broadcast_to(r34_value, [$(512)])
    tl.store($(candidate_vmul_2_ptr) + r34_z, r34_value)
  }

def candidate34Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate34.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate34,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate34Execution

def candidate35 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_3_ptr : RegionName := "candidate_vmul_3"
  triton {
    r35_z = tl.arange($(512))
    r35_value = (tl.load($(parameter0_ptr) + (r35_z + $(1536)), dtype=tl.float32) * 0.99999)
    r35_value = r35_value.to(tl.float32)
    r35_value = tl.broadcast_to(r35_value, [$(512)])
    tl.store($(candidate_vmul_3_ptr) + r35_z, r35_value)
  }

def candidate35Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate35.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate35,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate35Execution

def candidate36 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_4_ptr : RegionName := "candidate_vmul_4"
  triton {
    r36_z = tl.arange($(512))
    r36_value = (tl.load($(parameter0_ptr) + (r36_z + $(2048)), dtype=tl.float32) * 0.99999)
    r36_value = r36_value.to(tl.float32)
    r36_value = tl.broadcast_to(r36_value, [$(512)])
    tl.store($(candidate_vmul_4_ptr) + r36_z, r36_value)
  }

def candidate36Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate36.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate36,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate36Execution

def candidate37 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_5_ptr : RegionName := "candidate_vmul_5"
  triton {
    r37_z = tl.arange($(512))
    r37_value = (tl.load($(parameter0_ptr) + (r37_z + $(2560)), dtype=tl.float32) * 0.99999)
    r37_value = r37_value.to(tl.float32)
    r37_value = tl.broadcast_to(r37_value, [$(512)])
    tl.store($(candidate_vmul_5_ptr) + r37_z, r37_value)
  }

def candidate37Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate37.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate37,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate37Execution

def candidate38 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_6_ptr : RegionName := "candidate_vmul_6"
  triton {
    r38_z = tl.arange($(512))
    r38_value = (tl.load($(parameter0_ptr) + (r38_z + $(3072)), dtype=tl.float32) * 0.99999)
    r38_value = r38_value.to(tl.float32)
    r38_value = tl.broadcast_to(r38_value, [$(512)])
    tl.store($(candidate_vmul_6_ptr) + r38_z, r38_value)
  }

def candidate38Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate38.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate38,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate38Execution

def candidate39 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_7_ptr : RegionName := "candidate_vmul_7"
  triton {
    r39_z = tl.arange($(512))
    r39_value = (tl.load($(parameter0_ptr) + (r39_z + $(3584)), dtype=tl.float32) * 0.99999)
    r39_value = r39_value.to(tl.float32)
    r39_value = tl.broadcast_to(r39_value, [$(512)])
    tl.store($(candidate_vmul_7_ptr) + r39_z, r39_value)
  }

def candidate39Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate39.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate39,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate39Execution

def candidate40 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_8_ptr : RegionName := "candidate_vmul_8"
  triton {
    r40_z = tl.arange($(512))
    r40_value = (tl.load($(parameter0_ptr) + (r40_z + $(4096)), dtype=tl.float32) * 0.99999)
    r40_value = r40_value.to(tl.float32)
    r40_value = tl.broadcast_to(r40_value, [$(512)])
    tl.store($(candidate_vmul_8_ptr) + r40_z, r40_value)
  }

def candidate40Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate40.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate40,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate40Execution

def candidate41 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_9_ptr : RegionName := "candidate_vmul_9"
  triton {
    r41_z = tl.arange($(512))
    r41_value = (tl.load($(parameter0_ptr) + (r41_z + $(4608)), dtype=tl.float32) * 0.99999)
    r41_value = r41_value.to(tl.float32)
    r41_value = tl.broadcast_to(r41_value, [$(512)])
    tl.store($(candidate_vmul_9_ptr) + r41_z, r41_value)
  }

def candidate41Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate41.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate41,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate41Execution

def candidate42 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_10_ptr : RegionName := "candidate_vmul_10"
  triton {
    r42_z = tl.arange($(512))
    r42_value = (tl.load($(parameter0_ptr) + (r42_z + $(5120)), dtype=tl.float32) * 0.99999)
    r42_value = r42_value.to(tl.float32)
    r42_value = tl.broadcast_to(r42_value, [$(512)])
    tl.store($(candidate_vmul_10_ptr) + r42_z, r42_value)
  }

def candidate42Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate42.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate42,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate42Execution

def candidate43 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_11_ptr : RegionName := "candidate_vmul_11"
  triton {
    r43_z = tl.arange($(512))
    r43_value = (tl.load($(parameter0_ptr) + (r43_z + $(5632)), dtype=tl.float32) * 0.99999)
    r43_value = r43_value.to(tl.float32)
    r43_value = tl.broadcast_to(r43_value, [$(512)])
    tl.store($(candidate_vmul_11_ptr) + r43_z, r43_value)
  }

def candidate43Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate43.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate43,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate43Execution

def candidate44 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_12_ptr : RegionName := "candidate_vmul_12"
  triton {
    r44_z = tl.arange($(512))
    r44_value = (tl.load($(parameter0_ptr) + (r44_z + $(6144)), dtype=tl.float32) * 0.99999)
    r44_value = r44_value.to(tl.float32)
    r44_value = tl.broadcast_to(r44_value, [$(512)])
    tl.store($(candidate_vmul_12_ptr) + r44_z, r44_value)
  }

def candidate44Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate44.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate44,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate44Execution

def candidate45 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_13_ptr : RegionName := "candidate_vmul_13"
  triton {
    r45_z = tl.arange($(512))
    r45_value = (tl.load($(parameter0_ptr) + (r45_z + $(6656)), dtype=tl.float32) * 0.99999)
    r45_value = r45_value.to(tl.float32)
    r45_value = tl.broadcast_to(r45_value, [$(512)])
    tl.store($(candidate_vmul_13_ptr) + r45_z, r45_value)
  }

def candidate45Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate45.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate45,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate45Execution

def candidate46 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_14_ptr : RegionName := "candidate_vmul_14"
  triton {
    r46_z = tl.arange($(512))
    r46_value = (tl.load($(parameter0_ptr) + (r46_z + $(7168)), dtype=tl.float32) * 0.99999)
    r46_value = r46_value.to(tl.float32)
    r46_value = tl.broadcast_to(r46_value, [$(512)])
    tl.store($(candidate_vmul_14_ptr) + r46_z, r46_value)
  }

def candidate46Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate46.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate46,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate46Execution

def candidate47 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_15_ptr : RegionName := "candidate_vmul_15"
  triton {
    r47_z = tl.arange($(512))
    r47_value = (tl.load($(parameter0_ptr) + (r47_z + $(7680)), dtype=tl.float32) * 0.99999)
    r47_value = r47_value.to(tl.float32)
    r47_value = tl.broadcast_to(r47_value, [$(512)])
    tl.store($(candidate_vmul_15_ptr) + r47_z, r47_value)
  }

def candidate47Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate47.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate47,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate47Execution

def candidate48 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_16_ptr : RegionName := "candidate_vmul_16"
  triton {
    r48_z = tl.arange($(512))
    r48_value = (tl.load($(parameter0_ptr) + (r48_z + $(8192)), dtype=tl.float32) * 0.99999)
    r48_value = r48_value.to(tl.float32)
    r48_value = tl.broadcast_to(r48_value, [$(512)])
    tl.store($(candidate_vmul_16_ptr) + r48_z, r48_value)
  }

def candidate48Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate48.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate48,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate48Execution

def candidate49 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_17_ptr : RegionName := "candidate_vmul_17"
  triton {
    r49_z = tl.arange($(512))
    r49_value = (tl.load($(parameter0_ptr) + (r49_z + $(8704)), dtype=tl.float32) * 0.99999)
    r49_value = r49_value.to(tl.float32)
    r49_value = tl.broadcast_to(r49_value, [$(512)])
    tl.store($(candidate_vmul_17_ptr) + r49_z, r49_value)
  }

def candidate49Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate49.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate49,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate49Execution

def candidate50 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_18_ptr : RegionName := "candidate_vmul_18"
  triton {
    r50_z = tl.arange($(512))
    r50_value = (tl.load($(parameter0_ptr) + (r50_z + $(9216)), dtype=tl.float32) * 0.99999)
    r50_value = r50_value.to(tl.float32)
    r50_value = tl.broadcast_to(r50_value, [$(512)])
    tl.store($(candidate_vmul_18_ptr) + r50_z, r50_value)
  }

def candidate50Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate50.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate50,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate50Execution

def candidate51 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_19_ptr : RegionName := "candidate_vmul_19"
  triton {
    r51_z = tl.arange($(512))
    r51_value = (tl.load($(parameter0_ptr) + (r51_z + $(9728)), dtype=tl.float32) * 0.99999)
    r51_value = r51_value.to(tl.float32)
    r51_value = tl.broadcast_to(r51_value, [$(512)])
    tl.store($(candidate_vmul_19_ptr) + r51_z, r51_value)
  }

def candidate51Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate51.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate51,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate51Execution

def candidate52 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_20_ptr : RegionName := "candidate_vmul_20"
  triton {
    r52_z = tl.arange($(512))
    r52_value = (tl.load($(parameter0_ptr) + (r52_z + $(10240)), dtype=tl.float32) * 0.99999)
    r52_value = r52_value.to(tl.float32)
    r52_value = tl.broadcast_to(r52_value, [$(512)])
    tl.store($(candidate_vmul_20_ptr) + r52_z, r52_value)
  }

def candidate52Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate52.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate52,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate52Execution

def candidate53 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_21_ptr : RegionName := "candidate_vmul_21"
  triton {
    r53_z = tl.arange($(512))
    r53_value = (tl.load($(parameter0_ptr) + (r53_z + $(10752)), dtype=tl.float32) * 0.99999)
    r53_value = r53_value.to(tl.float32)
    r53_value = tl.broadcast_to(r53_value, [$(512)])
    tl.store($(candidate_vmul_21_ptr) + r53_z, r53_value)
  }

def candidate53Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate53.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate53,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate53Execution

def candidate54 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_22_ptr : RegionName := "candidate_vmul_22"
  triton {
    r54_z = tl.arange($(512))
    r54_value = (tl.load($(parameter0_ptr) + (r54_z + $(11264)), dtype=tl.float32) * 0.99999)
    r54_value = r54_value.to(tl.float32)
    r54_value = tl.broadcast_to(r54_value, [$(512)])
    tl.store($(candidate_vmul_22_ptr) + r54_z, r54_value)
  }

def candidate54Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate54.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate54,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate54Execution

def candidate55 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_23_ptr : RegionName := "candidate_vmul_23"
  triton {
    r55_z = tl.arange($(512))
    r55_value = (tl.load($(parameter0_ptr) + (r55_z + $(11776)), dtype=tl.float32) * 0.99999)
    r55_value = r55_value.to(tl.float32)
    r55_value = tl.broadcast_to(r55_value, [$(512)])
    tl.store($(candidate_vmul_23_ptr) + r55_z, r55_value)
  }

def candidate55Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate55.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate55,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate55Execution

def candidate56 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_24_ptr : RegionName := "candidate_vmul_24"
  triton {
    r56_z = tl.arange($(512))
    r56_value = (tl.load($(parameter0_ptr) + (r56_z + $(12288)), dtype=tl.float32) * 0.99999)
    r56_value = r56_value.to(tl.float32)
    r56_value = tl.broadcast_to(r56_value, [$(512)])
    tl.store($(candidate_vmul_24_ptr) + r56_z, r56_value)
  }

def candidate56Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate56.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate56,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate56Execution

def candidate57 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_25_ptr : RegionName := "candidate_vmul_25"
  triton {
    r57_z = tl.arange($(512))
    r57_value = (tl.load($(parameter0_ptr) + (r57_z + $(12800)), dtype=tl.float32) * 0.99999)
    r57_value = r57_value.to(tl.float32)
    r57_value = tl.broadcast_to(r57_value, [$(512)])
    tl.store($(candidate_vmul_25_ptr) + r57_z, r57_value)
  }

def candidate57Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate57.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate57,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate57Execution

def candidate58 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_26_ptr : RegionName := "candidate_vmul_26"
  triton {
    r58_z = tl.arange($(512))
    r58_value = (tl.load($(parameter0_ptr) + (r58_z + $(13312)), dtype=tl.float32) * 0.99999)
    r58_value = r58_value.to(tl.float32)
    r58_value = tl.broadcast_to(r58_value, [$(512)])
    tl.store($(candidate_vmul_26_ptr) + r58_z, r58_value)
  }

def candidate58Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate58.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate58,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate58Execution

def candidate59 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_27_ptr : RegionName := "candidate_vmul_27"
  triton {
    r59_z = tl.arange($(512))
    r59_value = (tl.load($(parameter0_ptr) + (r59_z + $(13824)), dtype=tl.float32) * 0.99999)
    r59_value = r59_value.to(tl.float32)
    r59_value = tl.broadcast_to(r59_value, [$(512)])
    tl.store($(candidate_vmul_27_ptr) + r59_z, r59_value)
  }

def candidate59Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate59.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate59,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate59Execution

def candidate60 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_28_ptr : RegionName := "candidate_vmul_28"
  triton {
    r60_z = tl.arange($(512))
    r60_value = (tl.load($(parameter0_ptr) + (r60_z + $(14336)), dtype=tl.float32) * 0.99999)
    r60_value = r60_value.to(tl.float32)
    r60_value = tl.broadcast_to(r60_value, [$(512)])
    tl.store($(candidate_vmul_28_ptr) + r60_z, r60_value)
  }

def candidate60Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate60.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate60,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate60Execution

def candidate61 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_29_ptr : RegionName := "candidate_vmul_29"
  triton {
    r61_z = tl.arange($(512))
    r61_value = (tl.load($(parameter0_ptr) + (r61_z + $(14848)), dtype=tl.float32) * 0.99999)
    r61_value = r61_value.to(tl.float32)
    r61_value = tl.broadcast_to(r61_value, [$(512)])
    tl.store($(candidate_vmul_29_ptr) + r61_z, r61_value)
  }

def candidate61Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate61.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate61,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate61Execution

def candidate62 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_30_ptr : RegionName := "candidate_vmul_30"
  triton {
    r62_z = tl.arange($(512))
    r62_value = (tl.load($(parameter0_ptr) + (r62_z + $(15360)), dtype=tl.float32) * 0.99999)
    r62_value = r62_value.to(tl.float32)
    r62_value = tl.broadcast_to(r62_value, [$(512)])
    tl.store($(candidate_vmul_30_ptr) + r62_z, r62_value)
  }

def candidate62Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate62.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate62,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate62Execution

def candidate63 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_31_ptr : RegionName := "candidate_vmul_31"
  triton {
    r63_z = tl.arange($(512))
    r63_value = (tl.load($(parameter0_ptr) + (r63_z + $(15872)), dtype=tl.float32) * 0.99999)
    r63_value = r63_value.to(tl.float32)
    r63_value = tl.broadcast_to(r63_value, [$(512)])
    tl.store($(candidate_vmul_31_ptr) + r63_z, r63_value)
  }

def candidate63Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate63.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate63,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate63Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
