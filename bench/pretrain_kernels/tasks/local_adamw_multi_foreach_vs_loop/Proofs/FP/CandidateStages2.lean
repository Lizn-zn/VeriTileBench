import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def candidate128 : ComputeKernel :=
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  let candidate_vmul_32_ptr : RegionName := "candidate_vmul_32"
  let candidate_vaddcmul_ptr : RegionName := "candidate_vaddcmul"
  triton {
    r128_z = tl.arange($(512))
    r128_value = (tl.load($(candidate_vmul_32_ptr) + r128_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_ptr) + r128_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_ptr) + r128_z, dtype=tl.float32))
    r128_value = r128_value.to(tl.float32)
    r128_value = tl.broadcast_to(r128_value, [$(512)])
    tl.store($(candidate_vaddcmul_ptr) + r128_z, r128_value)
  }

def candidate128Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate128.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate128,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate128Execution

def candidate129 : ComputeKernel :=
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  let candidate_vmul_33_ptr : RegionName := "candidate_vmul_33"
  let candidate_vaddcmul_1_ptr : RegionName := "candidate_vaddcmul_1"
  triton {
    r129_z = tl.arange($(512))
    r129_value = (tl.load($(candidate_vmul_33_ptr) + r129_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_1_ptr) + r129_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_1_ptr) + r129_z, dtype=tl.float32))
    r129_value = r129_value.to(tl.float32)
    r129_value = tl.broadcast_to(r129_value, [$(512)])
    tl.store($(candidate_vaddcmul_1_ptr) + r129_z, r129_value)
  }

def candidate129Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate129.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate129,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate129Execution

def candidate130 : ComputeKernel :=
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  let candidate_vmul_34_ptr : RegionName := "candidate_vmul_34"
  let candidate_vaddcmul_2_ptr : RegionName := "candidate_vaddcmul_2"
  triton {
    r130_z = tl.arange($(512))
    r130_value = (tl.load($(candidate_vmul_34_ptr) + r130_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_2_ptr) + r130_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_2_ptr) + r130_z, dtype=tl.float32))
    r130_value = r130_value.to(tl.float32)
    r130_value = tl.broadcast_to(r130_value, [$(512)])
    tl.store($(candidate_vaddcmul_2_ptr) + r130_z, r130_value)
  }

def candidate130Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate130.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate130,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate130Execution

def candidate131 : ComputeKernel :=
  let candidate_vto_copy_3_ptr : RegionName := "candidate_vto_copy_3"
  let candidate_vmul_35_ptr : RegionName := "candidate_vmul_35"
  let candidate_vaddcmul_3_ptr : RegionName := "candidate_vaddcmul_3"
  triton {
    r131_z = tl.arange($(512))
    r131_value = (tl.load($(candidate_vmul_35_ptr) + r131_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_3_ptr) + r131_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_3_ptr) + r131_z, dtype=tl.float32))
    r131_value = r131_value.to(tl.float32)
    r131_value = tl.broadcast_to(r131_value, [$(512)])
    tl.store($(candidate_vaddcmul_3_ptr) + r131_z, r131_value)
  }

def candidate131Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate131.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate131,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate131Execution

def candidate132 : ComputeKernel :=
  let candidate_vto_copy_4_ptr : RegionName := "candidate_vto_copy_4"
  let candidate_vmul_36_ptr : RegionName := "candidate_vmul_36"
  let candidate_vaddcmul_4_ptr : RegionName := "candidate_vaddcmul_4"
  triton {
    r132_z = tl.arange($(512))
    r132_value = (tl.load($(candidate_vmul_36_ptr) + r132_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_4_ptr) + r132_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_4_ptr) + r132_z, dtype=tl.float32))
    r132_value = r132_value.to(tl.float32)
    r132_value = tl.broadcast_to(r132_value, [$(512)])
    tl.store($(candidate_vaddcmul_4_ptr) + r132_z, r132_value)
  }

def candidate132Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate132.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate132,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate132Execution

def candidate133 : ComputeKernel :=
  let candidate_vto_copy_5_ptr : RegionName := "candidate_vto_copy_5"
  let candidate_vmul_37_ptr : RegionName := "candidate_vmul_37"
  let candidate_vaddcmul_5_ptr : RegionName := "candidate_vaddcmul_5"
  triton {
    r133_z = tl.arange($(512))
    r133_value = (tl.load($(candidate_vmul_37_ptr) + r133_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_5_ptr) + r133_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_5_ptr) + r133_z, dtype=tl.float32))
    r133_value = r133_value.to(tl.float32)
    r133_value = tl.broadcast_to(r133_value, [$(512)])
    tl.store($(candidate_vaddcmul_5_ptr) + r133_z, r133_value)
  }

def candidate133Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate133.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate133,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate133Execution

def candidate134 : ComputeKernel :=
  let candidate_vto_copy_6_ptr : RegionName := "candidate_vto_copy_6"
  let candidate_vmul_38_ptr : RegionName := "candidate_vmul_38"
  let candidate_vaddcmul_6_ptr : RegionName := "candidate_vaddcmul_6"
  triton {
    r134_z = tl.arange($(512))
    r134_value = (tl.load($(candidate_vmul_38_ptr) + r134_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_6_ptr) + r134_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_6_ptr) + r134_z, dtype=tl.float32))
    r134_value = r134_value.to(tl.float32)
    r134_value = tl.broadcast_to(r134_value, [$(512)])
    tl.store($(candidate_vaddcmul_6_ptr) + r134_z, r134_value)
  }

def candidate134Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate134.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate134,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate134Execution

def candidate135 : ComputeKernel :=
  let candidate_vto_copy_7_ptr : RegionName := "candidate_vto_copy_7"
  let candidate_vmul_39_ptr : RegionName := "candidate_vmul_39"
  let candidate_vaddcmul_7_ptr : RegionName := "candidate_vaddcmul_7"
  triton {
    r135_z = tl.arange($(512))
    r135_value = (tl.load($(candidate_vmul_39_ptr) + r135_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_7_ptr) + r135_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_7_ptr) + r135_z, dtype=tl.float32))
    r135_value = r135_value.to(tl.float32)
    r135_value = tl.broadcast_to(r135_value, [$(512)])
    tl.store($(candidate_vaddcmul_7_ptr) + r135_z, r135_value)
  }

def candidate135Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate135.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate135,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate135Execution

def candidate136 : ComputeKernel :=
  let candidate_vto_copy_8_ptr : RegionName := "candidate_vto_copy_8"
  let candidate_vmul_40_ptr : RegionName := "candidate_vmul_40"
  let candidate_vaddcmul_8_ptr : RegionName := "candidate_vaddcmul_8"
  triton {
    r136_z = tl.arange($(512))
    r136_value = (tl.load($(candidate_vmul_40_ptr) + r136_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_8_ptr) + r136_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_8_ptr) + r136_z, dtype=tl.float32))
    r136_value = r136_value.to(tl.float32)
    r136_value = tl.broadcast_to(r136_value, [$(512)])
    tl.store($(candidate_vaddcmul_8_ptr) + r136_z, r136_value)
  }

def candidate136Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate136.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate136,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate136Execution

def candidate137 : ComputeKernel :=
  let candidate_vto_copy_9_ptr : RegionName := "candidate_vto_copy_9"
  let candidate_vmul_41_ptr : RegionName := "candidate_vmul_41"
  let candidate_vaddcmul_9_ptr : RegionName := "candidate_vaddcmul_9"
  triton {
    r137_z = tl.arange($(512))
    r137_value = (tl.load($(candidate_vmul_41_ptr) + r137_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_9_ptr) + r137_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_9_ptr) + r137_z, dtype=tl.float32))
    r137_value = r137_value.to(tl.float32)
    r137_value = tl.broadcast_to(r137_value, [$(512)])
    tl.store($(candidate_vaddcmul_9_ptr) + r137_z, r137_value)
  }

def candidate137Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate137.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate137,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate137Execution

def candidate138 : ComputeKernel :=
  let candidate_vto_copy_10_ptr : RegionName := "candidate_vto_copy_10"
  let candidate_vmul_42_ptr : RegionName := "candidate_vmul_42"
  let candidate_vaddcmul_10_ptr : RegionName := "candidate_vaddcmul_10"
  triton {
    r138_z = tl.arange($(512))
    r138_value = (tl.load($(candidate_vmul_42_ptr) + r138_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_10_ptr) + r138_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_10_ptr) + r138_z, dtype=tl.float32))
    r138_value = r138_value.to(tl.float32)
    r138_value = tl.broadcast_to(r138_value, [$(512)])
    tl.store($(candidate_vaddcmul_10_ptr) + r138_z, r138_value)
  }

def candidate138Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate138.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate138,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate138Execution

def candidate139 : ComputeKernel :=
  let candidate_vto_copy_11_ptr : RegionName := "candidate_vto_copy_11"
  let candidate_vmul_43_ptr : RegionName := "candidate_vmul_43"
  let candidate_vaddcmul_11_ptr : RegionName := "candidate_vaddcmul_11"
  triton {
    r139_z = tl.arange($(512))
    r139_value = (tl.load($(candidate_vmul_43_ptr) + r139_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_11_ptr) + r139_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_11_ptr) + r139_z, dtype=tl.float32))
    r139_value = r139_value.to(tl.float32)
    r139_value = tl.broadcast_to(r139_value, [$(512)])
    tl.store($(candidate_vaddcmul_11_ptr) + r139_z, r139_value)
  }

def candidate139Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate139.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate139,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate139Execution

def candidate140 : ComputeKernel :=
  let candidate_vto_copy_12_ptr : RegionName := "candidate_vto_copy_12"
  let candidate_vmul_44_ptr : RegionName := "candidate_vmul_44"
  let candidate_vaddcmul_12_ptr : RegionName := "candidate_vaddcmul_12"
  triton {
    r140_z = tl.arange($(512))
    r140_value = (tl.load($(candidate_vmul_44_ptr) + r140_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_12_ptr) + r140_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_12_ptr) + r140_z, dtype=tl.float32))
    r140_value = r140_value.to(tl.float32)
    r140_value = tl.broadcast_to(r140_value, [$(512)])
    tl.store($(candidate_vaddcmul_12_ptr) + r140_z, r140_value)
  }

def candidate140Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate140.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate140,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate140Execution

def candidate141 : ComputeKernel :=
  let candidate_vto_copy_13_ptr : RegionName := "candidate_vto_copy_13"
  let candidate_vmul_45_ptr : RegionName := "candidate_vmul_45"
  let candidate_vaddcmul_13_ptr : RegionName := "candidate_vaddcmul_13"
  triton {
    r141_z = tl.arange($(512))
    r141_value = (tl.load($(candidate_vmul_45_ptr) + r141_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_13_ptr) + r141_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_13_ptr) + r141_z, dtype=tl.float32))
    r141_value = r141_value.to(tl.float32)
    r141_value = tl.broadcast_to(r141_value, [$(512)])
    tl.store($(candidate_vaddcmul_13_ptr) + r141_z, r141_value)
  }

def candidate141Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate141.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate141,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate141Execution

def candidate142 : ComputeKernel :=
  let candidate_vto_copy_14_ptr : RegionName := "candidate_vto_copy_14"
  let candidate_vmul_46_ptr : RegionName := "candidate_vmul_46"
  let candidate_vaddcmul_14_ptr : RegionName := "candidate_vaddcmul_14"
  triton {
    r142_z = tl.arange($(512))
    r142_value = (tl.load($(candidate_vmul_46_ptr) + r142_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_14_ptr) + r142_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_14_ptr) + r142_z, dtype=tl.float32))
    r142_value = r142_value.to(tl.float32)
    r142_value = tl.broadcast_to(r142_value, [$(512)])
    tl.store($(candidate_vaddcmul_14_ptr) + r142_z, r142_value)
  }

def candidate142Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate142.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate142,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate142Execution

def candidate143 : ComputeKernel :=
  let candidate_vto_copy_15_ptr : RegionName := "candidate_vto_copy_15"
  let candidate_vmul_47_ptr : RegionName := "candidate_vmul_47"
  let candidate_vaddcmul_15_ptr : RegionName := "candidate_vaddcmul_15"
  triton {
    r143_z = tl.arange($(512))
    r143_value = (tl.load($(candidate_vmul_47_ptr) + r143_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_15_ptr) + r143_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_15_ptr) + r143_z, dtype=tl.float32))
    r143_value = r143_value.to(tl.float32)
    r143_value = tl.broadcast_to(r143_value, [$(512)])
    tl.store($(candidate_vaddcmul_15_ptr) + r143_z, r143_value)
  }

def candidate143Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate143.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate143,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate143Execution

def candidate144 : ComputeKernel :=
  let candidate_vto_copy_16_ptr : RegionName := "candidate_vto_copy_16"
  let candidate_vmul_48_ptr : RegionName := "candidate_vmul_48"
  let candidate_vaddcmul_16_ptr : RegionName := "candidate_vaddcmul_16"
  triton {
    r144_z = tl.arange($(512))
    r144_value = (tl.load($(candidate_vmul_48_ptr) + r144_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_16_ptr) + r144_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_16_ptr) + r144_z, dtype=tl.float32))
    r144_value = r144_value.to(tl.float32)
    r144_value = tl.broadcast_to(r144_value, [$(512)])
    tl.store($(candidate_vaddcmul_16_ptr) + r144_z, r144_value)
  }

def candidate144Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate144.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate144,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate144Execution

def candidate145 : ComputeKernel :=
  let candidate_vto_copy_17_ptr : RegionName := "candidate_vto_copy_17"
  let candidate_vmul_49_ptr : RegionName := "candidate_vmul_49"
  let candidate_vaddcmul_17_ptr : RegionName := "candidate_vaddcmul_17"
  triton {
    r145_z = tl.arange($(512))
    r145_value = (tl.load($(candidate_vmul_49_ptr) + r145_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_17_ptr) + r145_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_17_ptr) + r145_z, dtype=tl.float32))
    r145_value = r145_value.to(tl.float32)
    r145_value = tl.broadcast_to(r145_value, [$(512)])
    tl.store($(candidate_vaddcmul_17_ptr) + r145_z, r145_value)
  }

def candidate145Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate145.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate145,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate145Execution

def candidate146 : ComputeKernel :=
  let candidate_vto_copy_18_ptr : RegionName := "candidate_vto_copy_18"
  let candidate_vmul_50_ptr : RegionName := "candidate_vmul_50"
  let candidate_vaddcmul_18_ptr : RegionName := "candidate_vaddcmul_18"
  triton {
    r146_z = tl.arange($(512))
    r146_value = (tl.load($(candidate_vmul_50_ptr) + r146_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_18_ptr) + r146_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_18_ptr) + r146_z, dtype=tl.float32))
    r146_value = r146_value.to(tl.float32)
    r146_value = tl.broadcast_to(r146_value, [$(512)])
    tl.store($(candidate_vaddcmul_18_ptr) + r146_z, r146_value)
  }

def candidate146Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate146.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate146,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate146Execution

def candidate147 : ComputeKernel :=
  let candidate_vto_copy_19_ptr : RegionName := "candidate_vto_copy_19"
  let candidate_vmul_51_ptr : RegionName := "candidate_vmul_51"
  let candidate_vaddcmul_19_ptr : RegionName := "candidate_vaddcmul_19"
  triton {
    r147_z = tl.arange($(512))
    r147_value = (tl.load($(candidate_vmul_51_ptr) + r147_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_19_ptr) + r147_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_19_ptr) + r147_z, dtype=tl.float32))
    r147_value = r147_value.to(tl.float32)
    r147_value = tl.broadcast_to(r147_value, [$(512)])
    tl.store($(candidate_vaddcmul_19_ptr) + r147_z, r147_value)
  }

def candidate147Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate147.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate147,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate147Execution

def candidate148 : ComputeKernel :=
  let candidate_vto_copy_20_ptr : RegionName := "candidate_vto_copy_20"
  let candidate_vmul_52_ptr : RegionName := "candidate_vmul_52"
  let candidate_vaddcmul_20_ptr : RegionName := "candidate_vaddcmul_20"
  triton {
    r148_z = tl.arange($(512))
    r148_value = (tl.load($(candidate_vmul_52_ptr) + r148_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_20_ptr) + r148_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_20_ptr) + r148_z, dtype=tl.float32))
    r148_value = r148_value.to(tl.float32)
    r148_value = tl.broadcast_to(r148_value, [$(512)])
    tl.store($(candidate_vaddcmul_20_ptr) + r148_z, r148_value)
  }

def candidate148Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate148.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate148,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate148Execution

def candidate149 : ComputeKernel :=
  let candidate_vto_copy_21_ptr : RegionName := "candidate_vto_copy_21"
  let candidate_vmul_53_ptr : RegionName := "candidate_vmul_53"
  let candidate_vaddcmul_21_ptr : RegionName := "candidate_vaddcmul_21"
  triton {
    r149_z = tl.arange($(512))
    r149_value = (tl.load($(candidate_vmul_53_ptr) + r149_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_21_ptr) + r149_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_21_ptr) + r149_z, dtype=tl.float32))
    r149_value = r149_value.to(tl.float32)
    r149_value = tl.broadcast_to(r149_value, [$(512)])
    tl.store($(candidate_vaddcmul_21_ptr) + r149_z, r149_value)
  }

def candidate149Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate149.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate149,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate149Execution

def candidate150 : ComputeKernel :=
  let candidate_vto_copy_22_ptr : RegionName := "candidate_vto_copy_22"
  let candidate_vmul_54_ptr : RegionName := "candidate_vmul_54"
  let candidate_vaddcmul_22_ptr : RegionName := "candidate_vaddcmul_22"
  triton {
    r150_z = tl.arange($(512))
    r150_value = (tl.load($(candidate_vmul_54_ptr) + r150_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_22_ptr) + r150_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_22_ptr) + r150_z, dtype=tl.float32))
    r150_value = r150_value.to(tl.float32)
    r150_value = tl.broadcast_to(r150_value, [$(512)])
    tl.store($(candidate_vaddcmul_22_ptr) + r150_z, r150_value)
  }

def candidate150Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate150.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate150,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate150Execution

def candidate151 : ComputeKernel :=
  let candidate_vto_copy_23_ptr : RegionName := "candidate_vto_copy_23"
  let candidate_vmul_55_ptr : RegionName := "candidate_vmul_55"
  let candidate_vaddcmul_23_ptr : RegionName := "candidate_vaddcmul_23"
  triton {
    r151_z = tl.arange($(512))
    r151_value = (tl.load($(candidate_vmul_55_ptr) + r151_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_23_ptr) + r151_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_23_ptr) + r151_z, dtype=tl.float32))
    r151_value = r151_value.to(tl.float32)
    r151_value = tl.broadcast_to(r151_value, [$(512)])
    tl.store($(candidate_vaddcmul_23_ptr) + r151_z, r151_value)
  }

def candidate151Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate151.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate151,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate151Execution

def candidate152 : ComputeKernel :=
  let candidate_vto_copy_24_ptr : RegionName := "candidate_vto_copy_24"
  let candidate_vmul_56_ptr : RegionName := "candidate_vmul_56"
  let candidate_vaddcmul_24_ptr : RegionName := "candidate_vaddcmul_24"
  triton {
    r152_z = tl.arange($(512))
    r152_value = (tl.load($(candidate_vmul_56_ptr) + r152_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_24_ptr) + r152_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_24_ptr) + r152_z, dtype=tl.float32))
    r152_value = r152_value.to(tl.float32)
    r152_value = tl.broadcast_to(r152_value, [$(512)])
    tl.store($(candidate_vaddcmul_24_ptr) + r152_z, r152_value)
  }

def candidate152Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate152.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate152,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate152Execution

def candidate153 : ComputeKernel :=
  let candidate_vto_copy_25_ptr : RegionName := "candidate_vto_copy_25"
  let candidate_vmul_57_ptr : RegionName := "candidate_vmul_57"
  let candidate_vaddcmul_25_ptr : RegionName := "candidate_vaddcmul_25"
  triton {
    r153_z = tl.arange($(512))
    r153_value = (tl.load($(candidate_vmul_57_ptr) + r153_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_25_ptr) + r153_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_25_ptr) + r153_z, dtype=tl.float32))
    r153_value = r153_value.to(tl.float32)
    r153_value = tl.broadcast_to(r153_value, [$(512)])
    tl.store($(candidate_vaddcmul_25_ptr) + r153_z, r153_value)
  }

def candidate153Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate153.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate153,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate153Execution

def candidate154 : ComputeKernel :=
  let candidate_vto_copy_26_ptr : RegionName := "candidate_vto_copy_26"
  let candidate_vmul_58_ptr : RegionName := "candidate_vmul_58"
  let candidate_vaddcmul_26_ptr : RegionName := "candidate_vaddcmul_26"
  triton {
    r154_z = tl.arange($(512))
    r154_value = (tl.load($(candidate_vmul_58_ptr) + r154_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_26_ptr) + r154_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_26_ptr) + r154_z, dtype=tl.float32))
    r154_value = r154_value.to(tl.float32)
    r154_value = tl.broadcast_to(r154_value, [$(512)])
    tl.store($(candidate_vaddcmul_26_ptr) + r154_z, r154_value)
  }

def candidate154Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate154.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate154,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate154Execution

def candidate155 : ComputeKernel :=
  let candidate_vto_copy_27_ptr : RegionName := "candidate_vto_copy_27"
  let candidate_vmul_59_ptr : RegionName := "candidate_vmul_59"
  let candidate_vaddcmul_27_ptr : RegionName := "candidate_vaddcmul_27"
  triton {
    r155_z = tl.arange($(512))
    r155_value = (tl.load($(candidate_vmul_59_ptr) + r155_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_27_ptr) + r155_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_27_ptr) + r155_z, dtype=tl.float32))
    r155_value = r155_value.to(tl.float32)
    r155_value = tl.broadcast_to(r155_value, [$(512)])
    tl.store($(candidate_vaddcmul_27_ptr) + r155_z, r155_value)
  }

def candidate155Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate155.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate155,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate155Execution

def candidate156 : ComputeKernel :=
  let candidate_vto_copy_28_ptr : RegionName := "candidate_vto_copy_28"
  let candidate_vmul_60_ptr : RegionName := "candidate_vmul_60"
  let candidate_vaddcmul_28_ptr : RegionName := "candidate_vaddcmul_28"
  triton {
    r156_z = tl.arange($(512))
    r156_value = (tl.load($(candidate_vmul_60_ptr) + r156_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_28_ptr) + r156_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_28_ptr) + r156_z, dtype=tl.float32))
    r156_value = r156_value.to(tl.float32)
    r156_value = tl.broadcast_to(r156_value, [$(512)])
    tl.store($(candidate_vaddcmul_28_ptr) + r156_z, r156_value)
  }

def candidate156Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate156.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate156,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate156Execution

def candidate157 : ComputeKernel :=
  let candidate_vto_copy_29_ptr : RegionName := "candidate_vto_copy_29"
  let candidate_vmul_61_ptr : RegionName := "candidate_vmul_61"
  let candidate_vaddcmul_29_ptr : RegionName := "candidate_vaddcmul_29"
  triton {
    r157_z = tl.arange($(512))
    r157_value = (tl.load($(candidate_vmul_61_ptr) + r157_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_29_ptr) + r157_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_29_ptr) + r157_z, dtype=tl.float32))
    r157_value = r157_value.to(tl.float32)
    r157_value = tl.broadcast_to(r157_value, [$(512)])
    tl.store($(candidate_vaddcmul_29_ptr) + r157_z, r157_value)
  }

def candidate157Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate157.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate157,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate157Execution

def candidate158 : ComputeKernel :=
  let candidate_vto_copy_30_ptr : RegionName := "candidate_vto_copy_30"
  let candidate_vmul_62_ptr : RegionName := "candidate_vmul_62"
  let candidate_vaddcmul_30_ptr : RegionName := "candidate_vaddcmul_30"
  triton {
    r158_z = tl.arange($(512))
    r158_value = (tl.load($(candidate_vmul_62_ptr) + r158_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_30_ptr) + r158_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_30_ptr) + r158_z, dtype=tl.float32))
    r158_value = r158_value.to(tl.float32)
    r158_value = tl.broadcast_to(r158_value, [$(512)])
    tl.store($(candidate_vaddcmul_30_ptr) + r158_z, r158_value)
  }

def candidate158Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate158.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate158,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate158Execution

def candidate159 : ComputeKernel :=
  let candidate_vto_copy_31_ptr : RegionName := "candidate_vto_copy_31"
  let candidate_vmul_63_ptr : RegionName := "candidate_vmul_63"
  let candidate_vaddcmul_31_ptr : RegionName := "candidate_vaddcmul_31"
  triton {
    r159_z = tl.arange($(512))
    r159_value = (tl.load($(candidate_vmul_63_ptr) + r159_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(candidate_vto_copy_31_ptr) + r159_z, dtype=tl.float32) * tl.load($(candidate_vto_copy_31_ptr) + r159_z, dtype=tl.float32))
    r159_value = r159_value.to(tl.float32)
    r159_value = tl.broadcast_to(r159_value, [$(512)])
    tl.store($(candidate_vaddcmul_31_ptr) + r159_z, r159_value)
  }

def candidate159Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate159.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate159,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate159Execution

def candidate160 : ComputeKernel :=
  let candidate_vaddcmul_ptr : RegionName := "candidate_vaddcmul"
  let candidate_vsqrt_ptr : RegionName := "candidate_vsqrt"
  triton {
    r160_z = tl.arange($(512))
    r160_value = tl.sqrt(tl.load($(candidate_vaddcmul_ptr) + r160_z, dtype=tl.float32))
    r160_value = r160_value.to(tl.float32)
    r160_value = tl.broadcast_to(r160_value, [$(512)])
    tl.store($(candidate_vsqrt_ptr) + r160_z, r160_value)
  }

def candidate160Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate160.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate160,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate160Execution

def candidate161 : ComputeKernel :=
  let candidate_vaddcmul_1_ptr : RegionName := "candidate_vaddcmul_1"
  let candidate_vsqrt_1_ptr : RegionName := "candidate_vsqrt_1"
  triton {
    r161_z = tl.arange($(512))
    r161_value = tl.sqrt(tl.load($(candidate_vaddcmul_1_ptr) + r161_z, dtype=tl.float32))
    r161_value = r161_value.to(tl.float32)
    r161_value = tl.broadcast_to(r161_value, [$(512)])
    tl.store($(candidate_vsqrt_1_ptr) + r161_z, r161_value)
  }

def candidate161Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate161.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate161,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate161Execution

def candidate162 : ComputeKernel :=
  let candidate_vaddcmul_2_ptr : RegionName := "candidate_vaddcmul_2"
  let candidate_vsqrt_2_ptr : RegionName := "candidate_vsqrt_2"
  triton {
    r162_z = tl.arange($(512))
    r162_value = tl.sqrt(tl.load($(candidate_vaddcmul_2_ptr) + r162_z, dtype=tl.float32))
    r162_value = r162_value.to(tl.float32)
    r162_value = tl.broadcast_to(r162_value, [$(512)])
    tl.store($(candidate_vsqrt_2_ptr) + r162_z, r162_value)
  }

def candidate162Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate162.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate162,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate162Execution

def candidate163 : ComputeKernel :=
  let candidate_vaddcmul_3_ptr : RegionName := "candidate_vaddcmul_3"
  let candidate_vsqrt_3_ptr : RegionName := "candidate_vsqrt_3"
  triton {
    r163_z = tl.arange($(512))
    r163_value = tl.sqrt(tl.load($(candidate_vaddcmul_3_ptr) + r163_z, dtype=tl.float32))
    r163_value = r163_value.to(tl.float32)
    r163_value = tl.broadcast_to(r163_value, [$(512)])
    tl.store($(candidate_vsqrt_3_ptr) + r163_z, r163_value)
  }

def candidate163Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate163.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate163,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate163Execution

def candidate164 : ComputeKernel :=
  let candidate_vaddcmul_4_ptr : RegionName := "candidate_vaddcmul_4"
  let candidate_vsqrt_4_ptr : RegionName := "candidate_vsqrt_4"
  triton {
    r164_z = tl.arange($(512))
    r164_value = tl.sqrt(tl.load($(candidate_vaddcmul_4_ptr) + r164_z, dtype=tl.float32))
    r164_value = r164_value.to(tl.float32)
    r164_value = tl.broadcast_to(r164_value, [$(512)])
    tl.store($(candidate_vsqrt_4_ptr) + r164_z, r164_value)
  }

def candidate164Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate164.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate164,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate164Execution

def candidate165 : ComputeKernel :=
  let candidate_vaddcmul_5_ptr : RegionName := "candidate_vaddcmul_5"
  let candidate_vsqrt_5_ptr : RegionName := "candidate_vsqrt_5"
  triton {
    r165_z = tl.arange($(512))
    r165_value = tl.sqrt(tl.load($(candidate_vaddcmul_5_ptr) + r165_z, dtype=tl.float32))
    r165_value = r165_value.to(tl.float32)
    r165_value = tl.broadcast_to(r165_value, [$(512)])
    tl.store($(candidate_vsqrt_5_ptr) + r165_z, r165_value)
  }

def candidate165Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate165.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate165,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate165Execution

def candidate166 : ComputeKernel :=
  let candidate_vaddcmul_6_ptr : RegionName := "candidate_vaddcmul_6"
  let candidate_vsqrt_6_ptr : RegionName := "candidate_vsqrt_6"
  triton {
    r166_z = tl.arange($(512))
    r166_value = tl.sqrt(tl.load($(candidate_vaddcmul_6_ptr) + r166_z, dtype=tl.float32))
    r166_value = r166_value.to(tl.float32)
    r166_value = tl.broadcast_to(r166_value, [$(512)])
    tl.store($(candidate_vsqrt_6_ptr) + r166_z, r166_value)
  }

def candidate166Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate166.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate166,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate166Execution

def candidate167 : ComputeKernel :=
  let candidate_vaddcmul_7_ptr : RegionName := "candidate_vaddcmul_7"
  let candidate_vsqrt_7_ptr : RegionName := "candidate_vsqrt_7"
  triton {
    r167_z = tl.arange($(512))
    r167_value = tl.sqrt(tl.load($(candidate_vaddcmul_7_ptr) + r167_z, dtype=tl.float32))
    r167_value = r167_value.to(tl.float32)
    r167_value = tl.broadcast_to(r167_value, [$(512)])
    tl.store($(candidate_vsqrt_7_ptr) + r167_z, r167_value)
  }

def candidate167Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate167.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate167,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate167Execution

def candidate168 : ComputeKernel :=
  let candidate_vaddcmul_8_ptr : RegionName := "candidate_vaddcmul_8"
  let candidate_vsqrt_8_ptr : RegionName := "candidate_vsqrt_8"
  triton {
    r168_z = tl.arange($(512))
    r168_value = tl.sqrt(tl.load($(candidate_vaddcmul_8_ptr) + r168_z, dtype=tl.float32))
    r168_value = r168_value.to(tl.float32)
    r168_value = tl.broadcast_to(r168_value, [$(512)])
    tl.store($(candidate_vsqrt_8_ptr) + r168_z, r168_value)
  }

def candidate168Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate168.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate168,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate168Execution

def candidate169 : ComputeKernel :=
  let candidate_vaddcmul_9_ptr : RegionName := "candidate_vaddcmul_9"
  let candidate_vsqrt_9_ptr : RegionName := "candidate_vsqrt_9"
  triton {
    r169_z = tl.arange($(512))
    r169_value = tl.sqrt(tl.load($(candidate_vaddcmul_9_ptr) + r169_z, dtype=tl.float32))
    r169_value = r169_value.to(tl.float32)
    r169_value = tl.broadcast_to(r169_value, [$(512)])
    tl.store($(candidate_vsqrt_9_ptr) + r169_z, r169_value)
  }

def candidate169Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate169.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate169,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate169Execution

def candidate170 : ComputeKernel :=
  let candidate_vaddcmul_10_ptr : RegionName := "candidate_vaddcmul_10"
  let candidate_vsqrt_10_ptr : RegionName := "candidate_vsqrt_10"
  triton {
    r170_z = tl.arange($(512))
    r170_value = tl.sqrt(tl.load($(candidate_vaddcmul_10_ptr) + r170_z, dtype=tl.float32))
    r170_value = r170_value.to(tl.float32)
    r170_value = tl.broadcast_to(r170_value, [$(512)])
    tl.store($(candidate_vsqrt_10_ptr) + r170_z, r170_value)
  }

def candidate170Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate170.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate170,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate170Execution

def candidate171 : ComputeKernel :=
  let candidate_vaddcmul_11_ptr : RegionName := "candidate_vaddcmul_11"
  let candidate_vsqrt_11_ptr : RegionName := "candidate_vsqrt_11"
  triton {
    r171_z = tl.arange($(512))
    r171_value = tl.sqrt(tl.load($(candidate_vaddcmul_11_ptr) + r171_z, dtype=tl.float32))
    r171_value = r171_value.to(tl.float32)
    r171_value = tl.broadcast_to(r171_value, [$(512)])
    tl.store($(candidate_vsqrt_11_ptr) + r171_z, r171_value)
  }

def candidate171Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate171.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate171,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate171Execution

def candidate172 : ComputeKernel :=
  let candidate_vaddcmul_12_ptr : RegionName := "candidate_vaddcmul_12"
  let candidate_vsqrt_12_ptr : RegionName := "candidate_vsqrt_12"
  triton {
    r172_z = tl.arange($(512))
    r172_value = tl.sqrt(tl.load($(candidate_vaddcmul_12_ptr) + r172_z, dtype=tl.float32))
    r172_value = r172_value.to(tl.float32)
    r172_value = tl.broadcast_to(r172_value, [$(512)])
    tl.store($(candidate_vsqrt_12_ptr) + r172_z, r172_value)
  }

def candidate172Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate172.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate172,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate172Execution

def candidate173 : ComputeKernel :=
  let candidate_vaddcmul_13_ptr : RegionName := "candidate_vaddcmul_13"
  let candidate_vsqrt_13_ptr : RegionName := "candidate_vsqrt_13"
  triton {
    r173_z = tl.arange($(512))
    r173_value = tl.sqrt(tl.load($(candidate_vaddcmul_13_ptr) + r173_z, dtype=tl.float32))
    r173_value = r173_value.to(tl.float32)
    r173_value = tl.broadcast_to(r173_value, [$(512)])
    tl.store($(candidate_vsqrt_13_ptr) + r173_z, r173_value)
  }

def candidate173Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate173.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate173,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate173Execution

def candidate174 : ComputeKernel :=
  let candidate_vaddcmul_14_ptr : RegionName := "candidate_vaddcmul_14"
  let candidate_vsqrt_14_ptr : RegionName := "candidate_vsqrt_14"
  triton {
    r174_z = tl.arange($(512))
    r174_value = tl.sqrt(tl.load($(candidate_vaddcmul_14_ptr) + r174_z, dtype=tl.float32))
    r174_value = r174_value.to(tl.float32)
    r174_value = tl.broadcast_to(r174_value, [$(512)])
    tl.store($(candidate_vsqrt_14_ptr) + r174_z, r174_value)
  }

def candidate174Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate174.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate174,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate174Execution

def candidate175 : ComputeKernel :=
  let candidate_vaddcmul_15_ptr : RegionName := "candidate_vaddcmul_15"
  let candidate_vsqrt_15_ptr : RegionName := "candidate_vsqrt_15"
  triton {
    r175_z = tl.arange($(512))
    r175_value = tl.sqrt(tl.load($(candidate_vaddcmul_15_ptr) + r175_z, dtype=tl.float32))
    r175_value = r175_value.to(tl.float32)
    r175_value = tl.broadcast_to(r175_value, [$(512)])
    tl.store($(candidate_vsqrt_15_ptr) + r175_z, r175_value)
  }

def candidate175Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate175.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate175,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate175Execution

def candidate176 : ComputeKernel :=
  let candidate_vaddcmul_16_ptr : RegionName := "candidate_vaddcmul_16"
  let candidate_vsqrt_16_ptr : RegionName := "candidate_vsqrt_16"
  triton {
    r176_z = tl.arange($(512))
    r176_value = tl.sqrt(tl.load($(candidate_vaddcmul_16_ptr) + r176_z, dtype=tl.float32))
    r176_value = r176_value.to(tl.float32)
    r176_value = tl.broadcast_to(r176_value, [$(512)])
    tl.store($(candidate_vsqrt_16_ptr) + r176_z, r176_value)
  }

def candidate176Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate176.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate176,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate176Execution

def candidate177 : ComputeKernel :=
  let candidate_vaddcmul_17_ptr : RegionName := "candidate_vaddcmul_17"
  let candidate_vsqrt_17_ptr : RegionName := "candidate_vsqrt_17"
  triton {
    r177_z = tl.arange($(512))
    r177_value = tl.sqrt(tl.load($(candidate_vaddcmul_17_ptr) + r177_z, dtype=tl.float32))
    r177_value = r177_value.to(tl.float32)
    r177_value = tl.broadcast_to(r177_value, [$(512)])
    tl.store($(candidate_vsqrt_17_ptr) + r177_z, r177_value)
  }

def candidate177Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate177.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate177,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate177Execution

def candidate178 : ComputeKernel :=
  let candidate_vaddcmul_18_ptr : RegionName := "candidate_vaddcmul_18"
  let candidate_vsqrt_18_ptr : RegionName := "candidate_vsqrt_18"
  triton {
    r178_z = tl.arange($(512))
    r178_value = tl.sqrt(tl.load($(candidate_vaddcmul_18_ptr) + r178_z, dtype=tl.float32))
    r178_value = r178_value.to(tl.float32)
    r178_value = tl.broadcast_to(r178_value, [$(512)])
    tl.store($(candidate_vsqrt_18_ptr) + r178_z, r178_value)
  }

def candidate178Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate178.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate178,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate178Execution

def candidate179 : ComputeKernel :=
  let candidate_vaddcmul_19_ptr : RegionName := "candidate_vaddcmul_19"
  let candidate_vsqrt_19_ptr : RegionName := "candidate_vsqrt_19"
  triton {
    r179_z = tl.arange($(512))
    r179_value = tl.sqrt(tl.load($(candidate_vaddcmul_19_ptr) + r179_z, dtype=tl.float32))
    r179_value = r179_value.to(tl.float32)
    r179_value = tl.broadcast_to(r179_value, [$(512)])
    tl.store($(candidate_vsqrt_19_ptr) + r179_z, r179_value)
  }

def candidate179Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate179.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate179,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate179Execution

def candidate180 : ComputeKernel :=
  let candidate_vaddcmul_20_ptr : RegionName := "candidate_vaddcmul_20"
  let candidate_vsqrt_20_ptr : RegionName := "candidate_vsqrt_20"
  triton {
    r180_z = tl.arange($(512))
    r180_value = tl.sqrt(tl.load($(candidate_vaddcmul_20_ptr) + r180_z, dtype=tl.float32))
    r180_value = r180_value.to(tl.float32)
    r180_value = tl.broadcast_to(r180_value, [$(512)])
    tl.store($(candidate_vsqrt_20_ptr) + r180_z, r180_value)
  }

def candidate180Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate180.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate180,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate180Execution

def candidate181 : ComputeKernel :=
  let candidate_vaddcmul_21_ptr : RegionName := "candidate_vaddcmul_21"
  let candidate_vsqrt_21_ptr : RegionName := "candidate_vsqrt_21"
  triton {
    r181_z = tl.arange($(512))
    r181_value = tl.sqrt(tl.load($(candidate_vaddcmul_21_ptr) + r181_z, dtype=tl.float32))
    r181_value = r181_value.to(tl.float32)
    r181_value = tl.broadcast_to(r181_value, [$(512)])
    tl.store($(candidate_vsqrt_21_ptr) + r181_z, r181_value)
  }

def candidate181Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate181.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate181,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate181Execution

def candidate182 : ComputeKernel :=
  let candidate_vaddcmul_22_ptr : RegionName := "candidate_vaddcmul_22"
  let candidate_vsqrt_22_ptr : RegionName := "candidate_vsqrt_22"
  triton {
    r182_z = tl.arange($(512))
    r182_value = tl.sqrt(tl.load($(candidate_vaddcmul_22_ptr) + r182_z, dtype=tl.float32))
    r182_value = r182_value.to(tl.float32)
    r182_value = tl.broadcast_to(r182_value, [$(512)])
    tl.store($(candidate_vsqrt_22_ptr) + r182_z, r182_value)
  }

def candidate182Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate182.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate182,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate182Execution

def candidate183 : ComputeKernel :=
  let candidate_vaddcmul_23_ptr : RegionName := "candidate_vaddcmul_23"
  let candidate_vsqrt_23_ptr : RegionName := "candidate_vsqrt_23"
  triton {
    r183_z = tl.arange($(512))
    r183_value = tl.sqrt(tl.load($(candidate_vaddcmul_23_ptr) + r183_z, dtype=tl.float32))
    r183_value = r183_value.to(tl.float32)
    r183_value = tl.broadcast_to(r183_value, [$(512)])
    tl.store($(candidate_vsqrt_23_ptr) + r183_z, r183_value)
  }

def candidate183Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate183.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate183,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate183Execution

def candidate184 : ComputeKernel :=
  let candidate_vaddcmul_24_ptr : RegionName := "candidate_vaddcmul_24"
  let candidate_vsqrt_24_ptr : RegionName := "candidate_vsqrt_24"
  triton {
    r184_z = tl.arange($(512))
    r184_value = tl.sqrt(tl.load($(candidate_vaddcmul_24_ptr) + r184_z, dtype=tl.float32))
    r184_value = r184_value.to(tl.float32)
    r184_value = tl.broadcast_to(r184_value, [$(512)])
    tl.store($(candidate_vsqrt_24_ptr) + r184_z, r184_value)
  }

def candidate184Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate184.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate184,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate184Execution

def candidate185 : ComputeKernel :=
  let candidate_vaddcmul_25_ptr : RegionName := "candidate_vaddcmul_25"
  let candidate_vsqrt_25_ptr : RegionName := "candidate_vsqrt_25"
  triton {
    r185_z = tl.arange($(512))
    r185_value = tl.sqrt(tl.load($(candidate_vaddcmul_25_ptr) + r185_z, dtype=tl.float32))
    r185_value = r185_value.to(tl.float32)
    r185_value = tl.broadcast_to(r185_value, [$(512)])
    tl.store($(candidate_vsqrt_25_ptr) + r185_z, r185_value)
  }

def candidate185Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate185.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate185,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate185Execution

def candidate186 : ComputeKernel :=
  let candidate_vaddcmul_26_ptr : RegionName := "candidate_vaddcmul_26"
  let candidate_vsqrt_26_ptr : RegionName := "candidate_vsqrt_26"
  triton {
    r186_z = tl.arange($(512))
    r186_value = tl.sqrt(tl.load($(candidate_vaddcmul_26_ptr) + r186_z, dtype=tl.float32))
    r186_value = r186_value.to(tl.float32)
    r186_value = tl.broadcast_to(r186_value, [$(512)])
    tl.store($(candidate_vsqrt_26_ptr) + r186_z, r186_value)
  }

def candidate186Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate186.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate186,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate186Execution

def candidate187 : ComputeKernel :=
  let candidate_vaddcmul_27_ptr : RegionName := "candidate_vaddcmul_27"
  let candidate_vsqrt_27_ptr : RegionName := "candidate_vsqrt_27"
  triton {
    r187_z = tl.arange($(512))
    r187_value = tl.sqrt(tl.load($(candidate_vaddcmul_27_ptr) + r187_z, dtype=tl.float32))
    r187_value = r187_value.to(tl.float32)
    r187_value = tl.broadcast_to(r187_value, [$(512)])
    tl.store($(candidate_vsqrt_27_ptr) + r187_z, r187_value)
  }

def candidate187Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate187.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate187,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate187Execution

def candidate188 : ComputeKernel :=
  let candidate_vaddcmul_28_ptr : RegionName := "candidate_vaddcmul_28"
  let candidate_vsqrt_28_ptr : RegionName := "candidate_vsqrt_28"
  triton {
    r188_z = tl.arange($(512))
    r188_value = tl.sqrt(tl.load($(candidate_vaddcmul_28_ptr) + r188_z, dtype=tl.float32))
    r188_value = r188_value.to(tl.float32)
    r188_value = tl.broadcast_to(r188_value, [$(512)])
    tl.store($(candidate_vsqrt_28_ptr) + r188_z, r188_value)
  }

def candidate188Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate188.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate188,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate188Execution

def candidate189 : ComputeKernel :=
  let candidate_vaddcmul_29_ptr : RegionName := "candidate_vaddcmul_29"
  let candidate_vsqrt_29_ptr : RegionName := "candidate_vsqrt_29"
  triton {
    r189_z = tl.arange($(512))
    r189_value = tl.sqrt(tl.load($(candidate_vaddcmul_29_ptr) + r189_z, dtype=tl.float32))
    r189_value = r189_value.to(tl.float32)
    r189_value = tl.broadcast_to(r189_value, [$(512)])
    tl.store($(candidate_vsqrt_29_ptr) + r189_z, r189_value)
  }

def candidate189Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate189.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate189,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate189Execution

def candidate190 : ComputeKernel :=
  let candidate_vaddcmul_30_ptr : RegionName := "candidate_vaddcmul_30"
  let candidate_vsqrt_30_ptr : RegionName := "candidate_vsqrt_30"
  triton {
    r190_z = tl.arange($(512))
    r190_value = tl.sqrt(tl.load($(candidate_vaddcmul_30_ptr) + r190_z, dtype=tl.float32))
    r190_value = r190_value.to(tl.float32)
    r190_value = tl.broadcast_to(r190_value, [$(512)])
    tl.store($(candidate_vsqrt_30_ptr) + r190_z, r190_value)
  }

def candidate190Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate190.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate190,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate190Execution

def candidate191 : ComputeKernel :=
  let candidate_vaddcmul_31_ptr : RegionName := "candidate_vaddcmul_31"
  let candidate_vsqrt_31_ptr : RegionName := "candidate_vsqrt_31"
  triton {
    r191_z = tl.arange($(512))
    r191_value = tl.sqrt(tl.load($(candidate_vaddcmul_31_ptr) + r191_z, dtype=tl.float32))
    r191_value = r191_value.to(tl.float32)
    r191_value = tl.broadcast_to(r191_value, [$(512)])
    tl.store($(candidate_vsqrt_31_ptr) + r191_z, r191_value)
  }

def candidate191Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate191.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate191,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate191Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
