import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def candidate64 : ComputeKernel :=
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  let candidate_vlerp_ptr : RegionName := "candidate_vlerp"
  triton {
    r64_z = tl.arange($(512))
    r64_value = (0.0 + (tl.load($(candidate_vto_copy_ptr) + r64_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r64_value = r64_value.to(tl.float32)
    r64_value = tl.broadcast_to(r64_value, [$(512)])
    tl.store($(candidate_vlerp_ptr) + r64_z, r64_value)
  }

def candidate64Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate64.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate64,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate64Execution

def candidate65 : ComputeKernel :=
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  let candidate_vlerp_1_ptr : RegionName := "candidate_vlerp_1"
  triton {
    r65_z = tl.arange($(512))
    r65_value = (0.0 + (tl.load($(candidate_vto_copy_1_ptr) + r65_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r65_value = r65_value.to(tl.float32)
    r65_value = tl.broadcast_to(r65_value, [$(512)])
    tl.store($(candidate_vlerp_1_ptr) + r65_z, r65_value)
  }

def candidate65Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate65.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate65,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate65Execution

def candidate66 : ComputeKernel :=
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  let candidate_vlerp_2_ptr : RegionName := "candidate_vlerp_2"
  triton {
    r66_z = tl.arange($(512))
    r66_value = (0.0 + (tl.load($(candidate_vto_copy_2_ptr) + r66_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r66_value = r66_value.to(tl.float32)
    r66_value = tl.broadcast_to(r66_value, [$(512)])
    tl.store($(candidate_vlerp_2_ptr) + r66_z, r66_value)
  }

def candidate66Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate66.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate66,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate66Execution

def candidate67 : ComputeKernel :=
  let candidate_vto_copy_3_ptr : RegionName := "candidate_vto_copy_3"
  let candidate_vlerp_3_ptr : RegionName := "candidate_vlerp_3"
  triton {
    r67_z = tl.arange($(512))
    r67_value = (0.0 + (tl.load($(candidate_vto_copy_3_ptr) + r67_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r67_value = r67_value.to(tl.float32)
    r67_value = tl.broadcast_to(r67_value, [$(512)])
    tl.store($(candidate_vlerp_3_ptr) + r67_z, r67_value)
  }

def candidate67Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate67.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate67,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate67Execution

def candidate68 : ComputeKernel :=
  let candidate_vto_copy_4_ptr : RegionName := "candidate_vto_copy_4"
  let candidate_vlerp_4_ptr : RegionName := "candidate_vlerp_4"
  triton {
    r68_z = tl.arange($(512))
    r68_value = (0.0 + (tl.load($(candidate_vto_copy_4_ptr) + r68_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r68_value = r68_value.to(tl.float32)
    r68_value = tl.broadcast_to(r68_value, [$(512)])
    tl.store($(candidate_vlerp_4_ptr) + r68_z, r68_value)
  }

def candidate68Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate68.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate68,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate68Execution

def candidate69 : ComputeKernel :=
  let candidate_vto_copy_5_ptr : RegionName := "candidate_vto_copy_5"
  let candidate_vlerp_5_ptr : RegionName := "candidate_vlerp_5"
  triton {
    r69_z = tl.arange($(512))
    r69_value = (0.0 + (tl.load($(candidate_vto_copy_5_ptr) + r69_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r69_value = r69_value.to(tl.float32)
    r69_value = tl.broadcast_to(r69_value, [$(512)])
    tl.store($(candidate_vlerp_5_ptr) + r69_z, r69_value)
  }

def candidate69Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate69.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate69,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate69Execution

def candidate70 : ComputeKernel :=
  let candidate_vto_copy_6_ptr : RegionName := "candidate_vto_copy_6"
  let candidate_vlerp_6_ptr : RegionName := "candidate_vlerp_6"
  triton {
    r70_z = tl.arange($(512))
    r70_value = (0.0 + (tl.load($(candidate_vto_copy_6_ptr) + r70_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r70_value = r70_value.to(tl.float32)
    r70_value = tl.broadcast_to(r70_value, [$(512)])
    tl.store($(candidate_vlerp_6_ptr) + r70_z, r70_value)
  }

def candidate70Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate70.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate70,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate70Execution

def candidate71 : ComputeKernel :=
  let candidate_vto_copy_7_ptr : RegionName := "candidate_vto_copy_7"
  let candidate_vlerp_7_ptr : RegionName := "candidate_vlerp_7"
  triton {
    r71_z = tl.arange($(512))
    r71_value = (0.0 + (tl.load($(candidate_vto_copy_7_ptr) + r71_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r71_value = r71_value.to(tl.float32)
    r71_value = tl.broadcast_to(r71_value, [$(512)])
    tl.store($(candidate_vlerp_7_ptr) + r71_z, r71_value)
  }

def candidate71Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate71.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate71,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate71Execution

def candidate72 : ComputeKernel :=
  let candidate_vto_copy_8_ptr : RegionName := "candidate_vto_copy_8"
  let candidate_vlerp_8_ptr : RegionName := "candidate_vlerp_8"
  triton {
    r72_z = tl.arange($(512))
    r72_value = (0.0 + (tl.load($(candidate_vto_copy_8_ptr) + r72_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r72_value = r72_value.to(tl.float32)
    r72_value = tl.broadcast_to(r72_value, [$(512)])
    tl.store($(candidate_vlerp_8_ptr) + r72_z, r72_value)
  }

def candidate72Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate72.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate72,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate72Execution

def candidate73 : ComputeKernel :=
  let candidate_vto_copy_9_ptr : RegionName := "candidate_vto_copy_9"
  let candidate_vlerp_9_ptr : RegionName := "candidate_vlerp_9"
  triton {
    r73_z = tl.arange($(512))
    r73_value = (0.0 + (tl.load($(candidate_vto_copy_9_ptr) + r73_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r73_value = r73_value.to(tl.float32)
    r73_value = tl.broadcast_to(r73_value, [$(512)])
    tl.store($(candidate_vlerp_9_ptr) + r73_z, r73_value)
  }

def candidate73Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate73.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate73,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate73Execution

def candidate74 : ComputeKernel :=
  let candidate_vto_copy_10_ptr : RegionName := "candidate_vto_copy_10"
  let candidate_vlerp_10_ptr : RegionName := "candidate_vlerp_10"
  triton {
    r74_z = tl.arange($(512))
    r74_value = (0.0 + (tl.load($(candidate_vto_copy_10_ptr) + r74_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r74_value = r74_value.to(tl.float32)
    r74_value = tl.broadcast_to(r74_value, [$(512)])
    tl.store($(candidate_vlerp_10_ptr) + r74_z, r74_value)
  }

def candidate74Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate74.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate74,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate74Execution

def candidate75 : ComputeKernel :=
  let candidate_vto_copy_11_ptr : RegionName := "candidate_vto_copy_11"
  let candidate_vlerp_11_ptr : RegionName := "candidate_vlerp_11"
  triton {
    r75_z = tl.arange($(512))
    r75_value = (0.0 + (tl.load($(candidate_vto_copy_11_ptr) + r75_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r75_value = r75_value.to(tl.float32)
    r75_value = tl.broadcast_to(r75_value, [$(512)])
    tl.store($(candidate_vlerp_11_ptr) + r75_z, r75_value)
  }

def candidate75Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate75.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate75,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate75Execution

def candidate76 : ComputeKernel :=
  let candidate_vto_copy_12_ptr : RegionName := "candidate_vto_copy_12"
  let candidate_vlerp_12_ptr : RegionName := "candidate_vlerp_12"
  triton {
    r76_z = tl.arange($(512))
    r76_value = (0.0 + (tl.load($(candidate_vto_copy_12_ptr) + r76_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r76_value = r76_value.to(tl.float32)
    r76_value = tl.broadcast_to(r76_value, [$(512)])
    tl.store($(candidate_vlerp_12_ptr) + r76_z, r76_value)
  }

def candidate76Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate76.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate76,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate76Execution

def candidate77 : ComputeKernel :=
  let candidate_vto_copy_13_ptr : RegionName := "candidate_vto_copy_13"
  let candidate_vlerp_13_ptr : RegionName := "candidate_vlerp_13"
  triton {
    r77_z = tl.arange($(512))
    r77_value = (0.0 + (tl.load($(candidate_vto_copy_13_ptr) + r77_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r77_value = r77_value.to(tl.float32)
    r77_value = tl.broadcast_to(r77_value, [$(512)])
    tl.store($(candidate_vlerp_13_ptr) + r77_z, r77_value)
  }

def candidate77Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate77.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate77,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate77Execution

def candidate78 : ComputeKernel :=
  let candidate_vto_copy_14_ptr : RegionName := "candidate_vto_copy_14"
  let candidate_vlerp_14_ptr : RegionName := "candidate_vlerp_14"
  triton {
    r78_z = tl.arange($(512))
    r78_value = (0.0 + (tl.load($(candidate_vto_copy_14_ptr) + r78_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r78_value = r78_value.to(tl.float32)
    r78_value = tl.broadcast_to(r78_value, [$(512)])
    tl.store($(candidate_vlerp_14_ptr) + r78_z, r78_value)
  }

def candidate78Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate78.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate78,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate78Execution

def candidate79 : ComputeKernel :=
  let candidate_vto_copy_15_ptr : RegionName := "candidate_vto_copy_15"
  let candidate_vlerp_15_ptr : RegionName := "candidate_vlerp_15"
  triton {
    r79_z = tl.arange($(512))
    r79_value = (0.0 + (tl.load($(candidate_vto_copy_15_ptr) + r79_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r79_value = r79_value.to(tl.float32)
    r79_value = tl.broadcast_to(r79_value, [$(512)])
    tl.store($(candidate_vlerp_15_ptr) + r79_z, r79_value)
  }

def candidate79Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate79.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate79,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate79Execution

def candidate80 : ComputeKernel :=
  let candidate_vto_copy_16_ptr : RegionName := "candidate_vto_copy_16"
  let candidate_vlerp_16_ptr : RegionName := "candidate_vlerp_16"
  triton {
    r80_z = tl.arange($(512))
    r80_value = (0.0 + (tl.load($(candidate_vto_copy_16_ptr) + r80_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r80_value = r80_value.to(tl.float32)
    r80_value = tl.broadcast_to(r80_value, [$(512)])
    tl.store($(candidate_vlerp_16_ptr) + r80_z, r80_value)
  }

def candidate80Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate80.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate80,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate80Execution

def candidate81 : ComputeKernel :=
  let candidate_vto_copy_17_ptr : RegionName := "candidate_vto_copy_17"
  let candidate_vlerp_17_ptr : RegionName := "candidate_vlerp_17"
  triton {
    r81_z = tl.arange($(512))
    r81_value = (0.0 + (tl.load($(candidate_vto_copy_17_ptr) + r81_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r81_value = r81_value.to(tl.float32)
    r81_value = tl.broadcast_to(r81_value, [$(512)])
    tl.store($(candidate_vlerp_17_ptr) + r81_z, r81_value)
  }

def candidate81Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate81.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate81,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate81Execution

def candidate82 : ComputeKernel :=
  let candidate_vto_copy_18_ptr : RegionName := "candidate_vto_copy_18"
  let candidate_vlerp_18_ptr : RegionName := "candidate_vlerp_18"
  triton {
    r82_z = tl.arange($(512))
    r82_value = (0.0 + (tl.load($(candidate_vto_copy_18_ptr) + r82_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r82_value = r82_value.to(tl.float32)
    r82_value = tl.broadcast_to(r82_value, [$(512)])
    tl.store($(candidate_vlerp_18_ptr) + r82_z, r82_value)
  }

def candidate82Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate82.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate82,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate82Execution

def candidate83 : ComputeKernel :=
  let candidate_vto_copy_19_ptr : RegionName := "candidate_vto_copy_19"
  let candidate_vlerp_19_ptr : RegionName := "candidate_vlerp_19"
  triton {
    r83_z = tl.arange($(512))
    r83_value = (0.0 + (tl.load($(candidate_vto_copy_19_ptr) + r83_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r83_value = r83_value.to(tl.float32)
    r83_value = tl.broadcast_to(r83_value, [$(512)])
    tl.store($(candidate_vlerp_19_ptr) + r83_z, r83_value)
  }

def candidate83Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate83.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate83,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate83Execution

def candidate84 : ComputeKernel :=
  let candidate_vto_copy_20_ptr : RegionName := "candidate_vto_copy_20"
  let candidate_vlerp_20_ptr : RegionName := "candidate_vlerp_20"
  triton {
    r84_z = tl.arange($(512))
    r84_value = (0.0 + (tl.load($(candidate_vto_copy_20_ptr) + r84_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r84_value = r84_value.to(tl.float32)
    r84_value = tl.broadcast_to(r84_value, [$(512)])
    tl.store($(candidate_vlerp_20_ptr) + r84_z, r84_value)
  }

def candidate84Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate84.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate84,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate84Execution

def candidate85 : ComputeKernel :=
  let candidate_vto_copy_21_ptr : RegionName := "candidate_vto_copy_21"
  let candidate_vlerp_21_ptr : RegionName := "candidate_vlerp_21"
  triton {
    r85_z = tl.arange($(512))
    r85_value = (0.0 + (tl.load($(candidate_vto_copy_21_ptr) + r85_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r85_value = r85_value.to(tl.float32)
    r85_value = tl.broadcast_to(r85_value, [$(512)])
    tl.store($(candidate_vlerp_21_ptr) + r85_z, r85_value)
  }

def candidate85Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate85.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate85,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate85Execution

def candidate86 : ComputeKernel :=
  let candidate_vto_copy_22_ptr : RegionName := "candidate_vto_copy_22"
  let candidate_vlerp_22_ptr : RegionName := "candidate_vlerp_22"
  triton {
    r86_z = tl.arange($(512))
    r86_value = (0.0 + (tl.load($(candidate_vto_copy_22_ptr) + r86_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r86_value = r86_value.to(tl.float32)
    r86_value = tl.broadcast_to(r86_value, [$(512)])
    tl.store($(candidate_vlerp_22_ptr) + r86_z, r86_value)
  }

def candidate86Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate86.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate86,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate86Execution

def candidate87 : ComputeKernel :=
  let candidate_vto_copy_23_ptr : RegionName := "candidate_vto_copy_23"
  let candidate_vlerp_23_ptr : RegionName := "candidate_vlerp_23"
  triton {
    r87_z = tl.arange($(512))
    r87_value = (0.0 + (tl.load($(candidate_vto_copy_23_ptr) + r87_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r87_value = r87_value.to(tl.float32)
    r87_value = tl.broadcast_to(r87_value, [$(512)])
    tl.store($(candidate_vlerp_23_ptr) + r87_z, r87_value)
  }

def candidate87Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate87.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate87,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate87Execution

def candidate88 : ComputeKernel :=
  let candidate_vto_copy_24_ptr : RegionName := "candidate_vto_copy_24"
  let candidate_vlerp_24_ptr : RegionName := "candidate_vlerp_24"
  triton {
    r88_z = tl.arange($(512))
    r88_value = (0.0 + (tl.load($(candidate_vto_copy_24_ptr) + r88_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r88_value = r88_value.to(tl.float32)
    r88_value = tl.broadcast_to(r88_value, [$(512)])
    tl.store($(candidate_vlerp_24_ptr) + r88_z, r88_value)
  }

def candidate88Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate88.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate88,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate88Execution

def candidate89 : ComputeKernel :=
  let candidate_vto_copy_25_ptr : RegionName := "candidate_vto_copy_25"
  let candidate_vlerp_25_ptr : RegionName := "candidate_vlerp_25"
  triton {
    r89_z = tl.arange($(512))
    r89_value = (0.0 + (tl.load($(candidate_vto_copy_25_ptr) + r89_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r89_value = r89_value.to(tl.float32)
    r89_value = tl.broadcast_to(r89_value, [$(512)])
    tl.store($(candidate_vlerp_25_ptr) + r89_z, r89_value)
  }

def candidate89Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate89.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate89,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate89Execution

def candidate90 : ComputeKernel :=
  let candidate_vto_copy_26_ptr : RegionName := "candidate_vto_copy_26"
  let candidate_vlerp_26_ptr : RegionName := "candidate_vlerp_26"
  triton {
    r90_z = tl.arange($(512))
    r90_value = (0.0 + (tl.load($(candidate_vto_copy_26_ptr) + r90_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r90_value = r90_value.to(tl.float32)
    r90_value = tl.broadcast_to(r90_value, [$(512)])
    tl.store($(candidate_vlerp_26_ptr) + r90_z, r90_value)
  }

def candidate90Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate90.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate90,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate90Execution

def candidate91 : ComputeKernel :=
  let candidate_vto_copy_27_ptr : RegionName := "candidate_vto_copy_27"
  let candidate_vlerp_27_ptr : RegionName := "candidate_vlerp_27"
  triton {
    r91_z = tl.arange($(512))
    r91_value = (0.0 + (tl.load($(candidate_vto_copy_27_ptr) + r91_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r91_value = r91_value.to(tl.float32)
    r91_value = tl.broadcast_to(r91_value, [$(512)])
    tl.store($(candidate_vlerp_27_ptr) + r91_z, r91_value)
  }

def candidate91Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate91.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate91,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate91Execution

def candidate92 : ComputeKernel :=
  let candidate_vto_copy_28_ptr : RegionName := "candidate_vto_copy_28"
  let candidate_vlerp_28_ptr : RegionName := "candidate_vlerp_28"
  triton {
    r92_z = tl.arange($(512))
    r92_value = (0.0 + (tl.load($(candidate_vto_copy_28_ptr) + r92_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r92_value = r92_value.to(tl.float32)
    r92_value = tl.broadcast_to(r92_value, [$(512)])
    tl.store($(candidate_vlerp_28_ptr) + r92_z, r92_value)
  }

def candidate92Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate92.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate92,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate92Execution

def candidate93 : ComputeKernel :=
  let candidate_vto_copy_29_ptr : RegionName := "candidate_vto_copy_29"
  let candidate_vlerp_29_ptr : RegionName := "candidate_vlerp_29"
  triton {
    r93_z = tl.arange($(512))
    r93_value = (0.0 + (tl.load($(candidate_vto_copy_29_ptr) + r93_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r93_value = r93_value.to(tl.float32)
    r93_value = tl.broadcast_to(r93_value, [$(512)])
    tl.store($(candidate_vlerp_29_ptr) + r93_z, r93_value)
  }

def candidate93Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate93.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate93,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate93Execution

def candidate94 : ComputeKernel :=
  let candidate_vto_copy_30_ptr : RegionName := "candidate_vto_copy_30"
  let candidate_vlerp_30_ptr : RegionName := "candidate_vlerp_30"
  triton {
    r94_z = tl.arange($(512))
    r94_value = (0.0 + (tl.load($(candidate_vto_copy_30_ptr) + r94_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r94_value = r94_value.to(tl.float32)
    r94_value = tl.broadcast_to(r94_value, [$(512)])
    tl.store($(candidate_vlerp_30_ptr) + r94_z, r94_value)
  }

def candidate94Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate94.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate94,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate94Execution

def candidate95 : ComputeKernel :=
  let candidate_vto_copy_31_ptr : RegionName := "candidate_vto_copy_31"
  let candidate_vlerp_31_ptr : RegionName := "candidate_vlerp_31"
  triton {
    r95_z = tl.arange($(512))
    r95_value = (0.0 + (tl.load($(candidate_vto_copy_31_ptr) + r95_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r95_value = r95_value.to(tl.float32)
    r95_value = tl.broadcast_to(r95_value, [$(512)])
    tl.store($(candidate_vlerp_31_ptr) + r95_z, r95_value)
  }

def candidate95Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate95.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate95,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate95Execution

def candidate96 : ComputeKernel :=
  let candidate_vmul_32_ptr : RegionName := "candidate_vmul_32"
  triton {
    r96_z = tl.arange($(512))
    r96_value = (0.0 * 0.999)
    r96_value = r96_value.to(tl.float32)
    r96_value = tl.broadcast_to(r96_value, [$(512)])
    tl.store($(candidate_vmul_32_ptr) + r96_z, r96_value)
  }

def candidate96Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate96.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate96,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate96Execution

def candidate97 : ComputeKernel :=
  let candidate_vmul_33_ptr : RegionName := "candidate_vmul_33"
  triton {
    r97_z = tl.arange($(512))
    r97_value = (0.0 * 0.999)
    r97_value = r97_value.to(tl.float32)
    r97_value = tl.broadcast_to(r97_value, [$(512)])
    tl.store($(candidate_vmul_33_ptr) + r97_z, r97_value)
  }

def candidate97Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate97.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate97,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate97Execution

def candidate98 : ComputeKernel :=
  let candidate_vmul_34_ptr : RegionName := "candidate_vmul_34"
  triton {
    r98_z = tl.arange($(512))
    r98_value = (0.0 * 0.999)
    r98_value = r98_value.to(tl.float32)
    r98_value = tl.broadcast_to(r98_value, [$(512)])
    tl.store($(candidate_vmul_34_ptr) + r98_z, r98_value)
  }

def candidate98Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate98.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate98,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate98Execution

def candidate99 : ComputeKernel :=
  let candidate_vmul_35_ptr : RegionName := "candidate_vmul_35"
  triton {
    r99_z = tl.arange($(512))
    r99_value = (0.0 * 0.999)
    r99_value = r99_value.to(tl.float32)
    r99_value = tl.broadcast_to(r99_value, [$(512)])
    tl.store($(candidate_vmul_35_ptr) + r99_z, r99_value)
  }

def candidate99Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate99.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate99,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate99Execution

def candidate100 : ComputeKernel :=
  let candidate_vmul_36_ptr : RegionName := "candidate_vmul_36"
  triton {
    r100_z = tl.arange($(512))
    r100_value = (0.0 * 0.999)
    r100_value = r100_value.to(tl.float32)
    r100_value = tl.broadcast_to(r100_value, [$(512)])
    tl.store($(candidate_vmul_36_ptr) + r100_z, r100_value)
  }

def candidate100Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate100.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate100,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate100Execution

def candidate101 : ComputeKernel :=
  let candidate_vmul_37_ptr : RegionName := "candidate_vmul_37"
  triton {
    r101_z = tl.arange($(512))
    r101_value = (0.0 * 0.999)
    r101_value = r101_value.to(tl.float32)
    r101_value = tl.broadcast_to(r101_value, [$(512)])
    tl.store($(candidate_vmul_37_ptr) + r101_z, r101_value)
  }

def candidate101Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate101.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate101,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate101Execution

def candidate102 : ComputeKernel :=
  let candidate_vmul_38_ptr : RegionName := "candidate_vmul_38"
  triton {
    r102_z = tl.arange($(512))
    r102_value = (0.0 * 0.999)
    r102_value = r102_value.to(tl.float32)
    r102_value = tl.broadcast_to(r102_value, [$(512)])
    tl.store($(candidate_vmul_38_ptr) + r102_z, r102_value)
  }

def candidate102Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate102.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate102,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate102Execution

def candidate103 : ComputeKernel :=
  let candidate_vmul_39_ptr : RegionName := "candidate_vmul_39"
  triton {
    r103_z = tl.arange($(512))
    r103_value = (0.0 * 0.999)
    r103_value = r103_value.to(tl.float32)
    r103_value = tl.broadcast_to(r103_value, [$(512)])
    tl.store($(candidate_vmul_39_ptr) + r103_z, r103_value)
  }

def candidate103Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate103.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate103,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate103Execution

def candidate104 : ComputeKernel :=
  let candidate_vmul_40_ptr : RegionName := "candidate_vmul_40"
  triton {
    r104_z = tl.arange($(512))
    r104_value = (0.0 * 0.999)
    r104_value = r104_value.to(tl.float32)
    r104_value = tl.broadcast_to(r104_value, [$(512)])
    tl.store($(candidate_vmul_40_ptr) + r104_z, r104_value)
  }

def candidate104Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate104.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate104,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate104Execution

def candidate105 : ComputeKernel :=
  let candidate_vmul_41_ptr : RegionName := "candidate_vmul_41"
  triton {
    r105_z = tl.arange($(512))
    r105_value = (0.0 * 0.999)
    r105_value = r105_value.to(tl.float32)
    r105_value = tl.broadcast_to(r105_value, [$(512)])
    tl.store($(candidate_vmul_41_ptr) + r105_z, r105_value)
  }

def candidate105Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate105.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate105,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate105Execution

def candidate106 : ComputeKernel :=
  let candidate_vmul_42_ptr : RegionName := "candidate_vmul_42"
  triton {
    r106_z = tl.arange($(512))
    r106_value = (0.0 * 0.999)
    r106_value = r106_value.to(tl.float32)
    r106_value = tl.broadcast_to(r106_value, [$(512)])
    tl.store($(candidate_vmul_42_ptr) + r106_z, r106_value)
  }

def candidate106Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate106.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate106,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate106Execution

def candidate107 : ComputeKernel :=
  let candidate_vmul_43_ptr : RegionName := "candidate_vmul_43"
  triton {
    r107_z = tl.arange($(512))
    r107_value = (0.0 * 0.999)
    r107_value = r107_value.to(tl.float32)
    r107_value = tl.broadcast_to(r107_value, [$(512)])
    tl.store($(candidate_vmul_43_ptr) + r107_z, r107_value)
  }

def candidate107Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate107.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate107,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate107Execution

def candidate108 : ComputeKernel :=
  let candidate_vmul_44_ptr : RegionName := "candidate_vmul_44"
  triton {
    r108_z = tl.arange($(512))
    r108_value = (0.0 * 0.999)
    r108_value = r108_value.to(tl.float32)
    r108_value = tl.broadcast_to(r108_value, [$(512)])
    tl.store($(candidate_vmul_44_ptr) + r108_z, r108_value)
  }

def candidate108Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate108.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate108,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate108Execution

def candidate109 : ComputeKernel :=
  let candidate_vmul_45_ptr : RegionName := "candidate_vmul_45"
  triton {
    r109_z = tl.arange($(512))
    r109_value = (0.0 * 0.999)
    r109_value = r109_value.to(tl.float32)
    r109_value = tl.broadcast_to(r109_value, [$(512)])
    tl.store($(candidate_vmul_45_ptr) + r109_z, r109_value)
  }

def candidate109Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate109.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate109,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate109Execution

def candidate110 : ComputeKernel :=
  let candidate_vmul_46_ptr : RegionName := "candidate_vmul_46"
  triton {
    r110_z = tl.arange($(512))
    r110_value = (0.0 * 0.999)
    r110_value = r110_value.to(tl.float32)
    r110_value = tl.broadcast_to(r110_value, [$(512)])
    tl.store($(candidate_vmul_46_ptr) + r110_z, r110_value)
  }

def candidate110Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate110.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate110,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate110Execution

def candidate111 : ComputeKernel :=
  let candidate_vmul_47_ptr : RegionName := "candidate_vmul_47"
  triton {
    r111_z = tl.arange($(512))
    r111_value = (0.0 * 0.999)
    r111_value = r111_value.to(tl.float32)
    r111_value = tl.broadcast_to(r111_value, [$(512)])
    tl.store($(candidate_vmul_47_ptr) + r111_z, r111_value)
  }

def candidate111Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate111.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate111,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate111Execution

def candidate112 : ComputeKernel :=
  let candidate_vmul_48_ptr : RegionName := "candidate_vmul_48"
  triton {
    r112_z = tl.arange($(512))
    r112_value = (0.0 * 0.999)
    r112_value = r112_value.to(tl.float32)
    r112_value = tl.broadcast_to(r112_value, [$(512)])
    tl.store($(candidate_vmul_48_ptr) + r112_z, r112_value)
  }

def candidate112Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate112.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate112,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate112Execution

def candidate113 : ComputeKernel :=
  let candidate_vmul_49_ptr : RegionName := "candidate_vmul_49"
  triton {
    r113_z = tl.arange($(512))
    r113_value = (0.0 * 0.999)
    r113_value = r113_value.to(tl.float32)
    r113_value = tl.broadcast_to(r113_value, [$(512)])
    tl.store($(candidate_vmul_49_ptr) + r113_z, r113_value)
  }

def candidate113Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate113.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate113,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate113Execution

def candidate114 : ComputeKernel :=
  let candidate_vmul_50_ptr : RegionName := "candidate_vmul_50"
  triton {
    r114_z = tl.arange($(512))
    r114_value = (0.0 * 0.999)
    r114_value = r114_value.to(tl.float32)
    r114_value = tl.broadcast_to(r114_value, [$(512)])
    tl.store($(candidate_vmul_50_ptr) + r114_z, r114_value)
  }

def candidate114Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate114.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate114,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate114Execution

def candidate115 : ComputeKernel :=
  let candidate_vmul_51_ptr : RegionName := "candidate_vmul_51"
  triton {
    r115_z = tl.arange($(512))
    r115_value = (0.0 * 0.999)
    r115_value = r115_value.to(tl.float32)
    r115_value = tl.broadcast_to(r115_value, [$(512)])
    tl.store($(candidate_vmul_51_ptr) + r115_z, r115_value)
  }

def candidate115Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate115.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate115,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate115Execution

def candidate116 : ComputeKernel :=
  let candidate_vmul_52_ptr : RegionName := "candidate_vmul_52"
  triton {
    r116_z = tl.arange($(512))
    r116_value = (0.0 * 0.999)
    r116_value = r116_value.to(tl.float32)
    r116_value = tl.broadcast_to(r116_value, [$(512)])
    tl.store($(candidate_vmul_52_ptr) + r116_z, r116_value)
  }

def candidate116Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate116.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate116,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate116Execution

def candidate117 : ComputeKernel :=
  let candidate_vmul_53_ptr : RegionName := "candidate_vmul_53"
  triton {
    r117_z = tl.arange($(512))
    r117_value = (0.0 * 0.999)
    r117_value = r117_value.to(tl.float32)
    r117_value = tl.broadcast_to(r117_value, [$(512)])
    tl.store($(candidate_vmul_53_ptr) + r117_z, r117_value)
  }

def candidate117Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate117.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate117,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate117Execution

def candidate118 : ComputeKernel :=
  let candidate_vmul_54_ptr : RegionName := "candidate_vmul_54"
  triton {
    r118_z = tl.arange($(512))
    r118_value = (0.0 * 0.999)
    r118_value = r118_value.to(tl.float32)
    r118_value = tl.broadcast_to(r118_value, [$(512)])
    tl.store($(candidate_vmul_54_ptr) + r118_z, r118_value)
  }

def candidate118Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate118.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate118,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate118Execution

def candidate119 : ComputeKernel :=
  let candidate_vmul_55_ptr : RegionName := "candidate_vmul_55"
  triton {
    r119_z = tl.arange($(512))
    r119_value = (0.0 * 0.999)
    r119_value = r119_value.to(tl.float32)
    r119_value = tl.broadcast_to(r119_value, [$(512)])
    tl.store($(candidate_vmul_55_ptr) + r119_z, r119_value)
  }

def candidate119Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate119.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate119,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate119Execution

def candidate120 : ComputeKernel :=
  let candidate_vmul_56_ptr : RegionName := "candidate_vmul_56"
  triton {
    r120_z = tl.arange($(512))
    r120_value = (0.0 * 0.999)
    r120_value = r120_value.to(tl.float32)
    r120_value = tl.broadcast_to(r120_value, [$(512)])
    tl.store($(candidate_vmul_56_ptr) + r120_z, r120_value)
  }

def candidate120Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate120.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate120,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate120Execution

def candidate121 : ComputeKernel :=
  let candidate_vmul_57_ptr : RegionName := "candidate_vmul_57"
  triton {
    r121_z = tl.arange($(512))
    r121_value = (0.0 * 0.999)
    r121_value = r121_value.to(tl.float32)
    r121_value = tl.broadcast_to(r121_value, [$(512)])
    tl.store($(candidate_vmul_57_ptr) + r121_z, r121_value)
  }

def candidate121Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate121.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate121,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate121Execution

def candidate122 : ComputeKernel :=
  let candidate_vmul_58_ptr : RegionName := "candidate_vmul_58"
  triton {
    r122_z = tl.arange($(512))
    r122_value = (0.0 * 0.999)
    r122_value = r122_value.to(tl.float32)
    r122_value = tl.broadcast_to(r122_value, [$(512)])
    tl.store($(candidate_vmul_58_ptr) + r122_z, r122_value)
  }

def candidate122Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate122.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate122,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate122Execution

def candidate123 : ComputeKernel :=
  let candidate_vmul_59_ptr : RegionName := "candidate_vmul_59"
  triton {
    r123_z = tl.arange($(512))
    r123_value = (0.0 * 0.999)
    r123_value = r123_value.to(tl.float32)
    r123_value = tl.broadcast_to(r123_value, [$(512)])
    tl.store($(candidate_vmul_59_ptr) + r123_z, r123_value)
  }

def candidate123Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate123.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate123,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate123Execution

def candidate124 : ComputeKernel :=
  let candidate_vmul_60_ptr : RegionName := "candidate_vmul_60"
  triton {
    r124_z = tl.arange($(512))
    r124_value = (0.0 * 0.999)
    r124_value = r124_value.to(tl.float32)
    r124_value = tl.broadcast_to(r124_value, [$(512)])
    tl.store($(candidate_vmul_60_ptr) + r124_z, r124_value)
  }

def candidate124Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate124.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate124,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate124Execution

def candidate125 : ComputeKernel :=
  let candidate_vmul_61_ptr : RegionName := "candidate_vmul_61"
  triton {
    r125_z = tl.arange($(512))
    r125_value = (0.0 * 0.999)
    r125_value = r125_value.to(tl.float32)
    r125_value = tl.broadcast_to(r125_value, [$(512)])
    tl.store($(candidate_vmul_61_ptr) + r125_z, r125_value)
  }

def candidate125Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate125.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate125,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate125Execution

def candidate126 : ComputeKernel :=
  let candidate_vmul_62_ptr : RegionName := "candidate_vmul_62"
  triton {
    r126_z = tl.arange($(512))
    r126_value = (0.0 * 0.999)
    r126_value = r126_value.to(tl.float32)
    r126_value = tl.broadcast_to(r126_value, [$(512)])
    tl.store($(candidate_vmul_62_ptr) + r126_z, r126_value)
  }

def candidate126Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate126.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate126,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate126Execution

def candidate127 : ComputeKernel :=
  let candidate_vmul_63_ptr : RegionName := "candidate_vmul_63"
  triton {
    r127_z = tl.arange($(512))
    r127_value = (0.0 * 0.999)
    r127_value = r127_value.to(tl.float32)
    r127_value = tl.broadcast_to(r127_value, [$(512)])
    tl.store($(candidate_vmul_63_ptr) + r127_z, r127_value)
  }

def candidate127Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) candidate127.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate127,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean candidate127Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
