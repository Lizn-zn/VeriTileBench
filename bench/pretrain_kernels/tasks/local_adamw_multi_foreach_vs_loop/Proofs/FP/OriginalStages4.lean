import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def original256 : ComputeKernel :=
  let vto_copy_28_ptr : RegionName := "vto_copy_28"
  let vmul_57_ptr : RegionName := "vmul_57"
  let vaddcmul_28_ptr : RegionName := "vaddcmul_28"
  triton {
    r256_z = tl.arange($(512))
    r256_value = (tl.load($(vmul_57_ptr) + r256_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_28_ptr) + r256_z, dtype=tl.float32) * tl.load($(vto_copy_28_ptr) + r256_z, dtype=tl.float32))
    r256_value = r256_value.to(tl.float32)
    r256_value = tl.broadcast_to(r256_value, [$(512)])
    tl.store($(vaddcmul_28_ptr) + r256_z, r256_value)
  }

def original256Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original256.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original256,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original256Execution

def original257 : ComputeKernel :=
  let vaddcmul_28_ptr : RegionName := "vaddcmul_28"
  let vsqrt_28_ptr : RegionName := "vsqrt_28"
  triton {
    r257_z = tl.arange($(512))
    r257_value = tl.sqrt(tl.load($(vaddcmul_28_ptr) + r257_z, dtype=tl.float32))
    r257_value = r257_value.to(tl.float32)
    r257_value = tl.broadcast_to(r257_value, [$(512)])
    tl.store($(vsqrt_28_ptr) + r257_z, r257_value)
  }

def original257Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original257.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original257,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original257Execution

def original258 : ComputeKernel :=
  let vsqrt_28_ptr : RegionName := "vsqrt_28"
  let vdiv_28_ptr : RegionName := "vdiv_28"
  triton {
    r258_z = tl.arange($(512))
    r258_value = (tl.load($(vsqrt_28_ptr) + r258_z, dtype=tl.float32) / 0.031622776601683805)
    r258_value = r258_value.to(tl.float32)
    r258_value = tl.broadcast_to(r258_value, [$(512)])
    tl.store($(vdiv_28_ptr) + r258_z, r258_value)
  }

def original258Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original258.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original258,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original258Execution

def original259 : ComputeKernel :=
  let vdiv_28_ptr : RegionName := "vdiv_28"
  let vadd_28_ptr : RegionName := "vadd_28"
  triton {
    r259_z = tl.arange($(512))
    r259_value = (tl.load($(vdiv_28_ptr) + r259_z, dtype=tl.float32) + 0.00000001)
    r259_value = r259_value.to(tl.float32)
    r259_value = tl.broadcast_to(r259_value, [$(512)])
    tl.store($(vadd_28_ptr) + r259_z, r259_value)
  }

def original259Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original259.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original259,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original259Execution

def original260 : ComputeKernel :=
  let vmul_56_ptr : RegionName := "vmul_56"
  let vlerp_28_ptr : RegionName := "vlerp_28"
  let vadd_28_ptr : RegionName := "vadd_28"
  let vaddcdiv_28_ptr : RegionName := "vaddcdiv_28"
  triton {
    r260_z = tl.arange($(512))
    r260_value = (tl.load($(vmul_56_ptr) + r260_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_28_ptr) + r260_z, dtype=tl.float32) / tl.load($(vadd_28_ptr) + r260_z, dtype=tl.float32)))
    r260_value = r260_value.to(tl.float32)
    r260_value = tl.broadcast_to(r260_value, [$(512)])
    tl.store($(vaddcdiv_28_ptr) + r260_z, r260_value)
  }

def original260Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original260.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original260,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original260Execution

def original261 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_29_ptr : RegionName := "vto_copy_29"
  triton {
    r261_z = tl.arange($(512))
    r261_value = tl.load($(input0_ptr) + (r261_z + $(14848)), dtype=tl.bfloat16)
    r261_value = r261_value.to(tl.float32)
    r261_value = tl.broadcast_to(r261_value, [$(512)])
    tl.store($(vto_copy_29_ptr) + r261_z, r261_value)
  }

def original261Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original261.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original261,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original261Execution

def original262 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_58_ptr : RegionName := "vmul_58"
  triton {
    r262_z = tl.arange($(512))
    r262_value = (tl.load($(parameter0_ptr) + (r262_z + $(14848)), dtype=tl.float32) * 0.99999)
    r262_value = r262_value.to(tl.float32)
    r262_value = tl.broadcast_to(r262_value, [$(512)])
    tl.store($(vmul_58_ptr) + r262_z, r262_value)
  }

def original262Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original262.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original262,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original262Execution

def original263 : ComputeKernel :=
  let vto_copy_29_ptr : RegionName := "vto_copy_29"
  let vlerp_29_ptr : RegionName := "vlerp_29"
  triton {
    r263_z = tl.arange($(512))
    r263_value = (0.0 + (tl.load($(vto_copy_29_ptr) + r263_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r263_value = r263_value.to(tl.float32)
    r263_value = tl.broadcast_to(r263_value, [$(512)])
    tl.store($(vlerp_29_ptr) + r263_z, r263_value)
  }

def original263Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original263.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original263,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original263Execution

def original264 : ComputeKernel :=
  let vmul_59_ptr : RegionName := "vmul_59"
  triton {
    r264_z = tl.arange($(512))
    r264_value = (0.0 * 0.999)
    r264_value = r264_value.to(tl.float32)
    r264_value = tl.broadcast_to(r264_value, [$(512)])
    tl.store($(vmul_59_ptr) + r264_z, r264_value)
  }

def original264Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original264.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original264,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original264Execution

def original265 : ComputeKernel :=
  let vto_copy_29_ptr : RegionName := "vto_copy_29"
  let vmul_59_ptr : RegionName := "vmul_59"
  let vaddcmul_29_ptr : RegionName := "vaddcmul_29"
  triton {
    r265_z = tl.arange($(512))
    r265_value = (tl.load($(vmul_59_ptr) + r265_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_29_ptr) + r265_z, dtype=tl.float32) * tl.load($(vto_copy_29_ptr) + r265_z, dtype=tl.float32))
    r265_value = r265_value.to(tl.float32)
    r265_value = tl.broadcast_to(r265_value, [$(512)])
    tl.store($(vaddcmul_29_ptr) + r265_z, r265_value)
  }

def original265Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original265.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original265,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original265Execution

def original266 : ComputeKernel :=
  let vaddcmul_29_ptr : RegionName := "vaddcmul_29"
  let vsqrt_29_ptr : RegionName := "vsqrt_29"
  triton {
    r266_z = tl.arange($(512))
    r266_value = tl.sqrt(tl.load($(vaddcmul_29_ptr) + r266_z, dtype=tl.float32))
    r266_value = r266_value.to(tl.float32)
    r266_value = tl.broadcast_to(r266_value, [$(512)])
    tl.store($(vsqrt_29_ptr) + r266_z, r266_value)
  }

def original266Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original266.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original266,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original266Execution

def original267 : ComputeKernel :=
  let vsqrt_29_ptr : RegionName := "vsqrt_29"
  let vdiv_29_ptr : RegionName := "vdiv_29"
  triton {
    r267_z = tl.arange($(512))
    r267_value = (tl.load($(vsqrt_29_ptr) + r267_z, dtype=tl.float32) / 0.031622776601683805)
    r267_value = r267_value.to(tl.float32)
    r267_value = tl.broadcast_to(r267_value, [$(512)])
    tl.store($(vdiv_29_ptr) + r267_z, r267_value)
  }

def original267Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original267.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original267,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original267Execution

def original268 : ComputeKernel :=
  let vdiv_29_ptr : RegionName := "vdiv_29"
  let vadd_29_ptr : RegionName := "vadd_29"
  triton {
    r268_z = tl.arange($(512))
    r268_value = (tl.load($(vdiv_29_ptr) + r268_z, dtype=tl.float32) + 0.00000001)
    r268_value = r268_value.to(tl.float32)
    r268_value = tl.broadcast_to(r268_value, [$(512)])
    tl.store($(vadd_29_ptr) + r268_z, r268_value)
  }

def original268Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original268.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original268,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original268Execution

def original269 : ComputeKernel :=
  let vmul_58_ptr : RegionName := "vmul_58"
  let vlerp_29_ptr : RegionName := "vlerp_29"
  let vadd_29_ptr : RegionName := "vadd_29"
  let vaddcdiv_29_ptr : RegionName := "vaddcdiv_29"
  triton {
    r269_z = tl.arange($(512))
    r269_value = (tl.load($(vmul_58_ptr) + r269_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_29_ptr) + r269_z, dtype=tl.float32) / tl.load($(vadd_29_ptr) + r269_z, dtype=tl.float32)))
    r269_value = r269_value.to(tl.float32)
    r269_value = tl.broadcast_to(r269_value, [$(512)])
    tl.store($(vaddcdiv_29_ptr) + r269_z, r269_value)
  }

def original269Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original269.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original269,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original269Execution

def original270 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_30_ptr : RegionName := "vto_copy_30"
  triton {
    r270_z = tl.arange($(512))
    r270_value = tl.load($(input0_ptr) + (r270_z + $(15360)), dtype=tl.bfloat16)
    r270_value = r270_value.to(tl.float32)
    r270_value = tl.broadcast_to(r270_value, [$(512)])
    tl.store($(vto_copy_30_ptr) + r270_z, r270_value)
  }

def original270Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original270.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original270,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original270Execution

def original271 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_60_ptr : RegionName := "vmul_60"
  triton {
    r271_z = tl.arange($(512))
    r271_value = (tl.load($(parameter0_ptr) + (r271_z + $(15360)), dtype=tl.float32) * 0.99999)
    r271_value = r271_value.to(tl.float32)
    r271_value = tl.broadcast_to(r271_value, [$(512)])
    tl.store($(vmul_60_ptr) + r271_z, r271_value)
  }

def original271Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original271.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original271,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original271Execution

def original272 : ComputeKernel :=
  let vto_copy_30_ptr : RegionName := "vto_copy_30"
  let vlerp_30_ptr : RegionName := "vlerp_30"
  triton {
    r272_z = tl.arange($(512))
    r272_value = (0.0 + (tl.load($(vto_copy_30_ptr) + r272_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r272_value = r272_value.to(tl.float32)
    r272_value = tl.broadcast_to(r272_value, [$(512)])
    tl.store($(vlerp_30_ptr) + r272_z, r272_value)
  }

def original272Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original272.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original272,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original272Execution

def original273 : ComputeKernel :=
  let vmul_61_ptr : RegionName := "vmul_61"
  triton {
    r273_z = tl.arange($(512))
    r273_value = (0.0 * 0.999)
    r273_value = r273_value.to(tl.float32)
    r273_value = tl.broadcast_to(r273_value, [$(512)])
    tl.store($(vmul_61_ptr) + r273_z, r273_value)
  }

def original273Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original273.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original273,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original273Execution

def original274 : ComputeKernel :=
  let vto_copy_30_ptr : RegionName := "vto_copy_30"
  let vmul_61_ptr : RegionName := "vmul_61"
  let vaddcmul_30_ptr : RegionName := "vaddcmul_30"
  triton {
    r274_z = tl.arange($(512))
    r274_value = (tl.load($(vmul_61_ptr) + r274_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_30_ptr) + r274_z, dtype=tl.float32) * tl.load($(vto_copy_30_ptr) + r274_z, dtype=tl.float32))
    r274_value = r274_value.to(tl.float32)
    r274_value = tl.broadcast_to(r274_value, [$(512)])
    tl.store($(vaddcmul_30_ptr) + r274_z, r274_value)
  }

def original274Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original274.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original274,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original274Execution

def original275 : ComputeKernel :=
  let vaddcmul_30_ptr : RegionName := "vaddcmul_30"
  let vsqrt_30_ptr : RegionName := "vsqrt_30"
  triton {
    r275_z = tl.arange($(512))
    r275_value = tl.sqrt(tl.load($(vaddcmul_30_ptr) + r275_z, dtype=tl.float32))
    r275_value = r275_value.to(tl.float32)
    r275_value = tl.broadcast_to(r275_value, [$(512)])
    tl.store($(vsqrt_30_ptr) + r275_z, r275_value)
  }

def original275Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original275.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original275,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original275Execution

def original276 : ComputeKernel :=
  let vsqrt_30_ptr : RegionName := "vsqrt_30"
  let vdiv_30_ptr : RegionName := "vdiv_30"
  triton {
    r276_z = tl.arange($(512))
    r276_value = (tl.load($(vsqrt_30_ptr) + r276_z, dtype=tl.float32) / 0.031622776601683805)
    r276_value = r276_value.to(tl.float32)
    r276_value = tl.broadcast_to(r276_value, [$(512)])
    tl.store($(vdiv_30_ptr) + r276_z, r276_value)
  }

def original276Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original276.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original276,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original276Execution

def original277 : ComputeKernel :=
  let vdiv_30_ptr : RegionName := "vdiv_30"
  let vadd_30_ptr : RegionName := "vadd_30"
  triton {
    r277_z = tl.arange($(512))
    r277_value = (tl.load($(vdiv_30_ptr) + r277_z, dtype=tl.float32) + 0.00000001)
    r277_value = r277_value.to(tl.float32)
    r277_value = tl.broadcast_to(r277_value, [$(512)])
    tl.store($(vadd_30_ptr) + r277_z, r277_value)
  }

def original277Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original277.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original277,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original277Execution

def original278 : ComputeKernel :=
  let vmul_60_ptr : RegionName := "vmul_60"
  let vlerp_30_ptr : RegionName := "vlerp_30"
  let vadd_30_ptr : RegionName := "vadd_30"
  let vaddcdiv_30_ptr : RegionName := "vaddcdiv_30"
  triton {
    r278_z = tl.arange($(512))
    r278_value = (tl.load($(vmul_60_ptr) + r278_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_30_ptr) + r278_z, dtype=tl.float32) / tl.load($(vadd_30_ptr) + r278_z, dtype=tl.float32)))
    r278_value = r278_value.to(tl.float32)
    r278_value = tl.broadcast_to(r278_value, [$(512)])
    tl.store($(vaddcdiv_30_ptr) + r278_z, r278_value)
  }

def original278Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original278.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original278,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original278Execution

def original279 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_31_ptr : RegionName := "vto_copy_31"
  triton {
    r279_z = tl.arange($(512))
    r279_value = tl.load($(input0_ptr) + (r279_z + $(15872)), dtype=tl.bfloat16)
    r279_value = r279_value.to(tl.float32)
    r279_value = tl.broadcast_to(r279_value, [$(512)])
    tl.store($(vto_copy_31_ptr) + r279_z, r279_value)
  }

def original279Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original279.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original279,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original279Execution

def original280 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_62_ptr : RegionName := "vmul_62"
  triton {
    r280_z = tl.arange($(512))
    r280_value = (tl.load($(parameter0_ptr) + (r280_z + $(15872)), dtype=tl.float32) * 0.99999)
    r280_value = r280_value.to(tl.float32)
    r280_value = tl.broadcast_to(r280_value, [$(512)])
    tl.store($(vmul_62_ptr) + r280_z, r280_value)
  }

def original280Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original280.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original280,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original280Execution

def original281 : ComputeKernel :=
  let vto_copy_31_ptr : RegionName := "vto_copy_31"
  let vlerp_31_ptr : RegionName := "vlerp_31"
  triton {
    r281_z = tl.arange($(512))
    r281_value = (0.0 + (tl.load($(vto_copy_31_ptr) + r281_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r281_value = r281_value.to(tl.float32)
    r281_value = tl.broadcast_to(r281_value, [$(512)])
    tl.store($(vlerp_31_ptr) + r281_z, r281_value)
  }

def original281Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original281.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original281,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original281Execution

def original282 : ComputeKernel :=
  let vmul_63_ptr : RegionName := "vmul_63"
  triton {
    r282_z = tl.arange($(512))
    r282_value = (0.0 * 0.999)
    r282_value = r282_value.to(tl.float32)
    r282_value = tl.broadcast_to(r282_value, [$(512)])
    tl.store($(vmul_63_ptr) + r282_z, r282_value)
  }

def original282Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original282.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original282,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original282Execution

def original283 : ComputeKernel :=
  let vto_copy_31_ptr : RegionName := "vto_copy_31"
  let vmul_63_ptr : RegionName := "vmul_63"
  let vaddcmul_31_ptr : RegionName := "vaddcmul_31"
  triton {
    r283_z = tl.arange($(512))
    r283_value = (tl.load($(vmul_63_ptr) + r283_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_31_ptr) + r283_z, dtype=tl.float32) * tl.load($(vto_copy_31_ptr) + r283_z, dtype=tl.float32))
    r283_value = r283_value.to(tl.float32)
    r283_value = tl.broadcast_to(r283_value, [$(512)])
    tl.store($(vaddcmul_31_ptr) + r283_z, r283_value)
  }

def original283Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original283.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original283,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original283Execution

def original284 : ComputeKernel :=
  let vaddcmul_31_ptr : RegionName := "vaddcmul_31"
  let vsqrt_31_ptr : RegionName := "vsqrt_31"
  triton {
    r284_z = tl.arange($(512))
    r284_value = tl.sqrt(tl.load($(vaddcmul_31_ptr) + r284_z, dtype=tl.float32))
    r284_value = r284_value.to(tl.float32)
    r284_value = tl.broadcast_to(r284_value, [$(512)])
    tl.store($(vsqrt_31_ptr) + r284_z, r284_value)
  }

def original284Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original284.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original284,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original284Execution

def original285 : ComputeKernel :=
  let vsqrt_31_ptr : RegionName := "vsqrt_31"
  let vdiv_31_ptr : RegionName := "vdiv_31"
  triton {
    r285_z = tl.arange($(512))
    r285_value = (tl.load($(vsqrt_31_ptr) + r285_z, dtype=tl.float32) / 0.031622776601683805)
    r285_value = r285_value.to(tl.float32)
    r285_value = tl.broadcast_to(r285_value, [$(512)])
    tl.store($(vdiv_31_ptr) + r285_z, r285_value)
  }

def original285Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original285.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original285,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original285Execution

def original286 : ComputeKernel :=
  let vdiv_31_ptr : RegionName := "vdiv_31"
  let vadd_31_ptr : RegionName := "vadd_31"
  triton {
    r286_z = tl.arange($(512))
    r286_value = (tl.load($(vdiv_31_ptr) + r286_z, dtype=tl.float32) + 0.00000001)
    r286_value = r286_value.to(tl.float32)
    r286_value = tl.broadcast_to(r286_value, [$(512)])
    tl.store($(vadd_31_ptr) + r286_z, r286_value)
  }

def original286Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original286.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original286,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original286Execution

def original287 : ComputeKernel :=
  let vmul_62_ptr : RegionName := "vmul_62"
  let vlerp_31_ptr : RegionName := "vlerp_31"
  let vadd_31_ptr : RegionName := "vadd_31"
  let vaddcdiv_31_ptr : RegionName := "vaddcdiv_31"
  triton {
    r287_z = tl.arange($(512))
    r287_value = (tl.load($(vmul_62_ptr) + r287_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_31_ptr) + r287_z, dtype=tl.float32) / tl.load($(vadd_31_ptr) + r287_z, dtype=tl.float32)))
    r287_value = r287_value.to(tl.float32)
    r287_value = tl.broadcast_to(r287_value, [$(512)])
    tl.store($(vaddcdiv_31_ptr) + r287_z, r287_value)
  }

def original287Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original287.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original287,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original287Execution

def original288 : ComputeKernel :=
  let vaddcdiv_ptr : RegionName := "vaddcdiv"
  let vaddcdiv_1_ptr : RegionName := "vaddcdiv_1"
  let vaddcdiv_2_ptr : RegionName := "vaddcdiv_2"
  let vaddcdiv_3_ptr : RegionName := "vaddcdiv_3"
  let vaddcdiv_4_ptr : RegionName := "vaddcdiv_4"
  let vaddcdiv_5_ptr : RegionName := "vaddcdiv_5"
  let vaddcdiv_6_ptr : RegionName := "vaddcdiv_6"
  let vaddcdiv_7_ptr : RegionName := "vaddcdiv_7"
  let vaddcdiv_8_ptr : RegionName := "vaddcdiv_8"
  let vaddcdiv_9_ptr : RegionName := "vaddcdiv_9"
  let vaddcdiv_10_ptr : RegionName := "vaddcdiv_10"
  let vaddcdiv_11_ptr : RegionName := "vaddcdiv_11"
  let vaddcdiv_12_ptr : RegionName := "vaddcdiv_12"
  let vaddcdiv_13_ptr : RegionName := "vaddcdiv_13"
  let vaddcdiv_14_ptr : RegionName := "vaddcdiv_14"
  let vaddcdiv_15_ptr : RegionName := "vaddcdiv_15"
  let vaddcdiv_16_ptr : RegionName := "vaddcdiv_16"
  let vaddcdiv_17_ptr : RegionName := "vaddcdiv_17"
  let vaddcdiv_18_ptr : RegionName := "vaddcdiv_18"
  let vaddcdiv_19_ptr : RegionName := "vaddcdiv_19"
  let vaddcdiv_20_ptr : RegionName := "vaddcdiv_20"
  let vaddcdiv_21_ptr : RegionName := "vaddcdiv_21"
  let vaddcdiv_22_ptr : RegionName := "vaddcdiv_22"
  let vaddcdiv_23_ptr : RegionName := "vaddcdiv_23"
  let vaddcdiv_24_ptr : RegionName := "vaddcdiv_24"
  let vaddcdiv_25_ptr : RegionName := "vaddcdiv_25"
  let vaddcdiv_26_ptr : RegionName := "vaddcdiv_26"
  let vaddcdiv_27_ptr : RegionName := "vaddcdiv_27"
  let vaddcdiv_28_ptr : RegionName := "vaddcdiv_28"
  let vaddcdiv_29_ptr : RegionName := "vaddcdiv_29"
  let vaddcdiv_30_ptr : RegionName := "vaddcdiv_30"
  let vaddcdiv_31_ptr : RegionName := "vaddcdiv_31"
  let vstack_ptr : RegionName := "vstack"
  triton {
    r288_z = tl.arange($(16384))
    r288_value = tl.where(((r288_z / $(512)) % $(32)) < $(1), tl.load($(vaddcdiv_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(2), tl.load($(vaddcdiv_1_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(3), tl.load($(vaddcdiv_2_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(4), tl.load($(vaddcdiv_3_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(5), tl.load($(vaddcdiv_4_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(6), tl.load($(vaddcdiv_5_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(7), tl.load($(vaddcdiv_6_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(8), tl.load($(vaddcdiv_7_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(9), tl.load($(vaddcdiv_8_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(10), tl.load($(vaddcdiv_9_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(11), tl.load($(vaddcdiv_10_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(12), tl.load($(vaddcdiv_11_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(13), tl.load($(vaddcdiv_12_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(14), tl.load($(vaddcdiv_13_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(15), tl.load($(vaddcdiv_14_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(16), tl.load($(vaddcdiv_15_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(17), tl.load($(vaddcdiv_16_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(18), tl.load($(vaddcdiv_17_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(19), tl.load($(vaddcdiv_18_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(20), tl.load($(vaddcdiv_19_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(21), tl.load($(vaddcdiv_20_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(22), tl.load($(vaddcdiv_21_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(23), tl.load($(vaddcdiv_22_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(24), tl.load($(vaddcdiv_23_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(25), tl.load($(vaddcdiv_24_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(26), tl.load($(vaddcdiv_25_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(27), tl.load($(vaddcdiv_26_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(28), tl.load($(vaddcdiv_27_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(29), tl.load($(vaddcdiv_28_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(30), tl.load($(vaddcdiv_29_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.where(((r288_z / $(512)) % $(32)) < $(31), tl.load($(vaddcdiv_30_ptr) + (r288_z % $(512)), dtype=tl.float32), tl.load($(vaddcdiv_31_ptr) + (r288_z % $(512)), dtype=tl.float32))))))))))))))))))))))))))))))))
    r288_value = r288_value.to(tl.float32)
    r288_value = tl.broadcast_to(r288_value, [$(16384)])
    tl.store($(vstack_ptr) + r288_z, r288_value)
  }

def original288Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original288.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original288,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original288Execution

def original289 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vstack_ptr : RegionName := "vstack"
  triton {
    z = tl.arange($(16384))
    value = tl.load($(vstack_ptr) + ((((z / $(512)) % $(32)) * $(512)) + (z % $(512))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(16384)])
    tl.store($(out_ptr) + z, value)
  }

def original289Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original289.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original289,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original289Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
