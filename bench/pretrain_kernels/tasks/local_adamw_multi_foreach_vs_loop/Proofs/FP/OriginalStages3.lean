import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Kernels
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def original192 : ComputeKernel :=
  let vmul_43_ptr : RegionName := "vmul_43"
  triton {
    r192_z = tl.arange($(512))
    r192_value = (0.0 * 0.999)
    r192_value = r192_value.to(tl.float32)
    r192_value = tl.broadcast_to(r192_value, [$(512)])
    tl.store($(vmul_43_ptr) + r192_z, r192_value)
  }

def original192Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original192.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original192,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original192Execution

def original193 : ComputeKernel :=
  let vto_copy_21_ptr : RegionName := "vto_copy_21"
  let vmul_43_ptr : RegionName := "vmul_43"
  let vaddcmul_21_ptr : RegionName := "vaddcmul_21"
  triton {
    r193_z = tl.arange($(512))
    r193_value = (tl.load($(vmul_43_ptr) + r193_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_21_ptr) + r193_z, dtype=tl.float32) * tl.load($(vto_copy_21_ptr) + r193_z, dtype=tl.float32))
    r193_value = r193_value.to(tl.float32)
    r193_value = tl.broadcast_to(r193_value, [$(512)])
    tl.store($(vaddcmul_21_ptr) + r193_z, r193_value)
  }

def original193Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original193.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original193,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original193Execution

def original194 : ComputeKernel :=
  let vaddcmul_21_ptr : RegionName := "vaddcmul_21"
  let vsqrt_21_ptr : RegionName := "vsqrt_21"
  triton {
    r194_z = tl.arange($(512))
    r194_value = tl.sqrt(tl.load($(vaddcmul_21_ptr) + r194_z, dtype=tl.float32))
    r194_value = r194_value.to(tl.float32)
    r194_value = tl.broadcast_to(r194_value, [$(512)])
    tl.store($(vsqrt_21_ptr) + r194_z, r194_value)
  }

def original194Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original194.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original194,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original194Execution

def original195 : ComputeKernel :=
  let vsqrt_21_ptr : RegionName := "vsqrt_21"
  let vdiv_21_ptr : RegionName := "vdiv_21"
  triton {
    r195_z = tl.arange($(512))
    r195_value = (tl.load($(vsqrt_21_ptr) + r195_z, dtype=tl.float32) / 0.031622776601683805)
    r195_value = r195_value.to(tl.float32)
    r195_value = tl.broadcast_to(r195_value, [$(512)])
    tl.store($(vdiv_21_ptr) + r195_z, r195_value)
  }

def original195Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original195.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original195,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original195Execution

def original196 : ComputeKernel :=
  let vdiv_21_ptr : RegionName := "vdiv_21"
  let vadd_21_ptr : RegionName := "vadd_21"
  triton {
    r196_z = tl.arange($(512))
    r196_value = (tl.load($(vdiv_21_ptr) + r196_z, dtype=tl.float32) + 0.00000001)
    r196_value = r196_value.to(tl.float32)
    r196_value = tl.broadcast_to(r196_value, [$(512)])
    tl.store($(vadd_21_ptr) + r196_z, r196_value)
  }

def original196Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original196.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original196,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original196Execution

def original197 : ComputeKernel :=
  let vmul_42_ptr : RegionName := "vmul_42"
  let vlerp_21_ptr : RegionName := "vlerp_21"
  let vadd_21_ptr : RegionName := "vadd_21"
  let vaddcdiv_21_ptr : RegionName := "vaddcdiv_21"
  triton {
    r197_z = tl.arange($(512))
    r197_value = (tl.load($(vmul_42_ptr) + r197_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_21_ptr) + r197_z, dtype=tl.float32) / tl.load($(vadd_21_ptr) + r197_z, dtype=tl.float32)))
    r197_value = r197_value.to(tl.float32)
    r197_value = tl.broadcast_to(r197_value, [$(512)])
    tl.store($(vaddcdiv_21_ptr) + r197_z, r197_value)
  }

def original197Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original197.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original197,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original197Execution

def original198 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_22_ptr : RegionName := "vto_copy_22"
  triton {
    r198_z = tl.arange($(512))
    r198_value = tl.load($(input0_ptr) + (r198_z + $(11264)), dtype=tl.bfloat16)
    r198_value = r198_value.to(tl.float32)
    r198_value = tl.broadcast_to(r198_value, [$(512)])
    tl.store($(vto_copy_22_ptr) + r198_z, r198_value)
  }

def original198Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original198.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original198,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original198Execution

def original199 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_44_ptr : RegionName := "vmul_44"
  triton {
    r199_z = tl.arange($(512))
    r199_value = (tl.load($(parameter0_ptr) + (r199_z + $(11264)), dtype=tl.float32) * 0.99999)
    r199_value = r199_value.to(tl.float32)
    r199_value = tl.broadcast_to(r199_value, [$(512)])
    tl.store($(vmul_44_ptr) + r199_z, r199_value)
  }

def original199Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original199.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original199,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original199Execution

def original200 : ComputeKernel :=
  let vto_copy_22_ptr : RegionName := "vto_copy_22"
  let vlerp_22_ptr : RegionName := "vlerp_22"
  triton {
    r200_z = tl.arange($(512))
    r200_value = (0.0 + (tl.load($(vto_copy_22_ptr) + r200_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r200_value = r200_value.to(tl.float32)
    r200_value = tl.broadcast_to(r200_value, [$(512)])
    tl.store($(vlerp_22_ptr) + r200_z, r200_value)
  }

def original200Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original200.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original200,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original200Execution

def original201 : ComputeKernel :=
  let vmul_45_ptr : RegionName := "vmul_45"
  triton {
    r201_z = tl.arange($(512))
    r201_value = (0.0 * 0.999)
    r201_value = r201_value.to(tl.float32)
    r201_value = tl.broadcast_to(r201_value, [$(512)])
    tl.store($(vmul_45_ptr) + r201_z, r201_value)
  }

def original201Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original201.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original201,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original201Execution

def original202 : ComputeKernel :=
  let vto_copy_22_ptr : RegionName := "vto_copy_22"
  let vmul_45_ptr : RegionName := "vmul_45"
  let vaddcmul_22_ptr : RegionName := "vaddcmul_22"
  triton {
    r202_z = tl.arange($(512))
    r202_value = (tl.load($(vmul_45_ptr) + r202_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_22_ptr) + r202_z, dtype=tl.float32) * tl.load($(vto_copy_22_ptr) + r202_z, dtype=tl.float32))
    r202_value = r202_value.to(tl.float32)
    r202_value = tl.broadcast_to(r202_value, [$(512)])
    tl.store($(vaddcmul_22_ptr) + r202_z, r202_value)
  }

def original202Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original202.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original202,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original202Execution

def original203 : ComputeKernel :=
  let vaddcmul_22_ptr : RegionName := "vaddcmul_22"
  let vsqrt_22_ptr : RegionName := "vsqrt_22"
  triton {
    r203_z = tl.arange($(512))
    r203_value = tl.sqrt(tl.load($(vaddcmul_22_ptr) + r203_z, dtype=tl.float32))
    r203_value = r203_value.to(tl.float32)
    r203_value = tl.broadcast_to(r203_value, [$(512)])
    tl.store($(vsqrt_22_ptr) + r203_z, r203_value)
  }

def original203Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original203.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original203,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original203Execution

def original204 : ComputeKernel :=
  let vsqrt_22_ptr : RegionName := "vsqrt_22"
  let vdiv_22_ptr : RegionName := "vdiv_22"
  triton {
    r204_z = tl.arange($(512))
    r204_value = (tl.load($(vsqrt_22_ptr) + r204_z, dtype=tl.float32) / 0.031622776601683805)
    r204_value = r204_value.to(tl.float32)
    r204_value = tl.broadcast_to(r204_value, [$(512)])
    tl.store($(vdiv_22_ptr) + r204_z, r204_value)
  }

def original204Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original204.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original204,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original204Execution

def original205 : ComputeKernel :=
  let vdiv_22_ptr : RegionName := "vdiv_22"
  let vadd_22_ptr : RegionName := "vadd_22"
  triton {
    r205_z = tl.arange($(512))
    r205_value = (tl.load($(vdiv_22_ptr) + r205_z, dtype=tl.float32) + 0.00000001)
    r205_value = r205_value.to(tl.float32)
    r205_value = tl.broadcast_to(r205_value, [$(512)])
    tl.store($(vadd_22_ptr) + r205_z, r205_value)
  }

def original205Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original205.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original205,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original205Execution

def original206 : ComputeKernel :=
  let vmul_44_ptr : RegionName := "vmul_44"
  let vlerp_22_ptr : RegionName := "vlerp_22"
  let vadd_22_ptr : RegionName := "vadd_22"
  let vaddcdiv_22_ptr : RegionName := "vaddcdiv_22"
  triton {
    r206_z = tl.arange($(512))
    r206_value = (tl.load($(vmul_44_ptr) + r206_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_22_ptr) + r206_z, dtype=tl.float32) / tl.load($(vadd_22_ptr) + r206_z, dtype=tl.float32)))
    r206_value = r206_value.to(tl.float32)
    r206_value = tl.broadcast_to(r206_value, [$(512)])
    tl.store($(vaddcdiv_22_ptr) + r206_z, r206_value)
  }

def original206Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original206.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original206,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original206Execution

def original207 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_23_ptr : RegionName := "vto_copy_23"
  triton {
    r207_z = tl.arange($(512))
    r207_value = tl.load($(input0_ptr) + (r207_z + $(11776)), dtype=tl.bfloat16)
    r207_value = r207_value.to(tl.float32)
    r207_value = tl.broadcast_to(r207_value, [$(512)])
    tl.store($(vto_copy_23_ptr) + r207_z, r207_value)
  }

def original207Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original207.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original207,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original207Execution

def original208 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_46_ptr : RegionName := "vmul_46"
  triton {
    r208_z = tl.arange($(512))
    r208_value = (tl.load($(parameter0_ptr) + (r208_z + $(11776)), dtype=tl.float32) * 0.99999)
    r208_value = r208_value.to(tl.float32)
    r208_value = tl.broadcast_to(r208_value, [$(512)])
    tl.store($(vmul_46_ptr) + r208_z, r208_value)
  }

def original208Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original208.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original208,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original208Execution

def original209 : ComputeKernel :=
  let vto_copy_23_ptr : RegionName := "vto_copy_23"
  let vlerp_23_ptr : RegionName := "vlerp_23"
  triton {
    r209_z = tl.arange($(512))
    r209_value = (0.0 + (tl.load($(vto_copy_23_ptr) + r209_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r209_value = r209_value.to(tl.float32)
    r209_value = tl.broadcast_to(r209_value, [$(512)])
    tl.store($(vlerp_23_ptr) + r209_z, r209_value)
  }

def original209Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original209.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original209,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original209Execution

def original210 : ComputeKernel :=
  let vmul_47_ptr : RegionName := "vmul_47"
  triton {
    r210_z = tl.arange($(512))
    r210_value = (0.0 * 0.999)
    r210_value = r210_value.to(tl.float32)
    r210_value = tl.broadcast_to(r210_value, [$(512)])
    tl.store($(vmul_47_ptr) + r210_z, r210_value)
  }

def original210Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original210.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original210,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original210Execution

def original211 : ComputeKernel :=
  let vto_copy_23_ptr : RegionName := "vto_copy_23"
  let vmul_47_ptr : RegionName := "vmul_47"
  let vaddcmul_23_ptr : RegionName := "vaddcmul_23"
  triton {
    r211_z = tl.arange($(512))
    r211_value = (tl.load($(vmul_47_ptr) + r211_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_23_ptr) + r211_z, dtype=tl.float32) * tl.load($(vto_copy_23_ptr) + r211_z, dtype=tl.float32))
    r211_value = r211_value.to(tl.float32)
    r211_value = tl.broadcast_to(r211_value, [$(512)])
    tl.store($(vaddcmul_23_ptr) + r211_z, r211_value)
  }

def original211Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original211.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original211,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original211Execution

def original212 : ComputeKernel :=
  let vaddcmul_23_ptr : RegionName := "vaddcmul_23"
  let vsqrt_23_ptr : RegionName := "vsqrt_23"
  triton {
    r212_z = tl.arange($(512))
    r212_value = tl.sqrt(tl.load($(vaddcmul_23_ptr) + r212_z, dtype=tl.float32))
    r212_value = r212_value.to(tl.float32)
    r212_value = tl.broadcast_to(r212_value, [$(512)])
    tl.store($(vsqrt_23_ptr) + r212_z, r212_value)
  }

def original212Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original212.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original212,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original212Execution

def original213 : ComputeKernel :=
  let vsqrt_23_ptr : RegionName := "vsqrt_23"
  let vdiv_23_ptr : RegionName := "vdiv_23"
  triton {
    r213_z = tl.arange($(512))
    r213_value = (tl.load($(vsqrt_23_ptr) + r213_z, dtype=tl.float32) / 0.031622776601683805)
    r213_value = r213_value.to(tl.float32)
    r213_value = tl.broadcast_to(r213_value, [$(512)])
    tl.store($(vdiv_23_ptr) + r213_z, r213_value)
  }

def original213Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original213.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original213,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original213Execution

def original214 : ComputeKernel :=
  let vdiv_23_ptr : RegionName := "vdiv_23"
  let vadd_23_ptr : RegionName := "vadd_23"
  triton {
    r214_z = tl.arange($(512))
    r214_value = (tl.load($(vdiv_23_ptr) + r214_z, dtype=tl.float32) + 0.00000001)
    r214_value = r214_value.to(tl.float32)
    r214_value = tl.broadcast_to(r214_value, [$(512)])
    tl.store($(vadd_23_ptr) + r214_z, r214_value)
  }

def original214Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original214.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original214,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original214Execution

def original215 : ComputeKernel :=
  let vmul_46_ptr : RegionName := "vmul_46"
  let vlerp_23_ptr : RegionName := "vlerp_23"
  let vadd_23_ptr : RegionName := "vadd_23"
  let vaddcdiv_23_ptr : RegionName := "vaddcdiv_23"
  triton {
    r215_z = tl.arange($(512))
    r215_value = (tl.load($(vmul_46_ptr) + r215_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_23_ptr) + r215_z, dtype=tl.float32) / tl.load($(vadd_23_ptr) + r215_z, dtype=tl.float32)))
    r215_value = r215_value.to(tl.float32)
    r215_value = tl.broadcast_to(r215_value, [$(512)])
    tl.store($(vaddcdiv_23_ptr) + r215_z, r215_value)
  }

def original215Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original215.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original215,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original215Execution

def original216 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_24_ptr : RegionName := "vto_copy_24"
  triton {
    r216_z = tl.arange($(512))
    r216_value = tl.load($(input0_ptr) + (r216_z + $(12288)), dtype=tl.bfloat16)
    r216_value = r216_value.to(tl.float32)
    r216_value = tl.broadcast_to(r216_value, [$(512)])
    tl.store($(vto_copy_24_ptr) + r216_z, r216_value)
  }

def original216Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original216.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original216,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original216Execution

def original217 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_48_ptr : RegionName := "vmul_48"
  triton {
    r217_z = tl.arange($(512))
    r217_value = (tl.load($(parameter0_ptr) + (r217_z + $(12288)), dtype=tl.float32) * 0.99999)
    r217_value = r217_value.to(tl.float32)
    r217_value = tl.broadcast_to(r217_value, [$(512)])
    tl.store($(vmul_48_ptr) + r217_z, r217_value)
  }

def original217Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original217.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original217,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original217Execution

def original218 : ComputeKernel :=
  let vto_copy_24_ptr : RegionName := "vto_copy_24"
  let vlerp_24_ptr : RegionName := "vlerp_24"
  triton {
    r218_z = tl.arange($(512))
    r218_value = (0.0 + (tl.load($(vto_copy_24_ptr) + r218_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r218_value = r218_value.to(tl.float32)
    r218_value = tl.broadcast_to(r218_value, [$(512)])
    tl.store($(vlerp_24_ptr) + r218_z, r218_value)
  }

def original218Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original218.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original218,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original218Execution

def original219 : ComputeKernel :=
  let vmul_49_ptr : RegionName := "vmul_49"
  triton {
    r219_z = tl.arange($(512))
    r219_value = (0.0 * 0.999)
    r219_value = r219_value.to(tl.float32)
    r219_value = tl.broadcast_to(r219_value, [$(512)])
    tl.store($(vmul_49_ptr) + r219_z, r219_value)
  }

def original219Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original219.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original219,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original219Execution

def original220 : ComputeKernel :=
  let vto_copy_24_ptr : RegionName := "vto_copy_24"
  let vmul_49_ptr : RegionName := "vmul_49"
  let vaddcmul_24_ptr : RegionName := "vaddcmul_24"
  triton {
    r220_z = tl.arange($(512))
    r220_value = (tl.load($(vmul_49_ptr) + r220_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_24_ptr) + r220_z, dtype=tl.float32) * tl.load($(vto_copy_24_ptr) + r220_z, dtype=tl.float32))
    r220_value = r220_value.to(tl.float32)
    r220_value = tl.broadcast_to(r220_value, [$(512)])
    tl.store($(vaddcmul_24_ptr) + r220_z, r220_value)
  }

def original220Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original220.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original220,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original220Execution

def original221 : ComputeKernel :=
  let vaddcmul_24_ptr : RegionName := "vaddcmul_24"
  let vsqrt_24_ptr : RegionName := "vsqrt_24"
  triton {
    r221_z = tl.arange($(512))
    r221_value = tl.sqrt(tl.load($(vaddcmul_24_ptr) + r221_z, dtype=tl.float32))
    r221_value = r221_value.to(tl.float32)
    r221_value = tl.broadcast_to(r221_value, [$(512)])
    tl.store($(vsqrt_24_ptr) + r221_z, r221_value)
  }

def original221Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original221.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original221,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original221Execution

def original222 : ComputeKernel :=
  let vsqrt_24_ptr : RegionName := "vsqrt_24"
  let vdiv_24_ptr : RegionName := "vdiv_24"
  triton {
    r222_z = tl.arange($(512))
    r222_value = (tl.load($(vsqrt_24_ptr) + r222_z, dtype=tl.float32) / 0.031622776601683805)
    r222_value = r222_value.to(tl.float32)
    r222_value = tl.broadcast_to(r222_value, [$(512)])
    tl.store($(vdiv_24_ptr) + r222_z, r222_value)
  }

def original222Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original222.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original222,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original222Execution

def original223 : ComputeKernel :=
  let vdiv_24_ptr : RegionName := "vdiv_24"
  let vadd_24_ptr : RegionName := "vadd_24"
  triton {
    r223_z = tl.arange($(512))
    r223_value = (tl.load($(vdiv_24_ptr) + r223_z, dtype=tl.float32) + 0.00000001)
    r223_value = r223_value.to(tl.float32)
    r223_value = tl.broadcast_to(r223_value, [$(512)])
    tl.store($(vadd_24_ptr) + r223_z, r223_value)
  }

def original223Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original223.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original223,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original223Execution

def original224 : ComputeKernel :=
  let vmul_48_ptr : RegionName := "vmul_48"
  let vlerp_24_ptr : RegionName := "vlerp_24"
  let vadd_24_ptr : RegionName := "vadd_24"
  let vaddcdiv_24_ptr : RegionName := "vaddcdiv_24"
  triton {
    r224_z = tl.arange($(512))
    r224_value = (tl.load($(vmul_48_ptr) + r224_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_24_ptr) + r224_z, dtype=tl.float32) / tl.load($(vadd_24_ptr) + r224_z, dtype=tl.float32)))
    r224_value = r224_value.to(tl.float32)
    r224_value = tl.broadcast_to(r224_value, [$(512)])
    tl.store($(vaddcdiv_24_ptr) + r224_z, r224_value)
  }

def original224Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original224.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original224,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original224Execution

def original225 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_25_ptr : RegionName := "vto_copy_25"
  triton {
    r225_z = tl.arange($(512))
    r225_value = tl.load($(input0_ptr) + (r225_z + $(12800)), dtype=tl.bfloat16)
    r225_value = r225_value.to(tl.float32)
    r225_value = tl.broadcast_to(r225_value, [$(512)])
    tl.store($(vto_copy_25_ptr) + r225_z, r225_value)
  }

def original225Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original225.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original225,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original225Execution

def original226 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_50_ptr : RegionName := "vmul_50"
  triton {
    r226_z = tl.arange($(512))
    r226_value = (tl.load($(parameter0_ptr) + (r226_z + $(12800)), dtype=tl.float32) * 0.99999)
    r226_value = r226_value.to(tl.float32)
    r226_value = tl.broadcast_to(r226_value, [$(512)])
    tl.store($(vmul_50_ptr) + r226_z, r226_value)
  }

def original226Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original226.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original226,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original226Execution

def original227 : ComputeKernel :=
  let vto_copy_25_ptr : RegionName := "vto_copy_25"
  let vlerp_25_ptr : RegionName := "vlerp_25"
  triton {
    r227_z = tl.arange($(512))
    r227_value = (0.0 + (tl.load($(vto_copy_25_ptr) + r227_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r227_value = r227_value.to(tl.float32)
    r227_value = tl.broadcast_to(r227_value, [$(512)])
    tl.store($(vlerp_25_ptr) + r227_z, r227_value)
  }

def original227Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original227.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original227,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original227Execution

def original228 : ComputeKernel :=
  let vmul_51_ptr : RegionName := "vmul_51"
  triton {
    r228_z = tl.arange($(512))
    r228_value = (0.0 * 0.999)
    r228_value = r228_value.to(tl.float32)
    r228_value = tl.broadcast_to(r228_value, [$(512)])
    tl.store($(vmul_51_ptr) + r228_z, r228_value)
  }

def original228Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original228.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original228,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original228Execution

def original229 : ComputeKernel :=
  let vto_copy_25_ptr : RegionName := "vto_copy_25"
  let vmul_51_ptr : RegionName := "vmul_51"
  let vaddcmul_25_ptr : RegionName := "vaddcmul_25"
  triton {
    r229_z = tl.arange($(512))
    r229_value = (tl.load($(vmul_51_ptr) + r229_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_25_ptr) + r229_z, dtype=tl.float32) * tl.load($(vto_copy_25_ptr) + r229_z, dtype=tl.float32))
    r229_value = r229_value.to(tl.float32)
    r229_value = tl.broadcast_to(r229_value, [$(512)])
    tl.store($(vaddcmul_25_ptr) + r229_z, r229_value)
  }

def original229Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original229.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original229,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original229Execution

def original230 : ComputeKernel :=
  let vaddcmul_25_ptr : RegionName := "vaddcmul_25"
  let vsqrt_25_ptr : RegionName := "vsqrt_25"
  triton {
    r230_z = tl.arange($(512))
    r230_value = tl.sqrt(tl.load($(vaddcmul_25_ptr) + r230_z, dtype=tl.float32))
    r230_value = r230_value.to(tl.float32)
    r230_value = tl.broadcast_to(r230_value, [$(512)])
    tl.store($(vsqrt_25_ptr) + r230_z, r230_value)
  }

def original230Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original230.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original230,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original230Execution

def original231 : ComputeKernel :=
  let vsqrt_25_ptr : RegionName := "vsqrt_25"
  let vdiv_25_ptr : RegionName := "vdiv_25"
  triton {
    r231_z = tl.arange($(512))
    r231_value = (tl.load($(vsqrt_25_ptr) + r231_z, dtype=tl.float32) / 0.031622776601683805)
    r231_value = r231_value.to(tl.float32)
    r231_value = tl.broadcast_to(r231_value, [$(512)])
    tl.store($(vdiv_25_ptr) + r231_z, r231_value)
  }

def original231Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original231.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original231,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original231Execution

def original232 : ComputeKernel :=
  let vdiv_25_ptr : RegionName := "vdiv_25"
  let vadd_25_ptr : RegionName := "vadd_25"
  triton {
    r232_z = tl.arange($(512))
    r232_value = (tl.load($(vdiv_25_ptr) + r232_z, dtype=tl.float32) + 0.00000001)
    r232_value = r232_value.to(tl.float32)
    r232_value = tl.broadcast_to(r232_value, [$(512)])
    tl.store($(vadd_25_ptr) + r232_z, r232_value)
  }

def original232Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original232.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original232,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original232Execution

def original233 : ComputeKernel :=
  let vmul_50_ptr : RegionName := "vmul_50"
  let vlerp_25_ptr : RegionName := "vlerp_25"
  let vadd_25_ptr : RegionName := "vadd_25"
  let vaddcdiv_25_ptr : RegionName := "vaddcdiv_25"
  triton {
    r233_z = tl.arange($(512))
    r233_value = (tl.load($(vmul_50_ptr) + r233_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_25_ptr) + r233_z, dtype=tl.float32) / tl.load($(vadd_25_ptr) + r233_z, dtype=tl.float32)))
    r233_value = r233_value.to(tl.float32)
    r233_value = tl.broadcast_to(r233_value, [$(512)])
    tl.store($(vaddcdiv_25_ptr) + r233_z, r233_value)
  }

def original233Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original233.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original233,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original233Execution

def original234 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_26_ptr : RegionName := "vto_copy_26"
  triton {
    r234_z = tl.arange($(512))
    r234_value = tl.load($(input0_ptr) + (r234_z + $(13312)), dtype=tl.bfloat16)
    r234_value = r234_value.to(tl.float32)
    r234_value = tl.broadcast_to(r234_value, [$(512)])
    tl.store($(vto_copy_26_ptr) + r234_z, r234_value)
  }

def original234Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original234.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original234,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original234Execution

def original235 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_52_ptr : RegionName := "vmul_52"
  triton {
    r235_z = tl.arange($(512))
    r235_value = (tl.load($(parameter0_ptr) + (r235_z + $(13312)), dtype=tl.float32) * 0.99999)
    r235_value = r235_value.to(tl.float32)
    r235_value = tl.broadcast_to(r235_value, [$(512)])
    tl.store($(vmul_52_ptr) + r235_z, r235_value)
  }

def original235Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original235.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original235,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original235Execution

def original236 : ComputeKernel :=
  let vto_copy_26_ptr : RegionName := "vto_copy_26"
  let vlerp_26_ptr : RegionName := "vlerp_26"
  triton {
    r236_z = tl.arange($(512))
    r236_value = (0.0 + (tl.load($(vto_copy_26_ptr) + r236_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r236_value = r236_value.to(tl.float32)
    r236_value = tl.broadcast_to(r236_value, [$(512)])
    tl.store($(vlerp_26_ptr) + r236_z, r236_value)
  }

def original236Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original236.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original236,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original236Execution

def original237 : ComputeKernel :=
  let vmul_53_ptr : RegionName := "vmul_53"
  triton {
    r237_z = tl.arange($(512))
    r237_value = (0.0 * 0.999)
    r237_value = r237_value.to(tl.float32)
    r237_value = tl.broadcast_to(r237_value, [$(512)])
    tl.store($(vmul_53_ptr) + r237_z, r237_value)
  }

def original237Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original237.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original237,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original237Execution

def original238 : ComputeKernel :=
  let vto_copy_26_ptr : RegionName := "vto_copy_26"
  let vmul_53_ptr : RegionName := "vmul_53"
  let vaddcmul_26_ptr : RegionName := "vaddcmul_26"
  triton {
    r238_z = tl.arange($(512))
    r238_value = (tl.load($(vmul_53_ptr) + r238_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_26_ptr) + r238_z, dtype=tl.float32) * tl.load($(vto_copy_26_ptr) + r238_z, dtype=tl.float32))
    r238_value = r238_value.to(tl.float32)
    r238_value = tl.broadcast_to(r238_value, [$(512)])
    tl.store($(vaddcmul_26_ptr) + r238_z, r238_value)
  }

def original238Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original238.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original238,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original238Execution

def original239 : ComputeKernel :=
  let vaddcmul_26_ptr : RegionName := "vaddcmul_26"
  let vsqrt_26_ptr : RegionName := "vsqrt_26"
  triton {
    r239_z = tl.arange($(512))
    r239_value = tl.sqrt(tl.load($(vaddcmul_26_ptr) + r239_z, dtype=tl.float32))
    r239_value = r239_value.to(tl.float32)
    r239_value = tl.broadcast_to(r239_value, [$(512)])
    tl.store($(vsqrt_26_ptr) + r239_z, r239_value)
  }

def original239Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original239.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original239,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original239Execution

def original240 : ComputeKernel :=
  let vsqrt_26_ptr : RegionName := "vsqrt_26"
  let vdiv_26_ptr : RegionName := "vdiv_26"
  triton {
    r240_z = tl.arange($(512))
    r240_value = (tl.load($(vsqrt_26_ptr) + r240_z, dtype=tl.float32) / 0.031622776601683805)
    r240_value = r240_value.to(tl.float32)
    r240_value = tl.broadcast_to(r240_value, [$(512)])
    tl.store($(vdiv_26_ptr) + r240_z, r240_value)
  }

def original240Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original240.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original240,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original240Execution

def original241 : ComputeKernel :=
  let vdiv_26_ptr : RegionName := "vdiv_26"
  let vadd_26_ptr : RegionName := "vadd_26"
  triton {
    r241_z = tl.arange($(512))
    r241_value = (tl.load($(vdiv_26_ptr) + r241_z, dtype=tl.float32) + 0.00000001)
    r241_value = r241_value.to(tl.float32)
    r241_value = tl.broadcast_to(r241_value, [$(512)])
    tl.store($(vadd_26_ptr) + r241_z, r241_value)
  }

def original241Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original241.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original241,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original241Execution

def original242 : ComputeKernel :=
  let vmul_52_ptr : RegionName := "vmul_52"
  let vlerp_26_ptr : RegionName := "vlerp_26"
  let vadd_26_ptr : RegionName := "vadd_26"
  let vaddcdiv_26_ptr : RegionName := "vaddcdiv_26"
  triton {
    r242_z = tl.arange($(512))
    r242_value = (tl.load($(vmul_52_ptr) + r242_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_26_ptr) + r242_z, dtype=tl.float32) / tl.load($(vadd_26_ptr) + r242_z, dtype=tl.float32)))
    r242_value = r242_value.to(tl.float32)
    r242_value = tl.broadcast_to(r242_value, [$(512)])
    tl.store($(vaddcdiv_26_ptr) + r242_z, r242_value)
  }

def original242Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original242.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original242,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original242Execution

def original243 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_27_ptr : RegionName := "vto_copy_27"
  triton {
    r243_z = tl.arange($(512))
    r243_value = tl.load($(input0_ptr) + (r243_z + $(13824)), dtype=tl.bfloat16)
    r243_value = r243_value.to(tl.float32)
    r243_value = tl.broadcast_to(r243_value, [$(512)])
    tl.store($(vto_copy_27_ptr) + r243_z, r243_value)
  }

def original243Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original243.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original243,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original243Execution

def original244 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_54_ptr : RegionName := "vmul_54"
  triton {
    r244_z = tl.arange($(512))
    r244_value = (tl.load($(parameter0_ptr) + (r244_z + $(13824)), dtype=tl.float32) * 0.99999)
    r244_value = r244_value.to(tl.float32)
    r244_value = tl.broadcast_to(r244_value, [$(512)])
    tl.store($(vmul_54_ptr) + r244_z, r244_value)
  }

def original244Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original244.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original244,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original244Execution

def original245 : ComputeKernel :=
  let vto_copy_27_ptr : RegionName := "vto_copy_27"
  let vlerp_27_ptr : RegionName := "vlerp_27"
  triton {
    r245_z = tl.arange($(512))
    r245_value = (0.0 + (tl.load($(vto_copy_27_ptr) + r245_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r245_value = r245_value.to(tl.float32)
    r245_value = tl.broadcast_to(r245_value, [$(512)])
    tl.store($(vlerp_27_ptr) + r245_z, r245_value)
  }

def original245Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original245.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original245,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original245Execution

def original246 : ComputeKernel :=
  let vmul_55_ptr : RegionName := "vmul_55"
  triton {
    r246_z = tl.arange($(512))
    r246_value = (0.0 * 0.999)
    r246_value = r246_value.to(tl.float32)
    r246_value = tl.broadcast_to(r246_value, [$(512)])
    tl.store($(vmul_55_ptr) + r246_z, r246_value)
  }

def original246Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original246.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original246,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original246Execution

def original247 : ComputeKernel :=
  let vto_copy_27_ptr : RegionName := "vto_copy_27"
  let vmul_55_ptr : RegionName := "vmul_55"
  let vaddcmul_27_ptr : RegionName := "vaddcmul_27"
  triton {
    r247_z = tl.arange($(512))
    r247_value = (tl.load($(vmul_55_ptr) + r247_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_27_ptr) + r247_z, dtype=tl.float32) * tl.load($(vto_copy_27_ptr) + r247_z, dtype=tl.float32))
    r247_value = r247_value.to(tl.float32)
    r247_value = tl.broadcast_to(r247_value, [$(512)])
    tl.store($(vaddcmul_27_ptr) + r247_z, r247_value)
  }

def original247Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original247.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original247,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original247Execution

def original248 : ComputeKernel :=
  let vaddcmul_27_ptr : RegionName := "vaddcmul_27"
  let vsqrt_27_ptr : RegionName := "vsqrt_27"
  triton {
    r248_z = tl.arange($(512))
    r248_value = tl.sqrt(tl.load($(vaddcmul_27_ptr) + r248_z, dtype=tl.float32))
    r248_value = r248_value.to(tl.float32)
    r248_value = tl.broadcast_to(r248_value, [$(512)])
    tl.store($(vsqrt_27_ptr) + r248_z, r248_value)
  }

def original248Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original248.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original248,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original248Execution

def original249 : ComputeKernel :=
  let vsqrt_27_ptr : RegionName := "vsqrt_27"
  let vdiv_27_ptr : RegionName := "vdiv_27"
  triton {
    r249_z = tl.arange($(512))
    r249_value = (tl.load($(vsqrt_27_ptr) + r249_z, dtype=tl.float32) / 0.031622776601683805)
    r249_value = r249_value.to(tl.float32)
    r249_value = tl.broadcast_to(r249_value, [$(512)])
    tl.store($(vdiv_27_ptr) + r249_z, r249_value)
  }

def original249Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original249.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original249,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original249Execution

def original250 : ComputeKernel :=
  let vdiv_27_ptr : RegionName := "vdiv_27"
  let vadd_27_ptr : RegionName := "vadd_27"
  triton {
    r250_z = tl.arange($(512))
    r250_value = (tl.load($(vdiv_27_ptr) + r250_z, dtype=tl.float32) + 0.00000001)
    r250_value = r250_value.to(tl.float32)
    r250_value = tl.broadcast_to(r250_value, [$(512)])
    tl.store($(vadd_27_ptr) + r250_z, r250_value)
  }

def original250Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original250.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original250,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original250Execution

def original251 : ComputeKernel :=
  let vmul_54_ptr : RegionName := "vmul_54"
  let vlerp_27_ptr : RegionName := "vlerp_27"
  let vadd_27_ptr : RegionName := "vadd_27"
  let vaddcdiv_27_ptr : RegionName := "vaddcdiv_27"
  triton {
    r251_z = tl.arange($(512))
    r251_value = (tl.load($(vmul_54_ptr) + r251_z, dtype=tl.float32) + -0.010000000000000002 * (tl.load($(vlerp_27_ptr) + r251_z, dtype=tl.float32) / tl.load($(vadd_27_ptr) + r251_z, dtype=tl.float32)))
    r251_value = r251_value.to(tl.float32)
    r251_value = tl.broadcast_to(r251_value, [$(512)])
    tl.store($(vaddcdiv_27_ptr) + r251_z, r251_value)
  }

def original251Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original251.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original251,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original251Execution

def original252 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_28_ptr : RegionName := "vto_copy_28"
  triton {
    r252_z = tl.arange($(512))
    r252_value = tl.load($(input0_ptr) + (r252_z + $(14336)), dtype=tl.bfloat16)
    r252_value = r252_value.to(tl.float32)
    r252_value = tl.broadcast_to(r252_value, [$(512)])
    tl.store($(vto_copy_28_ptr) + r252_z, r252_value)
  }

def original252Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original252.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original252,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original252Execution

def original253 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_56_ptr : RegionName := "vmul_56"
  triton {
    r253_z = tl.arange($(512))
    r253_value = (tl.load($(parameter0_ptr) + (r253_z + $(14336)), dtype=tl.float32) * 0.99999)
    r253_value = r253_value.to(tl.float32)
    r253_value = tl.broadcast_to(r253_value, [$(512)])
    tl.store($(vmul_56_ptr) + r253_z, r253_value)
  }

def original253Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original253.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original253,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original253Execution

def original254 : ComputeKernel :=
  let vto_copy_28_ptr : RegionName := "vto_copy_28"
  let vlerp_28_ptr : RegionName := "vlerp_28"
  triton {
    r254_z = tl.arange($(512))
    r254_value = (0.0 + (tl.load($(vto_copy_28_ptr) + r254_z, dtype=tl.float32) - 0.0) * 0.09999999999999998)
    r254_value = r254_value.to(tl.float32)
    r254_value = tl.broadcast_to(r254_value, [$(512)])
    tl.store($(vlerp_28_ptr) + r254_z, r254_value)
  }

def original254Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original254.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original254,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original254Execution

def original255 : ComputeKernel :=
  let vmul_57_ptr : RegionName := "vmul_57"
  triton {
    r255_z = tl.arange($(512))
    r255_value = (0.0 * 0.999)
    r255_value = r255_value.to(tl.float32)
    r255_value = tl.broadcast_to(r255_value, [$(512)])
    tl.store($(vmul_57_ptr) + r255_z, r255_value)
  }

def original255Execution {α : Type} [Inhabited α] (M : Algebra α) (initial : State α) :
    {final : State α // run (model M) original255.surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original255,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  rfl
#axiomsClean original255Execution

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
