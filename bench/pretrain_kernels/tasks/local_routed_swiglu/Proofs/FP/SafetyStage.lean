import bench.pretrain_kernels.tasks.local_routed_swiglu.Proofs.FP.ExecutionStage

namespace VeriTile.Triton.FP.RoutedSwiGLU
open VeriTile Triton FP.Structural FP.PointwiseScratch
open VeriTile.Triton.FP.RotaryPair (Carrier)
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

theorem original_safe (M : Algebra Carrier) (n : Nat) (bounded : n ≤ 163840) (bounds : RegionName → Nat)
    (hx : 327680 ≤ bounds "input0") (hw : 256 ≤ bounds "input1")
    (h0 : 163840 ≤ bounds "vto_copy")
    (h1 : 163840 ≤ bounds "vsilu")
    (h2 : 163840 ≤ bounds "vto_copy_1")
    (h3 : 163840 ≤ bounds "vmul")
    (h4 : 163840 ≤ bounds "vto_copy_2")
    (h5 : 163840 ≤ bounds "vmul_1")
    (hy : 163840 ≤ bounds "out") (initial : State Carrier) :
    Safety.traceSafeList M bounds (originalSource n).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  simp only [Safety.safeOp.eq_def,true_and,and_true]
  try simp [Safety.addressSafe,Safety.maskActive,evalOp_unfold,State.setReg,numeric,bop,
    natLt,numericLt,integralMod,Option.bind,Broadcast.leftIndex,Broadcast.rightIndex]
  repeat' apply And.intro
  · intro i
    change ((((i.val / 640) % 256) * 1280) + (i.val % 640)) < bounds "input0"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "vto_copy"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "vto_copy"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "vsilu"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 1280) + (i.val % 640) + 640) < bounds "input0"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "vto_copy_1"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "vsilu"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "vto_copy_1"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "vmul"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "vmul"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "vto_copy_2"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "vto_copy_2"
    have hi := i.isLt
    omega
  · intro i
    change ((i.val / 640) % 256) < bounds "input1"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "vmul_1"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "vmul_1"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "out"
    have hi := i.isLt
    omega

theorem candidate_safe (M : Algebra Carrier) (n : Nat) (bounded : n ≤ 163840) (bounds : RegionName → Nat)
    (hx : 327680 ≤ bounds "input0") (hw : 256 ≤ bounds "input1")
    (h0 : 163840 ≤ bounds "vsilu")
    (h1 : 163840 ≤ bounds "vmul")
    (h2 : 163840 ≤ bounds "vmul_1")
    (h3 : 163840 ≤ bounds "candidate_vsilu")
    (h4 : 163840 ≤ bounds "candidate_vmul")
    (h5 : 163840 ≤ bounds "candidate_vmul_1")
    (hy : 163840 ≤ bounds "out") (initial : State Carrier) :
    Safety.traceSafeList M bounds (candidateSource n).surfaceBody initial := by
  simp [candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod]
  simp only [Safety.safeOp.eq_def,true_and,and_true]
  try simp [Safety.addressSafe,Safety.maskActive,evalOp_unfold,State.setReg,numeric,bop,
    natLt,numericLt,integralMod,Option.bind,Broadcast.leftIndex,Broadcast.rightIndex]
  repeat' apply And.intro
  · intro i
    change ((((i.val / 640) % 256) * 1280) + (i.val % 640)) < bounds "input0"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "candidate_vsilu"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "candidate_vsilu"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 1280) + (i.val % 640) + 640) < bounds "input0"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "candidate_vmul"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "candidate_vmul"
    have hi := i.isLt
    omega
  · intro i
    change ((i.val / 640) % 256) < bounds "input1"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "candidate_vmul_1"
    have hi := i.isLt
    omega
  · intro i
    change ((((i.val / 640) % 256) * 640) + (i.val % 640)) < bounds "candidate_vmul_1"
    have hi := i.isLt
    omega
  · intro i
    change i.val < bounds "out"
    have hi := i.isLt
    omega


#axiomsClean original_safe
#axiomsClean candidate_safe
end
end VeriTile.Triton.FP.RoutedSwiGLU
