import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ReadBounds
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages4
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false



theorem original256_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_57")
    (h1 : 512≤bounds "vto_copy_28")
    (hw : 512≤bounds "vaddcmul_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds original256.surfaceBody initial := by
  simp [original256,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original256,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    )
#axiomsClean original256_safe


theorem original257_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vaddcmul_28")
    (hw : 512≤bounds "vsqrt_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds original257.surfaceBody initial := by
  simp [original257,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original257,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original257_safe


theorem original258_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vsqrt_28")
    (hw : 512≤bounds "vdiv_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds original258.surfaceBody initial := by
  simp [original258,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original258,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original258_safe


theorem original259_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vdiv_28")
    (hw : 512≤bounds "vadd_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds original259.surfaceBody initial := by
  simp [original259,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original259,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original259_safe




theorem original260_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_56")
    (h1 : 512≤bounds "vlerp_28")
    (h2 : 512≤bounds "vadd_28")
    (hw : 512≤bounds "vaddcdiv_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds original260.surfaceBody initial := by
  simp [original260,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original260,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    | exact (read_bound_fin512_lt512 i).trans_le h2
    )
#axiomsClean original260_safe


theorem original261_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "input0")
    (hw : 512≤bounds "vto_copy_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds original261.surfaceBody initial := by
  simp [original261,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original261,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_add14848_lt16384 i).trans_le h0
    )
#axiomsClean original261_safe


theorem original262_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "parameter0")
    (hw : 512≤bounds "vmul_58") (initial : State α) :
    Safety.traceSafeList (model M) bounds original262.surfaceBody initial := by
  simp [original262,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original262,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_add14848_lt16384 i).trans_le h0
    )
#axiomsClean original262_safe


theorem original263_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vto_copy_29")
    (hw : 512≤bounds "vlerp_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds original263.surfaceBody initial := by
  simp [original263,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original263,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original263_safe

theorem original264_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (hw : 512≤bounds "vmul_59") (initial : State α) :
    Safety.traceSafeList (model M) bounds original264.surfaceBody initial := by
  simp [original264,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original264,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    )
#axiomsClean original264_safe



theorem original265_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_59")
    (h1 : 512≤bounds "vto_copy_29")
    (hw : 512≤bounds "vaddcmul_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds original265.surfaceBody initial := by
  simp [original265,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original265,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    )
#axiomsClean original265_safe


theorem original266_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vaddcmul_29")
    (hw : 512≤bounds "vsqrt_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds original266.surfaceBody initial := by
  simp [original266,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original266,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original266_safe


theorem original267_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vsqrt_29")
    (hw : 512≤bounds "vdiv_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds original267.surfaceBody initial := by
  simp [original267,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original267,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original267_safe


theorem original268_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vdiv_29")
    (hw : 512≤bounds "vadd_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds original268.surfaceBody initial := by
  simp [original268,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original268,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original268_safe




theorem original269_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_58")
    (h1 : 512≤bounds "vlerp_29")
    (h2 : 512≤bounds "vadd_29")
    (hw : 512≤bounds "vaddcdiv_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds original269.surfaceBody initial := by
  simp [original269,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original269,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    | exact (read_bound_fin512_lt512 i).trans_le h2
    )
#axiomsClean original269_safe


theorem original270_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "input0")
    (hw : 512≤bounds "vto_copy_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds original270.surfaceBody initial := by
  simp [original270,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original270,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_add15360_lt16384 i).trans_le h0
    )
#axiomsClean original270_safe


theorem original271_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "parameter0")
    (hw : 512≤bounds "vmul_60") (initial : State α) :
    Safety.traceSafeList (model M) bounds original271.surfaceBody initial := by
  simp [original271,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original271,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_add15360_lt16384 i).trans_le h0
    )
#axiomsClean original271_safe


theorem original272_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vto_copy_30")
    (hw : 512≤bounds "vlerp_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds original272.surfaceBody initial := by
  simp [original272,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original272,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original272_safe

theorem original273_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (hw : 512≤bounds "vmul_61") (initial : State α) :
    Safety.traceSafeList (model M) bounds original273.surfaceBody initial := by
  simp [original273,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original273,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    )
#axiomsClean original273_safe



theorem original274_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_61")
    (h1 : 512≤bounds "vto_copy_30")
    (hw : 512≤bounds "vaddcmul_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds original274.surfaceBody initial := by
  simp [original274,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original274,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    )
#axiomsClean original274_safe


theorem original275_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vaddcmul_30")
    (hw : 512≤bounds "vsqrt_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds original275.surfaceBody initial := by
  simp [original275,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original275,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original275_safe


theorem original276_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vsqrt_30")
    (hw : 512≤bounds "vdiv_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds original276.surfaceBody initial := by
  simp [original276,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original276,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original276_safe


theorem original277_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vdiv_30")
    (hw : 512≤bounds "vadd_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds original277.surfaceBody initial := by
  simp [original277,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original277,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original277_safe




theorem original278_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_60")
    (h1 : 512≤bounds "vlerp_30")
    (h2 : 512≤bounds "vadd_30")
    (hw : 512≤bounds "vaddcdiv_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds original278.surfaceBody initial := by
  simp [original278,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original278,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    | exact (read_bound_fin512_lt512 i).trans_le h2
    )
#axiomsClean original278_safe


theorem original279_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "input0")
    (hw : 512≤bounds "vto_copy_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds original279.surfaceBody initial := by
  simp [original279,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original279,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_add15872_lt16384 i).trans_le h0
    )
#axiomsClean original279_safe


theorem original280_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "parameter0")
    (hw : 512≤bounds "vmul_62") (initial : State α) :
    Safety.traceSafeList (model M) bounds original280.surfaceBody initial := by
  simp [original280,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original280,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_add15872_lt16384 i).trans_le h0
    )
#axiomsClean original280_safe


theorem original281_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vto_copy_31")
    (hw : 512≤bounds "vlerp_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds original281.surfaceBody initial := by
  simp [original281,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original281,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original281_safe

theorem original282_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (hw : 512≤bounds "vmul_63") (initial : State α) :
    Safety.traceSafeList (model M) bounds original282.surfaceBody initial := by
  simp [original282,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original282,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    )
#axiomsClean original282_safe



theorem original283_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_63")
    (h1 : 512≤bounds "vto_copy_31")
    (hw : 512≤bounds "vaddcmul_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds original283.surfaceBody initial := by
  simp [original283,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original283,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    )
#axiomsClean original283_safe


theorem original284_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vaddcmul_31")
    (hw : 512≤bounds "vsqrt_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds original284.surfaceBody initial := by
  simp [original284,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original284,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original284_safe


theorem original285_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vsqrt_31")
    (hw : 512≤bounds "vdiv_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds original285.surfaceBody initial := by
  simp [original285,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original285,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original285_safe


theorem original286_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vdiv_31")
    (hw : 512≤bounds "vadd_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds original286.surfaceBody initial := by
  simp [original286,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original286,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    )
#axiomsClean original286_safe




theorem original287_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vmul_62")
    (h1 : 512≤bounds "vlerp_31")
    (h2 : 512≤bounds "vadd_31")
    (hw : 512≤bounds "vaddcdiv_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds original287.surfaceBody initial := by
  simp [original287,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original287,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin512_lt512 i).trans_le h0
    | exact (read_bound_fin512_lt512 i).trans_le h1
    | exact (read_bound_fin512_lt512 i).trans_le h2
    )
#axiomsClean original287_safe

































theorem original288_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "vaddcdiv")
    (h1 : 512≤bounds "vaddcdiv_1")
    (h2 : 512≤bounds "vaddcdiv_2")
    (h3 : 512≤bounds "vaddcdiv_3")
    (h4 : 512≤bounds "vaddcdiv_4")
    (h5 : 512≤bounds "vaddcdiv_5")
    (h6 : 512≤bounds "vaddcdiv_6")
    (h7 : 512≤bounds "vaddcdiv_7")
    (h8 : 512≤bounds "vaddcdiv_8")
    (h9 : 512≤bounds "vaddcdiv_9")
    (h10 : 512≤bounds "vaddcdiv_10")
    (h11 : 512≤bounds "vaddcdiv_11")
    (h12 : 512≤bounds "vaddcdiv_12")
    (h13 : 512≤bounds "vaddcdiv_13")
    (h14 : 512≤bounds "vaddcdiv_14")
    (h15 : 512≤bounds "vaddcdiv_15")
    (h16 : 512≤bounds "vaddcdiv_16")
    (h17 : 512≤bounds "vaddcdiv_17")
    (h18 : 512≤bounds "vaddcdiv_18")
    (h19 : 512≤bounds "vaddcdiv_19")
    (h20 : 512≤bounds "vaddcdiv_20")
    (h21 : 512≤bounds "vaddcdiv_21")
    (h22 : 512≤bounds "vaddcdiv_22")
    (h23 : 512≤bounds "vaddcdiv_23")
    (h24 : 512≤bounds "vaddcdiv_24")
    (h25 : 512≤bounds "vaddcdiv_25")
    (h26 : 512≤bounds "vaddcdiv_26")
    (h27 : 512≤bounds "vaddcdiv_27")
    (h28 : 512≤bounds "vaddcdiv_28")
    (h29 : 512≤bounds "vaddcdiv_29")
    (h30 : 512≤bounds "vaddcdiv_30")
    (h31 : 512≤bounds "vaddcdiv_31")
    (hw : 16384≤bounds "vstack") (initial : State α) :
    Safety.traceSafeList (model M) bounds original288.surfaceBody initial := by
  simp [original288,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original288,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h0
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h1
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h2
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h3
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h4
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h5
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h6
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h7
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h8
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h9
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h10
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h11
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h12
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h13
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h14
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h15
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h16
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h17
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h18
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h19
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h20
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h21
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h22
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h23
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h24
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h25
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h26
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h27
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h28
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h29
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h30
    | exact (read_bound_fin16384_mod512_lt512 i).trans_le h31
    )
#axiomsClean original288_safe


theorem original289_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "vstack")
    (hw : 16384≤bounds "out") (initial : State α) :
    Safety.traceSafeList (model M) bounds original289.surfaceBody initial := by
  simp [original289,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,original289,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  repeat' apply And.intro
  all_goals try dsimp only [State.setReg,Option.bind]
  all_goals try simp
  all_goals first | exact True.intro | (intro i; first
    | exact i.isLt.trans_le hw
    | exact (read_bound_fin16384_tile512_lt16384 i).trans_le h0
    )
#axiomsClean original289_safe

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
