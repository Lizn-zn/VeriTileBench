import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ReadBounds
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages4
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false




theorem candidate256_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul")
    (h1 : 512≤bounds "candidate_vlerp")
    (h2 : 512≤bounds "candidate_vadd")
    (hw : 512≤bounds "candidate_vaddcdiv") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate256.surfaceBody initial := by
  simp [candidate256,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate256,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate256_safe




theorem candidate257_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_1")
    (h1 : 512≤bounds "candidate_vlerp_1")
    (h2 : 512≤bounds "candidate_vadd_1")
    (hw : 512≤bounds "candidate_vaddcdiv_1") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate257.surfaceBody initial := by
  simp [candidate257,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate257,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate257_safe




theorem candidate258_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_2")
    (h1 : 512≤bounds "candidate_vlerp_2")
    (h2 : 512≤bounds "candidate_vadd_2")
    (hw : 512≤bounds "candidate_vaddcdiv_2") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate258.surfaceBody initial := by
  simp [candidate258,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate258,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate258_safe




theorem candidate259_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_3")
    (h1 : 512≤bounds "candidate_vlerp_3")
    (h2 : 512≤bounds "candidate_vadd_3")
    (hw : 512≤bounds "candidate_vaddcdiv_3") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate259.surfaceBody initial := by
  simp [candidate259,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate259,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate259_safe




theorem candidate260_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_4")
    (h1 : 512≤bounds "candidate_vlerp_4")
    (h2 : 512≤bounds "candidate_vadd_4")
    (hw : 512≤bounds "candidate_vaddcdiv_4") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate260.surfaceBody initial := by
  simp [candidate260,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate260,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate260_safe




theorem candidate261_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_5")
    (h1 : 512≤bounds "candidate_vlerp_5")
    (h2 : 512≤bounds "candidate_vadd_5")
    (hw : 512≤bounds "candidate_vaddcdiv_5") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate261.surfaceBody initial := by
  simp [candidate261,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate261,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate261_safe




theorem candidate262_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_6")
    (h1 : 512≤bounds "candidate_vlerp_6")
    (h2 : 512≤bounds "candidate_vadd_6")
    (hw : 512≤bounds "candidate_vaddcdiv_6") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate262.surfaceBody initial := by
  simp [candidate262,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate262,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate262_safe




theorem candidate263_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_7")
    (h1 : 512≤bounds "candidate_vlerp_7")
    (h2 : 512≤bounds "candidate_vadd_7")
    (hw : 512≤bounds "candidate_vaddcdiv_7") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate263.surfaceBody initial := by
  simp [candidate263,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate263,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate263_safe




theorem candidate264_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_8")
    (h1 : 512≤bounds "candidate_vlerp_8")
    (h2 : 512≤bounds "candidate_vadd_8")
    (hw : 512≤bounds "candidate_vaddcdiv_8") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate264.surfaceBody initial := by
  simp [candidate264,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate264,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate264_safe




theorem candidate265_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_9")
    (h1 : 512≤bounds "candidate_vlerp_9")
    (h2 : 512≤bounds "candidate_vadd_9")
    (hw : 512≤bounds "candidate_vaddcdiv_9") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate265.surfaceBody initial := by
  simp [candidate265,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate265,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate265_safe




theorem candidate266_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_10")
    (h1 : 512≤bounds "candidate_vlerp_10")
    (h2 : 512≤bounds "candidate_vadd_10")
    (hw : 512≤bounds "candidate_vaddcdiv_10") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate266.surfaceBody initial := by
  simp [candidate266,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate266,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate266_safe




theorem candidate267_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_11")
    (h1 : 512≤bounds "candidate_vlerp_11")
    (h2 : 512≤bounds "candidate_vadd_11")
    (hw : 512≤bounds "candidate_vaddcdiv_11") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate267.surfaceBody initial := by
  simp [candidate267,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate267,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate267_safe




theorem candidate268_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_12")
    (h1 : 512≤bounds "candidate_vlerp_12")
    (h2 : 512≤bounds "candidate_vadd_12")
    (hw : 512≤bounds "candidate_vaddcdiv_12") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate268.surfaceBody initial := by
  simp [candidate268,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate268,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate268_safe




theorem candidate269_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_13")
    (h1 : 512≤bounds "candidate_vlerp_13")
    (h2 : 512≤bounds "candidate_vadd_13")
    (hw : 512≤bounds "candidate_vaddcdiv_13") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate269.surfaceBody initial := by
  simp [candidate269,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate269,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate269_safe




theorem candidate270_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_14")
    (h1 : 512≤bounds "candidate_vlerp_14")
    (h2 : 512≤bounds "candidate_vadd_14")
    (hw : 512≤bounds "candidate_vaddcdiv_14") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate270.surfaceBody initial := by
  simp [candidate270,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate270,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate270_safe




theorem candidate271_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_15")
    (h1 : 512≤bounds "candidate_vlerp_15")
    (h2 : 512≤bounds "candidate_vadd_15")
    (hw : 512≤bounds "candidate_vaddcdiv_15") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate271.surfaceBody initial := by
  simp [candidate271,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate271,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate271_safe




theorem candidate272_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_16")
    (h1 : 512≤bounds "candidate_vlerp_16")
    (h2 : 512≤bounds "candidate_vadd_16")
    (hw : 512≤bounds "candidate_vaddcdiv_16") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate272.surfaceBody initial := by
  simp [candidate272,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate272,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate272_safe




theorem candidate273_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_17")
    (h1 : 512≤bounds "candidate_vlerp_17")
    (h2 : 512≤bounds "candidate_vadd_17")
    (hw : 512≤bounds "candidate_vaddcdiv_17") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate273.surfaceBody initial := by
  simp [candidate273,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate273,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate273_safe




theorem candidate274_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_18")
    (h1 : 512≤bounds "candidate_vlerp_18")
    (h2 : 512≤bounds "candidate_vadd_18")
    (hw : 512≤bounds "candidate_vaddcdiv_18") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate274.surfaceBody initial := by
  simp [candidate274,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate274,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate274_safe




theorem candidate275_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_19")
    (h1 : 512≤bounds "candidate_vlerp_19")
    (h2 : 512≤bounds "candidate_vadd_19")
    (hw : 512≤bounds "candidate_vaddcdiv_19") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate275.surfaceBody initial := by
  simp [candidate275,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate275,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate275_safe




theorem candidate276_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_20")
    (h1 : 512≤bounds "candidate_vlerp_20")
    (h2 : 512≤bounds "candidate_vadd_20")
    (hw : 512≤bounds "candidate_vaddcdiv_20") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate276.surfaceBody initial := by
  simp [candidate276,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate276,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate276_safe




theorem candidate277_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_21")
    (h1 : 512≤bounds "candidate_vlerp_21")
    (h2 : 512≤bounds "candidate_vadd_21")
    (hw : 512≤bounds "candidate_vaddcdiv_21") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate277.surfaceBody initial := by
  simp [candidate277,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate277,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate277_safe




theorem candidate278_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_22")
    (h1 : 512≤bounds "candidate_vlerp_22")
    (h2 : 512≤bounds "candidate_vadd_22")
    (hw : 512≤bounds "candidate_vaddcdiv_22") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate278.surfaceBody initial := by
  simp [candidate278,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate278,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate278_safe




theorem candidate279_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_23")
    (h1 : 512≤bounds "candidate_vlerp_23")
    (h2 : 512≤bounds "candidate_vadd_23")
    (hw : 512≤bounds "candidate_vaddcdiv_23") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate279.surfaceBody initial := by
  simp [candidate279,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate279,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate279_safe




theorem candidate280_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_24")
    (h1 : 512≤bounds "candidate_vlerp_24")
    (h2 : 512≤bounds "candidate_vadd_24")
    (hw : 512≤bounds "candidate_vaddcdiv_24") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate280.surfaceBody initial := by
  simp [candidate280,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate280,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate280_safe




theorem candidate281_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_25")
    (h1 : 512≤bounds "candidate_vlerp_25")
    (h2 : 512≤bounds "candidate_vadd_25")
    (hw : 512≤bounds "candidate_vaddcdiv_25") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate281.surfaceBody initial := by
  simp [candidate281,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate281,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate281_safe




theorem candidate282_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_26")
    (h1 : 512≤bounds "candidate_vlerp_26")
    (h2 : 512≤bounds "candidate_vadd_26")
    (hw : 512≤bounds "candidate_vaddcdiv_26") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate282.surfaceBody initial := by
  simp [candidate282,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate282,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate282_safe




theorem candidate283_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_27")
    (h1 : 512≤bounds "candidate_vlerp_27")
    (h2 : 512≤bounds "candidate_vadd_27")
    (hw : 512≤bounds "candidate_vaddcdiv_27") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate283.surfaceBody initial := by
  simp [candidate283,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate283,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate283_safe




theorem candidate284_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_28")
    (h1 : 512≤bounds "candidate_vlerp_28")
    (h2 : 512≤bounds "candidate_vadd_28")
    (hw : 512≤bounds "candidate_vaddcdiv_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate284.surfaceBody initial := by
  simp [candidate284,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate284,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate284_safe




theorem candidate285_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_29")
    (h1 : 512≤bounds "candidate_vlerp_29")
    (h2 : 512≤bounds "candidate_vadd_29")
    (hw : 512≤bounds "candidate_vaddcdiv_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate285.surfaceBody initial := by
  simp [candidate285,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate285,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate285_safe




theorem candidate286_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_30")
    (h1 : 512≤bounds "candidate_vlerp_30")
    (h2 : 512≤bounds "candidate_vadd_30")
    (hw : 512≤bounds "candidate_vaddcdiv_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate286.surfaceBody initial := by
  simp [candidate286,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate286,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate286_safe




theorem candidate287_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vmul_31")
    (h1 : 512≤bounds "candidate_vlerp_31")
    (h2 : 512≤bounds "candidate_vadd_31")
    (hw : 512≤bounds "candidate_vaddcdiv_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate287.surfaceBody initial := by
  simp [candidate287,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate287,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate287_safe

































theorem candidate288_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vaddcdiv")
    (h1 : 512≤bounds "candidate_vaddcdiv_1")
    (h2 : 512≤bounds "candidate_vaddcdiv_2")
    (h3 : 512≤bounds "candidate_vaddcdiv_3")
    (h4 : 512≤bounds "candidate_vaddcdiv_4")
    (h5 : 512≤bounds "candidate_vaddcdiv_5")
    (h6 : 512≤bounds "candidate_vaddcdiv_6")
    (h7 : 512≤bounds "candidate_vaddcdiv_7")
    (h8 : 512≤bounds "candidate_vaddcdiv_8")
    (h9 : 512≤bounds "candidate_vaddcdiv_9")
    (h10 : 512≤bounds "candidate_vaddcdiv_10")
    (h11 : 512≤bounds "candidate_vaddcdiv_11")
    (h12 : 512≤bounds "candidate_vaddcdiv_12")
    (h13 : 512≤bounds "candidate_vaddcdiv_13")
    (h14 : 512≤bounds "candidate_vaddcdiv_14")
    (h15 : 512≤bounds "candidate_vaddcdiv_15")
    (h16 : 512≤bounds "candidate_vaddcdiv_16")
    (h17 : 512≤bounds "candidate_vaddcdiv_17")
    (h18 : 512≤bounds "candidate_vaddcdiv_18")
    (h19 : 512≤bounds "candidate_vaddcdiv_19")
    (h20 : 512≤bounds "candidate_vaddcdiv_20")
    (h21 : 512≤bounds "candidate_vaddcdiv_21")
    (h22 : 512≤bounds "candidate_vaddcdiv_22")
    (h23 : 512≤bounds "candidate_vaddcdiv_23")
    (h24 : 512≤bounds "candidate_vaddcdiv_24")
    (h25 : 512≤bounds "candidate_vaddcdiv_25")
    (h26 : 512≤bounds "candidate_vaddcdiv_26")
    (h27 : 512≤bounds "candidate_vaddcdiv_27")
    (h28 : 512≤bounds "candidate_vaddcdiv_28")
    (h29 : 512≤bounds "candidate_vaddcdiv_29")
    (h30 : 512≤bounds "candidate_vaddcdiv_30")
    (h31 : 512≤bounds "candidate_vaddcdiv_31")
    (hw : 16384≤bounds "candidate_vstack") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate288.surfaceBody initial := by
  simp [candidate288,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate288,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate288_safe


theorem candidate289_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 16384≤bounds "candidate_vstack")
    (hw : 16384≤bounds "out") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate289.surfaceBody initial := by
  simp [candidate289,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate289,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate289_safe

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
