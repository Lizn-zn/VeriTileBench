import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ReadBounds
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages3
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false


theorem candidate192_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt")
    (hw : 512≤bounds "candidate_vdiv") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate192.surfaceBody initial := by
  simp [candidate192,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate192,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate192_safe


theorem candidate193_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_1")
    (hw : 512≤bounds "candidate_vdiv_1") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate193.surfaceBody initial := by
  simp [candidate193,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate193,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate193_safe


theorem candidate194_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_2")
    (hw : 512≤bounds "candidate_vdiv_2") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate194.surfaceBody initial := by
  simp [candidate194,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate194,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate194_safe


theorem candidate195_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_3")
    (hw : 512≤bounds "candidate_vdiv_3") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate195.surfaceBody initial := by
  simp [candidate195,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate195,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate195_safe


theorem candidate196_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_4")
    (hw : 512≤bounds "candidate_vdiv_4") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate196.surfaceBody initial := by
  simp [candidate196,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate196,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate196_safe


theorem candidate197_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_5")
    (hw : 512≤bounds "candidate_vdiv_5") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate197.surfaceBody initial := by
  simp [candidate197,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate197,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate197_safe


theorem candidate198_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_6")
    (hw : 512≤bounds "candidate_vdiv_6") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate198.surfaceBody initial := by
  simp [candidate198,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate198,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate198_safe


theorem candidate199_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_7")
    (hw : 512≤bounds "candidate_vdiv_7") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate199.surfaceBody initial := by
  simp [candidate199,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate199,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate199_safe


theorem candidate200_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_8")
    (hw : 512≤bounds "candidate_vdiv_8") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate200.surfaceBody initial := by
  simp [candidate200,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate200,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate200_safe


theorem candidate201_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_9")
    (hw : 512≤bounds "candidate_vdiv_9") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate201.surfaceBody initial := by
  simp [candidate201,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate201,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate201_safe


theorem candidate202_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_10")
    (hw : 512≤bounds "candidate_vdiv_10") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate202.surfaceBody initial := by
  simp [candidate202,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate202,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate202_safe


theorem candidate203_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_11")
    (hw : 512≤bounds "candidate_vdiv_11") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate203.surfaceBody initial := by
  simp [candidate203,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate203,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate203_safe


theorem candidate204_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_12")
    (hw : 512≤bounds "candidate_vdiv_12") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate204.surfaceBody initial := by
  simp [candidate204,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate204,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate204_safe


theorem candidate205_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_13")
    (hw : 512≤bounds "candidate_vdiv_13") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate205.surfaceBody initial := by
  simp [candidate205,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate205,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate205_safe


theorem candidate206_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_14")
    (hw : 512≤bounds "candidate_vdiv_14") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate206.surfaceBody initial := by
  simp [candidate206,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate206,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate206_safe


theorem candidate207_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_15")
    (hw : 512≤bounds "candidate_vdiv_15") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate207.surfaceBody initial := by
  simp [candidate207,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate207,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate207_safe


theorem candidate208_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_16")
    (hw : 512≤bounds "candidate_vdiv_16") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate208.surfaceBody initial := by
  simp [candidate208,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate208,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate208_safe


theorem candidate209_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_17")
    (hw : 512≤bounds "candidate_vdiv_17") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate209.surfaceBody initial := by
  simp [candidate209,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate209,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate209_safe


theorem candidate210_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_18")
    (hw : 512≤bounds "candidate_vdiv_18") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate210.surfaceBody initial := by
  simp [candidate210,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate210,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate210_safe


theorem candidate211_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_19")
    (hw : 512≤bounds "candidate_vdiv_19") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate211.surfaceBody initial := by
  simp [candidate211,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate211,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate211_safe


theorem candidate212_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_20")
    (hw : 512≤bounds "candidate_vdiv_20") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate212.surfaceBody initial := by
  simp [candidate212,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate212,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate212_safe


theorem candidate213_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_21")
    (hw : 512≤bounds "candidate_vdiv_21") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate213.surfaceBody initial := by
  simp [candidate213,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate213,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate213_safe


theorem candidate214_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_22")
    (hw : 512≤bounds "candidate_vdiv_22") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate214.surfaceBody initial := by
  simp [candidate214,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate214,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate214_safe


theorem candidate215_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_23")
    (hw : 512≤bounds "candidate_vdiv_23") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate215.surfaceBody initial := by
  simp [candidate215,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate215,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate215_safe


theorem candidate216_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_24")
    (hw : 512≤bounds "candidate_vdiv_24") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate216.surfaceBody initial := by
  simp [candidate216,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate216,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate216_safe


theorem candidate217_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_25")
    (hw : 512≤bounds "candidate_vdiv_25") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate217.surfaceBody initial := by
  simp [candidate217,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate217,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate217_safe


theorem candidate218_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_26")
    (hw : 512≤bounds "candidate_vdiv_26") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate218.surfaceBody initial := by
  simp [candidate218,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate218,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate218_safe


theorem candidate219_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_27")
    (hw : 512≤bounds "candidate_vdiv_27") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate219.surfaceBody initial := by
  simp [candidate219,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate219,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate219_safe


theorem candidate220_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_28")
    (hw : 512≤bounds "candidate_vdiv_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate220.surfaceBody initial := by
  simp [candidate220,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate220,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate220_safe


theorem candidate221_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_29")
    (hw : 512≤bounds "candidate_vdiv_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate221.surfaceBody initial := by
  simp [candidate221,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate221,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate221_safe


theorem candidate222_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_30")
    (hw : 512≤bounds "candidate_vdiv_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate222.surfaceBody initial := by
  simp [candidate222,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate222,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate222_safe


theorem candidate223_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vsqrt_31")
    (hw : 512≤bounds "candidate_vdiv_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate223.surfaceBody initial := by
  simp [candidate223,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate223,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate223_safe


theorem candidate224_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv")
    (hw : 512≤bounds "candidate_vadd") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate224.surfaceBody initial := by
  simp [candidate224,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate224,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate224_safe


theorem candidate225_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_1")
    (hw : 512≤bounds "candidate_vadd_1") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate225.surfaceBody initial := by
  simp [candidate225,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate225,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate225_safe


theorem candidate226_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_2")
    (hw : 512≤bounds "candidate_vadd_2") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate226.surfaceBody initial := by
  simp [candidate226,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate226,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate226_safe


theorem candidate227_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_3")
    (hw : 512≤bounds "candidate_vadd_3") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate227.surfaceBody initial := by
  simp [candidate227,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate227,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate227_safe


theorem candidate228_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_4")
    (hw : 512≤bounds "candidate_vadd_4") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate228.surfaceBody initial := by
  simp [candidate228,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate228,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate228_safe


theorem candidate229_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_5")
    (hw : 512≤bounds "candidate_vadd_5") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate229.surfaceBody initial := by
  simp [candidate229,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate229,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate229_safe


theorem candidate230_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_6")
    (hw : 512≤bounds "candidate_vadd_6") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate230.surfaceBody initial := by
  simp [candidate230,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate230,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate230_safe


theorem candidate231_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_7")
    (hw : 512≤bounds "candidate_vadd_7") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate231.surfaceBody initial := by
  simp [candidate231,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate231,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate231_safe


theorem candidate232_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_8")
    (hw : 512≤bounds "candidate_vadd_8") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate232.surfaceBody initial := by
  simp [candidate232,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate232,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate232_safe


theorem candidate233_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_9")
    (hw : 512≤bounds "candidate_vadd_9") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate233.surfaceBody initial := by
  simp [candidate233,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate233,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate233_safe


theorem candidate234_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_10")
    (hw : 512≤bounds "candidate_vadd_10") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate234.surfaceBody initial := by
  simp [candidate234,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate234,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate234_safe


theorem candidate235_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_11")
    (hw : 512≤bounds "candidate_vadd_11") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate235.surfaceBody initial := by
  simp [candidate235,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate235,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate235_safe


theorem candidate236_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_12")
    (hw : 512≤bounds "candidate_vadd_12") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate236.surfaceBody initial := by
  simp [candidate236,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate236,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate236_safe


theorem candidate237_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_13")
    (hw : 512≤bounds "candidate_vadd_13") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate237.surfaceBody initial := by
  simp [candidate237,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate237,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate237_safe


theorem candidate238_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_14")
    (hw : 512≤bounds "candidate_vadd_14") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate238.surfaceBody initial := by
  simp [candidate238,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate238,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate238_safe


theorem candidate239_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_15")
    (hw : 512≤bounds "candidate_vadd_15") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate239.surfaceBody initial := by
  simp [candidate239,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate239,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate239_safe


theorem candidate240_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_16")
    (hw : 512≤bounds "candidate_vadd_16") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate240.surfaceBody initial := by
  simp [candidate240,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate240,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate240_safe


theorem candidate241_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_17")
    (hw : 512≤bounds "candidate_vadd_17") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate241.surfaceBody initial := by
  simp [candidate241,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate241,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate241_safe


theorem candidate242_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_18")
    (hw : 512≤bounds "candidate_vadd_18") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate242.surfaceBody initial := by
  simp [candidate242,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate242,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate242_safe


theorem candidate243_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_19")
    (hw : 512≤bounds "candidate_vadd_19") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate243.surfaceBody initial := by
  simp [candidate243,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate243,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate243_safe


theorem candidate244_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_20")
    (hw : 512≤bounds "candidate_vadd_20") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate244.surfaceBody initial := by
  simp [candidate244,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate244,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate244_safe


theorem candidate245_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_21")
    (hw : 512≤bounds "candidate_vadd_21") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate245.surfaceBody initial := by
  simp [candidate245,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate245,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate245_safe


theorem candidate246_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_22")
    (hw : 512≤bounds "candidate_vadd_22") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate246.surfaceBody initial := by
  simp [candidate246,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate246,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate246_safe


theorem candidate247_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_23")
    (hw : 512≤bounds "candidate_vadd_23") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate247.surfaceBody initial := by
  simp [candidate247,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate247,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate247_safe


theorem candidate248_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_24")
    (hw : 512≤bounds "candidate_vadd_24") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate248.surfaceBody initial := by
  simp [candidate248,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate248,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate248_safe


theorem candidate249_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_25")
    (hw : 512≤bounds "candidate_vadd_25") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate249.surfaceBody initial := by
  simp [candidate249,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate249,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate249_safe


theorem candidate250_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_26")
    (hw : 512≤bounds "candidate_vadd_26") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate250.surfaceBody initial := by
  simp [candidate250,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate250,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate250_safe


theorem candidate251_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_27")
    (hw : 512≤bounds "candidate_vadd_27") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate251.surfaceBody initial := by
  simp [candidate251,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate251,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate251_safe


theorem candidate252_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_28")
    (hw : 512≤bounds "candidate_vadd_28") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate252.surfaceBody initial := by
  simp [candidate252,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate252,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate252_safe


theorem candidate253_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_29")
    (hw : 512≤bounds "candidate_vadd_29") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate253.surfaceBody initial := by
  simp [candidate253,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate253,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate253_safe


theorem candidate254_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_30")
    (hw : 512≤bounds "candidate_vadd_30") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate254.surfaceBody initial := by
  simp [candidate254,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate254,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate254_safe


theorem candidate255_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (h0 : 512≤bounds "candidate_vdiv_31")
    (hw : 512≤bounds "candidate_vadd_31") (initial : State α) :
    Safety.traceSafeList (model M) bounds candidate255.surfaceBody initial := by
  simp [candidate255,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeOp.eq_def,candidate255,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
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
#axiomsClean candidate255_safe

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
