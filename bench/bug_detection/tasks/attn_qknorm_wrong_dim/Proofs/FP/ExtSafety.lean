import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtAttention
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Model

namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 6500000
set_option linter.unusedSimpArgs false

theorem setup_safe (rest : Algebra Ext) (bounds : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList (profile rest) bounds (OnExt.setupSource 16 128).surfaceBody s := by
  simp [OnExt.setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

theorem query_load_safe (rest : Algebra Ext) (candidate : Bool) (head : Nat) (valid : head<16)
    (bounds : RegionName → Nat) (hq : 32768≤bounds "q") (hqw : 128≤bounds "qw") (s : State Ext) (ready : Ready rest s) :
    Safety.traceSafeList (profile rest) bounds (queryLoadCode candidate) (s.setReg "head" .nat [] (fun _=>head)) := by
  cases candidate
  all_goals
    simp [queryLoadCode,queryCode,headBody,source,originalSource,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.r,ready.j,ready.h,ready.scale,integralFloorDiv,Nat.div_one]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,integralFloorDiv,integralMod]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt; refine Nat.lt_of_lt_of_le ?_ hq; omega)
    | (intro i; have hi := i.isLt; refine Nat.lt_of_lt_of_le ?_ hqw; omega)

theorem query_compute_safe_with (M : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (s : State Ext)
    (tile : Values Ext .real [16,128]) (weights : Values Ext .real [128])
    (wide : Values Ext .real [16,2048])
    (tileReg : s.regs .real [16,128] "q"=some tile)
    (weightReg : s.regs .real [128] "qw"=some weights)
    (wideReg : candidate=Bool.true → s.regs .real [16,2048] "allq"=some wide) :
    Safety.traceSafeList M bounds (queryComputeCode candidate) s := by
  cases candidate
  all_goals
    simp [queryComputeCode,queryCode,headBody,source,originalSource,candidateSource,ComputeKernel.surfaceBody,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
      step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,tileReg,weightReg,wideReg]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

theorem query_safe (rest : Algebra Ext) (candidate : Bool) (head : Nat) (valid : head<16)
    (bounds : RegionName → Nat) (hq : 32768≤bounds "q") (hqw : 128≤bounds "qw") (s : State Ext) (ready : Ready rest s) :
    Safety.traceSafeList (profile rest) bounds (queryCode candidate 16 16 128) (s.setReg "head" .nat [] (fun _=>head)) := by
  inline_lets =>
    rw [query_split,Safety.traceSafeList_append]
    refine ⟨query_load_safe rest candidate head valid bounds hq hqw s ready,?_⟩
    intro t ran
    let first := queryLoad rest candidate head s ready
    have equal : t=first.val := Option.some.inj (ran.symm.trans first.property)
    subst t
    have given := query_loaded rest candidate head s ready
    exact query_compute_safe_with (profile rest) candidate bounds first.val
      (loadedQuery rest first.val.mem head) (fun i=>loadedWeight rest "qw" first.val.mem i.1)
      (allQueries rest first.val.mem) given.tile given.weight given.all

theorem key_load_safe (rest : Algebra Ext) (candidate : Bool) (head : Nat) (valid : head<16)
    (bounds : RegionName → Nat) (hk : 32768≤bounds "k") (hkw : 128≤bounds "kw") (s : State Ext) (ready : QueryRegs rest candidate head s) :
    Safety.traceSafeList (profile rest) bounds (keyLoadCode candidate) s := by
  cases candidate
  all_goals try have allh := ready.allh rfl
  all_goals
    simp [keyLoadCode,keyCode,headBody,source,originalSource,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.r,ready.setup.j,ready.setup.h,ready.kv, *]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,integralFloorDiv,integralMod]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt; refine Nat.lt_of_lt_of_le ?_ hk; omega)
    | (intro i; have hi := i.isLt; refine Nat.lt_of_lt_of_le ?_ hkw; omega)

theorem key_compute_safe_with (M : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (s : State Ext)
    (tile : Values Ext .real [128,16]) (weights : Values Ext .real [128])
    (wide : Values Ext .real [2048,16])
    (tileReg : s.regs .real [128,16] "k"=some tile)
    (weightReg : s.regs .real [128] "kw"=some weights)
    (wideReg : candidate=Bool.true → s.regs .real [2048,16] "allk"=some wide) :
    Safety.traceSafeList M bounds (keyComputeCode candidate) s := by
  cases candidate
  all_goals
    simp [keyComputeCode,keyCode,headBody,source,originalSource,candidateSource,ComputeKernel.surfaceBody,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
      step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,tileReg,weightReg,wideReg]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

theorem key_safe (rest : Algebra Ext) (candidate : Bool) (head : Nat) (valid : head<16)
    (bounds : RegionName → Nat) (hk : 32768≤bounds "k") (hkw : 128≤bounds "kw") (s : State Ext) (ready : QueryRegs rest candidate head s) :
    Safety.traceSafeList (profile rest) bounds (keyCode candidate 16 16 128) s := by
  inline_lets =>
    rw [key_split,Safety.traceSafeList_append]
    refine ⟨key_load_safe rest candidate head valid bounds hk hkw s ready,?_⟩
    intro t ran
    let first := keyLoad rest candidate head s ready
    have equal : t=first.val := Option.some.inj (ran.symm.trans first.property)
    subst t
    have given := key_loaded rest candidate head s ready
    exact key_compute_safe_with (profile rest) candidate bounds first.val
      (loadedKey rest first.val.mem head) (fun i=>loadedWeight rest "kw" first.val.mem i.1)
      (allKeys rest first.val.mem) given.tile given.weight given.all

theorem attention_safe (rest : Algebra Ext) (candidate : Bool) (head : Nat) (valid : head<16)
    (bounds : RegionName → Nat) (hv : 32768≤bounds "v") (hout : 32768≤bounds "out") (s : State Ext) (ready : KeyRegs rest candidate head s) :
    Safety.traceSafeList (profile rest) bounds (attentionCode 16 16 128) s := by
  have oracle := dot_supported rest
  unfold OnExt.DotSupport at oracle
  simp [attentionCode,OnExt.body,OnExt.originalBody,OnExt.originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale,ready.kv,ready.headIndex,ready.query,ready.key,oracle]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,integralFloorDiv,integralMod]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt; refine Nat.lt_of_lt_of_le ?_ hv; omega)
    | (intro i j; have hi := i.isLt; have hj := j.isLt; refine Nat.lt_of_lt_of_le ?_ hout; omega)

#axiomsClean query_safe
#axiomsClean key_safe
#axiomsClean attention_safe
end
end VeriTile.Triton.FP.QKNormDimension.Rounded
