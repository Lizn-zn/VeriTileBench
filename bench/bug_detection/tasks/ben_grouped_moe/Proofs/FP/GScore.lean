import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GInputs
import bench.support.FP.PortTable
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore

namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


def setupStage (M : Algebra Ext) (s : State Ext) :
    {t : State Ext // run M setupCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [setupCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind]
  rfl

theorem setup_memory (M : Algebra Ext) (s : State Ext) : (setupStage M s).val.mem=s.mem := rfl

theorem setup_axes (M : Algebra Ext) (s : State Ext) : Axes (setupStage M s).val := by
  constructor <;> simp [setupStage,State.setReg]

alias setup_safe := VeriTile.Triton.FP.MoETopKRenorm.OnExt.setup_safe

def scores (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [16,128] :=
  let M := profile rest
  let product := dot32 (widenX M mem) (fun i=>M.cast p32 .real .real (routerValues M mem i))
  fun i=>M.unary p32 .sigmoid (M.cast p32 .real .real (product i))

structure RoutingRegisters (s : State Ext) (remaining : Values Ext .real [16,128]) : Prop where
  axes : Axes s
  x : s.regs .bf16 [16,2048] "x"=some (xValues s.mem)
  lanes : s.regs .real [16,128] "remaining"=some remaining

def scoreStage (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    {t : State Ext // run (profile rest) scoreCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [scoreCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.tokens,ready.hidden,ready.experts,dot32_available]
  rfl

theorem score_memory (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    (scoreStage rest s ready).val.mem=s.mem := rfl

theorem score_registers (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    RoutingRegisters (scoreStage rest s ready).val (scores rest s.mem) := by
  constructor
  · constructor <;> simp [scoreStage,State.setReg,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]
  · simp [scoreStage,State.setReg,xValues,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,bop] <;> rfl
  · simp [scoreStage,State.setReg,scores,xValues,widenX,routerValues,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,bop,Function.comp_apply] <;> rfl

theorem score_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hr : 262144≤bounds "router") (s : State Ext) (ready : Axes s) :
    Safety.traceSafeList (profile rest) bounds scoreCode s := by
  simp [scoreCode,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokens,ready.hidden,ready.experts,dot32_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hr)

/-- `σ(1024) = 1`: the exponential underflows to zero. -/
theorem sigmoid_big (rest : Algebra Ext) :
    (profile rest).unary p32 .sigmoid (Ext.fin 1024)=value32 one32 := by
  have tiny : VeriTile.Bench.RoundedExt.nearestIn VeriTile.Bench.RoundedExt.Single.f24
      ((2 : ℝ) ^ (-((1024 : ℝ) * 1.4426950408889634))) = Ext.fin 0 := by
    apply VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded.tiny_zero
      (Real.rpow_pos_of_pos (by norm_num) _)
    rw [← Real.rpow_intCast]
    exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (by push_cast; norm_num)
  have h := back_sigmoid 1024 0 tiny (by norm_num)
  rw [h]; norm_num

/-- Logit of expert 5 is `1024`, every other logit is `0`. -/
theorem score_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (r : Fin 16) (c : Fin 128) :
    scores rest mem (r,c,PUnit.unit)=value32 (if c.val=5 then one32 else half32) := by
  have left (i : Fin 2048) : widenX (profile rest) mem (r,i,PUnit.unit)=Ext.fin (if i.val=0 then 1 else 0) := by
    simp only [widenX,x_lane mem sample r i]
    split_ifs <;> exact VeriTile.Bench.RoundedExt.Single.back_widen _ _
  have right (i : Fin 2048) : (profile rest).cast p32 .real .real
      (routerValues (profile rest) mem (i,c,PUnit.unit))=Ext.fin (if i.val=0 ∧ c.val=5 then 1024 else 0) := by
    rw [router_lane rest mem sample (i,c,PUnit.unit)]
    exact VeriTile.Bench.RoundedExt.Single.back_widen _ _
  have tf (z : ℤ) (k : ℤ) (hz : |z| ≤ 2 ^ 11) (hk : -149 ≤ k) (x : ℝ) (e : (z : ℝ) * (2 : ℝ) ^ k = x)
      (hi : |(z : ℝ) * (2 : ℝ) ^ k| < (2 : ℝ) ^ (128 : ℤ)) :
      VeriTile.Bench.RoundedExt.nearestIn ⟨11, 127, -150⟩ x = Ext.fin x := by
    subst e
    exact VeriTile.Bench.RoundedExt.Single.nearestIn_rep ⟨11, 127, -150⟩ (by norm_num) z k hz
      (by simpa [VeriTile.Bench.RoundedExt.Format.jmin] using hk) (by simpa using hi)
  have out := dot32_first (k := 2047) (widenX (profile rest) mem)
    (fun i=>(profile rest).cast p32 .real .real (routerValues (profile rest) mem i)) r c
    (fun i=>if i.val=0 then 1 else 0) (fun i=>if i.val=0 ∧ c.val=5 then 1024 else 0) left right
    (fun i => by
      by_cases h : i.val=0
      · simp only [h, if_true]; exact tf 1 0 (by norm_num) (by norm_num) 1 (by norm_num) (by norm_num)
      · simp only [h, if_false]; exact VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)
    (fun i => by
      by_cases h : i.val=0 ∧ c.val=5
      · simp only [h, and_self, if_true]; exact tf 1 10 (by norm_num) (by norm_num) 1024 (by norm_num) (by norm_num)
      · simp only [h, if_false]; exact VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)
    (fun t => by simp [Fin.succ_ne_zero])
    (by
      by_cases h : c.val=5
      · simp only [Fin.val_zero, h, and_self, if_true, one_mul]
        exact VeriTile.Bench.RoundedExt.Single.near24 1 10 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
      · simp only [Fin.val_zero, h, and_false, if_false, mul_zero]
        exact VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)
  show (profile rest).unary p32 .sigmoid ((profile rest).cast p32 .real .real (dot32 (widenX (profile rest) mem)
      (fun i=>(profile rest).cast p32 .real .real (routerValues (profile rest) mem i)) (r,c,PUnit.unit)))=_
  rw [out,VeriTile.Bench.RoundedExt.Single.back_widen]
  by_cases h : c.val=5
  · simp only [Fin.val_zero, h, and_self, if_true, one_mul]
    exact sigmoid_big rest
  · simp only [Fin.val_zero, h, and_false, if_false, mul_zero]
    exact sigmoid_zero rest

def remainingWords (slot : Nat) : Values Ext .real [16,128] :=
  fun i=>value32 (routeWord slot i.2.1)

theorem initial_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) :
    scores rest mem=remainingWords 0 := by
  funext p
  rcases p with ⟨r,c,t⟩
  cases t
  rw [score_words rest mem sample]
  show _=routeWord 0 c
  unfold routeWord
  by_cases h : c.val=5
  · simp [h]
  · simp [h]


end
end VeriTile.Triton.FP.GroupedMoE.OnG
