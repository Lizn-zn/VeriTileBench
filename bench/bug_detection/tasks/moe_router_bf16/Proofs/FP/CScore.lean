import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NRun
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.Source

/-! The candidate kernel of `moe_router_bf16` on the backend of `NBase`:
scoring in bf16. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single (back f8 f24 N)
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.MoERouterBF16 (candidateCode scoringCode routeStmt routeCode weightsCode)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false

structure Registers (s : State Ext) (remaining : Values Ext .bf16 [16,128]) : Prop where
  axes : Axes s
  x : s.regs .bf16 [16,2048] "x"=some (xValues s.mem)
  lanes : s.regs .bf16 [16,128] "remaining"=some remaining

def scoreStage (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    {t : State Ext // run (profile rest) scoringCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [scoringCode,candidateCode,VeriTile.Bench.BugDetection.moe_router_bf16.Kernels.candidate,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.tokens,ready.hidden,ready.experts,dot16_available]
  rfl

theorem score_memory (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    (scoreStage rest s ready).val.mem=s.mem := rfl

theorem cast16p (s) (a : ℝ) : back.cast p32 s .bf16 (.fin a) = nearestIn f8 a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem half8 : nearestIn f8 (1 / 2) = Ext.fin (1 / 2) :=
  VeriTile.Bench.RoundedExt.Single.near8 1 (-1) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

/-- The candidate's routing scores: product, logistic function and the
register itself are bf16. -/
def scores (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,128] :=
  let M := profile rest
  let product := dot16 rest (fun i => M.cast p32 .bf16 .bf16 (xValues mem i))
    (fun i => M.cast p32 .real .bf16 (routerValues M mem i))
  fun i => M.cast none .real .bf16 (M.unary p32 .sigmoid
    (M.cast p32 .bf16 .real (M.cast none .fp32 .bf16 (product i))))

theorem score_registers (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    Registers (scoreStage rest s ready).val (scores rest s.mem) := by
  constructor
  · constructor <;> simp [scoreStage,State.setReg,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]
  · simp [scoreStage,State.setReg,xValues,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,bop] <;> rfl
  · simp [scoreStage,State.setReg,scores,xValues,routerValues,Broadcast.leftIndex,Broadcast.rightIndex,
      ofFloat,toFloat,bop,Function.comp_apply] <;> rfl

theorem score_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hr : 262144≤bounds "router") (s : State Ext) (ready : Axes s) :
    Safety.traceSafeList (profile rest) bounds scoringCode s := by
  simp [scoringCode,candidateCode,VeriTile.Bench.BugDetection.moe_router_bf16.Kernels.candidate,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokens,ready.hidden,ready.experts,dot16_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hr)

theorem score_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (r : Fin 16) (c : Fin 128) :
    scores rest mem (r,c,PUnit.unit)=Ext.fin (1 / 2) := by
  have left (i : Fin 2048) : (profile rest).cast p32 .bf16 .bf16 (xValues mem (r,i,PUnit.unit))=
      Ext.fin (if i.val=0 then 1 else 0) := by
    rw [x_lane mem sample r i]
    by_cases h : i.val=0
    · rw [if_pos h, if_pos h]
      exact (cast16p _ _).trans VeriTile.Bench.RoundedExt.Single.one8
    · rw [if_neg h, if_neg h]
      exact (cast16p _ _).trans (VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)
  have right (i : Fin 2048) : (profile rest).cast p32 .real .bf16
      (routerValues (profile rest) mem (i,c,PUnit.unit))=Ext.fin 0 := by
    rw [router_lane rest mem sample (i,c,PUnit.unit)]
    exact (cast16p _ _).trans (VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)
  have out := dot16_zero rest (fun i => (profile rest).cast p32 .bf16 .bf16 (xValues mem i))
    (fun i=>(profile rest).cast p32 .real .bf16 (routerValues (profile rest) mem i)) r c
    (fun i=>if i.val=0 then 1 else 0) (fun _ => 0) left right (fun _ => mul_zero _)
  show (profile rest).cast none .real .bf16 ((profile rest).unary p32 .sigmoid
    ((profile rest).cast p32 .bf16 .real ((profile rest).cast none .fp32 .bf16 (dot16 rest _ _ (r,c,PUnit.unit)))))=_
  rw [out, VeriTile.Bench.RoundedExt.Single.back_cast16, VeriTile.Bench.RoundedExt.Single.nearestIn_zero,
    VeriTile.Bench.RoundedExt.Single.back_widen]
  have sig := sigmoid_zero rest
  rw [show (profile rest).unary p32 .sigmoid (Ext.fin 0) = Ext.fin (1/2) from sig,
    VeriTile.Bench.RoundedExt.Single.back_cast16]
  exact half8

/-- The same row of scores as the reference, held in a bf16 register. -/
def remaining (slot : Nat) : Values Ext .bf16 [16,128] := fun i => routeWord slot i.2.1

theorem initial_words (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) :
    scores rest mem=remaining 0 := by
  funext p
  rcases p with ⟨r,c,t⟩
  cases t
  rw [score_words rest mem sample]
  show Ext.fin (1/2)=(if c.val<0 then inf32 else half32)
  rw [if_neg (Nat.not_lt_zero _)]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
