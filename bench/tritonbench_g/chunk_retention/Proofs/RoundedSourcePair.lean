import bench.tritonbench_g.chunk_retention.FPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.ChunkRetention.Whole001.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelPacket
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def source (cand : Bool) (c : Shape) (scale : ℝ) : ComputeKernel :=
  if cand then ScaleFirstSource.kernel c scale else ForwardOSource.kernel c scale

def site (cand : Bool) (c : Shape) (scale : ℝ) : List ComputeStmt :=
  (source cand c scale).surfaceBody.drop 13 |>.take 1

theorem source_split (cand : Bool) (c : Shape) (scale : ℝ) :
    (source cand c scale).surfaceBody =
      (source Bool.false c scale).surfaceBody.take 13 ++ site cand c scale ++
        (source Bool.false c scale).surfaceBody.drop 14 := by
  cases cand <;> rfl

theorem mul_comm_ext (a b : Ext) : a.mul b=b.mul a := by
  cases a <;> cases b <;> simp [Ext.mul,Ext.positive,Ext.isZero,mul_comm,Bool.or_comm,Bool.beq_comm]

theorem site_run (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (s : State Ext) :
    run (RoundedKernelPair.backend r p) (site Bool.false c scale) s =
    run (RoundedKernelPair.backend r p) (site Bool.true c scale) s := by
  simp [site,source,ForwardOSource.kernel,ScaleFirstSource.kernel,
    Kernels.chunk_retention_fwd_kernel_oKernel,Kernels.chunk_retention_fwd_kernel_o_candidateKernel,
    ComputeKernel.surfaceBody,List.drop,List.take]
  let M:=RoundedKernelPair.backend r p
  let a : Op .real [64,c.BV] := .add .real (.consSame (.consSame .nil))
    (.ref .real [64,c.BV] "b_o")
    (.dot (batch:=[]) (.castFloat .real .real (.ref .real [64,64] "b_s"))
      (.ref .real [64,c.BV] "b_v") {allowTF32:=some Bool.false})
  let b : Op .real [] := .const scale
  have pair : FP.Structural.evalOp M (some .fp32) (.mul .real .scalarR a b) s =
      FP.Structural.evalOp M (some .fp32) (.mul .real .scalarL b a) s := by
    rw [evalOp_unfold,evalOp_unfold]
    change ((FP.Structural.evalOp M (some .fp32) a s).bind fun va=>
        (FP.Structural.evalOp M (some .fp32) b s).bind fun vb=>
        some (bop (M.binary (some .fp32) .real .mul) .scalarR va vb))=
      ((FP.Structural.evalOp M (some .fp32) b s).bind fun vb=>
        (FP.Structural.evalOp M (some .fp32) a s).bind fun va=>
        some (bop (M.binary (some .fp32) .real .mul) .scalarL vb va))
    cases ha : FP.Structural.evalOp M (some .fp32) a s <;>
      cases hb : FP.Structural.evalOp M (some .fp32) b s <;>
      simp only [Option.bind_some,Option.bind_none]
    congr 1
    funext i
    change r.apply _ _ _ (Ext.mul _ _) = r.apply _ _ _ (Ext.mul _ _)
    simp [bop,Broadcast.leftIndex,Broadcast.rightIndex,mul_comm_ext]
  change run M [.assign .real [64,c.BV] "b_o" (.compute (.alg .fp32 (.mul .real .scalarR a b)))] s =
    run M [.assign .real [64,c.BV] "b_o" (.compute (.alg .fp32 (.mul .real .scalarL b a)))] s
  simp only [run,step,evalExpr,evalComputeOp,pair]
  exact congrArg (fun o : Option (Values Ext .real [64,c.BV]) => (o.bind fun v => some (s.setReg "b_o" .real [64,c.BV] v)).bind some) pair

theorem site_safe (r : Rounding) (p : Plans) (b : RegionBounds) (c : Shape) (scale : ℝ) (s : State Ext) :
    Safety.traceSafeList (RoundedKernelPair.backend r p) b (site Bool.false c scale) s ↔
      Safety.traceSafeList (RoundedKernelPair.backend r p) b (site Bool.true c scale) s := by
  simp [site,source,ForwardOSource.kernel,ScaleFirstSource.kernel,
    Kernels.chunk_retention_fwd_kernel_oKernel,Kernels.chunk_retention_fwd_kernel_o_candidateKernel,
    ComputeKernel.surfaceBody,List.drop,List.take,Safety.traceSafeList_cons,Safety.traceSafeList_nil,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem pair (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (s : State Ext) :
    FP.Structural.exec (RoundedKernelPair.backend r p) (source Bool.false c scale) s =
      FP.Structural.exec (RoundedKernelPair.backend r p) (source Bool.true c scale) s ∧
    ∀ b, TraceSafe (RoundedKernelPair.backend r p) b (source Bool.false c scale) s ↔
      TraceSafe (RoundedKernelPair.backend r p) b (source Bool.true c scale) s := by
  constructor
  · change run _ (source Bool.false c scale).surfaceBody s=run _ (source Bool.true c scale).surfaceBody s
    rw [source_split Bool.false,source_split Bool.true]
    simp only [run_append,site_run]
  · intro b
    unfold TraceSafe
    rw [source_split Bool.false,source_split Bool.true]
    simp only [Safety.traceSafeList_append,site_run,site_safe,run_append]

theorem actual_pair (r : Rounding) (p : Plans) (a : Call) (s : State Ext) :
    FP.Structural.exec (RoundedKernelPair.backend r p) a.kernel s =
      FP.Structural.exec (RoundedKernelPair.backend r p) (PairIO.candidateKernel a) s ∧
    ∀ b,TraceSafe (RoundedKernelPair.backend r p) b a.kernel s ↔
      TraceSafe (RoundedKernelPair.backend r p) b (PairIO.candidateKernel a) s := by
  cases stage : a.stage
  case forwardO =>
    simpa only [Call.kernel,PairIO.candidateKernel,stage,source,if_true,if_false,Bool.false_eq_true] using pair r p a.shape a.scale s
  all_goals simp [Call.kernel,PairIO.candidateKernel,stage]

theorem no_strong_refutation (a : Call) (p grid : Nat → Nat) :
    ¬ ((original a p grid).pair (candidate a p grid)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let g:=programOf (PublicIO.launch Exact.back a p grid)
  have hx : xs=[(a.kernel,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have hy : Serialization ((candidate a p grid).launches vals) [(PairIO.candidateKernel a,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(PairIO.candidateKernel a,g)] r plans) u := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (RoundedKernelPair.backend r plans) a.kernel
      ((g.on a.kernel (RoundedKernelPair.backend r plans)).initial u)).bind some =
      (FP.Structural.exec (RoundedKernelPair.backend r plans) (PairIO.candidateKernel a)
      ((g.on a.kernel (RoundedKernelPair.backend r plans)).initial u)).bind some
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (actual_pair r plans a _).1
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean no_strong_refutation
#axiomsClean pair
#axiomsClean actual_pair
end
end VeriTile.Bench.Repairs.ChunkRetention.Whole001.RoundedFP
