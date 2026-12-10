import bench.tritonbench_g.chunk_gated_attention.FPEquiv
import bench.tritonbench_g.chunk_gated_attention.Proofs.CumulativeSourceFP
import bench.support.FP.Rounded.StatementCongruence
namespace VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ChunkGatedAttention
open VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.SourcePair
open VeriTile.Bench.TritonBenchG.ChunkGatedAttention
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def cumulativeSource (cand : Bool) (c : HostFP.Cumulative) (base : Nat) : ComputeKernel :=
  if cand then (prefixIndexFirst c base).kernel else (prefixOriginal c base).kernel

def cumPrefix (c : HostFP.Cumulative) (base : Nat) := (cumulativeSource Bool.false c base).surfaceBody.take 4

def cumCond (c : HostFP.Cumulative) : Op .bool [] :=
  .lt .int .nil (.ref .int [] "linear") (.castNatToInt (.mul .nat .nil (.mul .nat .nil (.constNat c.heads)
    (.constNat (c.PT / c.BT))) (.constNat (c.PS / c.BS))))

def activeSite (cand : Bool) (c : HostFP.Cumulative) :=
  ComputeStmt.assign .int [] "tile_base" (.alg (CumulativeSourceFP.tileBaseOp c.BT c.BS cand))

def active (cand : Bool) (c : HostFP.Cumulative) (base : Nat) : List ComputeStmt :=
  CumulativeSourceFP.activeCode (cumulativeSource cand c base)

theorem source_split (cand : Bool) (c : HostFP.Cumulative) (base : Nat) :
    (cumulativeSource cand c base).surfaceBody=cumPrefix c base++[.ifThen (cumCond c) (active cand c base)] := by
  cases cand <;> rfl

theorem active_split (cand : Bool) (c : HostFP.Cumulative) (base : Nat) :
    active cand c base=(active Bool.false c base).take 5++[activeSite cand c]++(active Bool.false c base).drop 6 := by
  cases cand <;> rfl

theorem base_step (M : Algebra Ext) (c : HostFP.Cumulative) (s : State Ext) :
    step M (activeSite Bool.false c) s=step M (activeSite Bool.true c) s := by
  simp only [activeSite,CumulativeSourceFP.tileBaseOp,Bool.false_eq_true,↓reduceIte,step,evalExpr,evalOp_unfold]
  cases h₁ : s.regs .int [] "s_s_h" <;> cases h₂ : s.regs .int [] "i_bh" <;>
    simp [h₁,h₂,numeric,Option.bind,pure,bind]
  rename_i a b
  have e : FP.Structural.bop (fun x y : Int => x*y) Broadcast.nil a b = FP.Structural.bop (fun x y : Int => x*y) Broadcast.nil b a := by
    funext i
    exact Int.mul_comm _ _
  simp only [e]

theorem base_safe (M : Algebra Ext) (b : RegionBounds) (cand : Bool) (c : HostFP.Cumulative) (s : State Ext) :
    Safety.stepSafe M b (activeSite cand c) s := by
  cases cand <;> simp [activeSite,CumulativeSourceFP.tileBaseOp,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold]

theorem active_pair (M : Algebra Ext) (c : HostFP.Cumulative) (base : Nat) (s : State Ext) :
    run M (active Bool.false c base) s=run M (active Bool.true c base) s ∧
    ∀ b,Safety.traceSafeList M b (active Bool.false c base) s ↔ Safety.traceSafeList M b (active Bool.true c base) s := by
  constructor
  · rw [active_split Bool.false,active_split Bool.true]
    simp only [run_append,run,base_step]
  · intro b
    rw [active_split Bool.false,active_split Bool.true]
    simp only [List.append_assoc,List.cons_append,List.nil_append,Safety.traceSafeList_append,Safety.traceSafeList_cons,base_step,base_safe,true_and]

theorem cumulative_pair (M : Algebra Ext) (c : HostFP.Cumulative) (base : Nat) (s : State Ext) :
    FP.Structural.exec M (cumulativeSource Bool.false c base) s=FP.Structural.exec M (cumulativeSource Bool.true c base) s ∧
     ∀ b,TraceSafe M b (cumulativeSource Bool.false c base) s ↔ TraceSafe M b (cumulativeSource Bool.true c base) s := by
  constructor
  · change run M (cumulativeSource Bool.false c base).surfaceBody s=run M (cumulativeSource Bool.true c base).surfaceBody s
    rw [source_split Bool.false,source_split Bool.true,run_append,run_append]
    congr 1
    funext t
    simp only [run,step]
    cases h : FP.Structural.evalOp M none (cumCond c) t with
    | none=>rfl
    | some cond=>cases hc : cond () <;> simp [h,hc,(active_pair M c base t).1]
  · intro b
    unfold TraceSafe
    rw [source_split Bool.false,source_split Bool.true,Safety.traceSafeList_append,Safety.traceSafeList_append]
    apply and_congr_right
    intro _
    apply forall_congr'
    intro t
    apply imp_congr_right
    intro _
    simp only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,implies_true,forall_const,and_true,Safety.stepSafe_unfold]
    cases h : FP.Structural.evalOp M none (cumCond c) t with
    | none=>rfl
    | some cond=>cases hc : cond () <;> simp [h,hc,(active_pair M c base t).2 b]

#axiomsClean cumulative_pair
end
end VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
