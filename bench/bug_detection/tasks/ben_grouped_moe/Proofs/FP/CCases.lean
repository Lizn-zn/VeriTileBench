import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CSource
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CPack

/-! Which count branch runs: none when no token was packed, only the widest
when all sixteen were. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (countGuard branchCode templateBranch branchTemplate singletonGuard singletonCode
  singletonBranch singletonTemplate groupedBranches branches_template)
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 9000000

theorem guard_eval (M : Algebra Ext) (count branch : Nat) (s : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>count)) :
    FP.Structural.evalOp M none (countGuard branch) s=some (fun _=>decide (count=branch)) := by
  simp [countGuard,templateBranch,branchTemplate,ComputeKernel.surfaceBody,evalOp_unfold,Option.bind,
    numericEq,current]
  rfl

theorem guard_safe (M : Algebra Ext) (branch : Nat) (b : RegionName→Nat) (s : State Ext) :
    Safety.safeOp M none b s (countGuard branch) := by
  simp [countGuard,templateBranch,branchTemplate,ComputeKernel.surfaceBody,Safety.safeOp.eq_def]

theorem single_eval (M : Algebra Ext) (count : Nat) (s : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>count)) :
    FP.Structural.evalOp M none singletonGuard s=some (fun _=>decide (count=1)) := by
  simp [singletonGuard,singletonBranch,singletonTemplate,ComputeKernel.surfaceBody,evalOp_unfold,Option.bind,
    numericEq,current]
  rfl

theorem single_safe (M : Algebra Ext) (b : RegionName→Nat) (s : State Ext) :
    Safety.safeOp M none b s singletonGuard := by
  simp [singletonGuard,singletonBranch,singletonTemplate,ComputeKernel.surfaceBody,Safety.safeOp.eq_def]

theorem skip_guarded (M : Algebra Ext) (b : RegionName→Nat) (g : Op .bool []) (code : List ComputeStmt)
    (s : State Ext) (known : FP.Structural.evalOp M none g s=some (fun _=>Bool.false))
    (safe : Safety.safeOp M none b s g) :
    Trace M b [.ifThen g code] s s := by
  constructor
  · simp [run,step,known,Option.bind]
  · simp [Safety.traceSafeList,Safety.stepSafe,safe,known,step,Option.bind]

theorem take_guarded (M : Algebra Ext) (b : RegionName→Nat) (g : Op .bool []) (code : List ComputeStmt)
    (s t : State Ext) (known : FP.Structural.evalOp M none g s=some (fun _=>Bool.true))
    (safe : Safety.safeOp M none b s g) (executed : Trace M b code s t) :
    Trace M b [.ifThen g code] s t := by
  constructor
  · simp [run,step,known,Option.bind,executed.ran]
  · rw [Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,safe,known] using executed.safe
    · intro _ _
      simp

private theorem skip_mapped (M : Algebra Ext) (b : RegionName→Nat) (count : Nat) (entries : List Nat)
    (s : State Ext) (current : s.regs .nat [] "count"=some (fun _=>count))
    (different : ∀ i∈entries, count≠i+2) :
    Trace M b (entries.map (fun i => .ifThen (countGuard (i+2)) (branchCode (i+2)))) s s := by
  induction entries with
  | nil =>
    constructor <;> simp [run,Safety.traceSafeList]
  | cons first rest ih =>
    have known := guard_eval M count (first+2) s current
    simp only [decide_eq_false (different first (by simp))] at known
    have one := skip_guarded M b _ (branchCode (first+2)) s known (guard_safe M _ b s)
    have tail := ih (fun i present=>different i (by simp [present]))
    exact one.concat tail

theorem no_selected_branch (M : Algebra Ext) (b : RegionName→Nat) (s : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>0)) :
    Trace M b groupedBranches s s := by
  have known := single_eval M 0 s current
  simp only [show decide (0=1)=Bool.false by decide] at known
  have first := skip_guarded M b _ singletonCode s known (single_safe M b s)
  have tail := skip_mapped M b 0 (List.range 15) s current (fun i _=>by omega)
  rw [branches_template]
  exact first.concat tail

theorem full_selected_branch (M : Algebra Ext) (b : RegionName→Nat) (s t : State Ext)
    (current : s.regs .nat [] "count"=some (fun _=>16))
    (executed : Trace M b (branchCode 16) s t) :
    Trace M b groupedBranches s t := by
  have known := single_eval M 16 s current
  simp only [show decide (16=1)=Bool.false by decide] at known
  have first := skip_guarded M b _ singletonCode s known (single_safe M b s)
  have tail := skip_mapped M b 16 (List.range 14) s current (fun i inside=>by
    have h := List.mem_range.mp inside
    omega)
  have lastKnown := guard_eval M 16 16 s current
  simp only [decide_true] at lastKnown
  have last := take_guarded M b _ (branchCode 16) s t lastKnown (guard_safe M 16 b s) executed
  rw [branches_template, show (15:Nat)=14+1 from rfl, List.range_succ, List.map_append]
  simpa only [List.map_cons,List.map_nil,List.cons_append,List.singleton_append] using
    first.concat (tail.concat last)

#axiomsClean no_selected_branch
#axiomsClean full_selected_branch
end
end VeriTile.Triton.FP.GroupedMoE.OnG
