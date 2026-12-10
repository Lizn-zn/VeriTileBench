import bench.tritonbench_g.rmsnorm_triton.FPEquiv
import bench.tritonbench_g.rmsnorm_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.RmsnormTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RmsnormTriton.KernelGrid
open VeriTile.Bench.TritonBenchG.RmsnormTriton Whole
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def rowAddress (v : Bool) (g : Geometry) : ComputeStmt :=
  .assign .nat [] "offs_m" (.alg (.add .nat .nil
    (if v then .mul .nat .nil (.constNat (g.input.stride 0)) (.ref .nat [] "pid_batch")
     else .mul .nat .nil (.ref .nat [] "pid_batch") (.constNat (g.input.stride 0)))
    (.mul .nat .nil (.ref .nat [] "pid_m") (.constNat (g.input.stride 1)))))

private theorem split_source (v : Bool) (g : Geometry) (B : Nat) :
    (source v g B).surfaceBody = (source Bool.false g B).surfaceBody.take 2 ++
       rowAddress v g :: (source Bool.false g B).surfaceBody.drop 3 := by
  cases v <;> rfl

private theorem row_run (A : Algebra Ext) (g : Geometry) (s : State Ext) :
    step A (rowAddress Bool.false g) s=step A (rowAddress Bool.true g) s := by
  cases h : s.regs .nat [] "pid_batch" <;>
  cases j : s.regs .nat [] "pid_m" <;>
  simp [rowAddress,step,evalExpr,evalComputeOp,evalOp_unfold,h,j,numeric,Option.bind]
  congr 1
  funext i
  simp [FP.Structural.bop,Nat.mul_comm]

theorem same (A : Algebra Ext) (g : Geometry) (B : Nat) (s : State Ext) :
    exec A (source Bool.false g B) s=exec A (source Bool.true g B) s ∧
    ∀ bounds, TraceSafe A bounds (source Bool.false g B) s ↔ TraceSafe A bounds (source Bool.true g B) s := by
  constructor
  · change run A (source Bool.false g B).surfaceBody s=run A (source Bool.true g B).surfaceBody s
    conv_lhs => rw [split_source Bool.false g B]
    conv_rhs => rw [split_source Bool.true g B]
    rw [run_append,run_append]
    simp only [run,row_run]
  · intro bounds
    change Safety.traceSafeList A bounds (source Bool.false g B).surfaceBody s ↔ Safety.traceSafeList A bounds (source Bool.true g B).surfaceBody s
    conv_lhs => rw [split_source Bool.false g B]
    conv_rhs => rw [split_source Bool.true g B]
    rw [Safety.traceSafeList_append,Safety.traceSafeList_append]
    have safe (s : State Ext) : Safety.stepSafe A bounds (rowAddress Bool.false g) s ↔
       Safety.stepSafe A bounds (rowAddress Bool.true g) s := by
      simp [rowAddress,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,and_comm]
    simp only [Safety.traceSafeList_cons,row_run,safe]

private def program (id : Nat × Nat) : LaunchProgram := {pids := (RmsIO.launch id.1 id.2).pids}
private def genericInvocation (v : Bool) (A : Algebra Ext) (g : Geometry) (B : Nat) (id : Nat × Nat) :=
  (program id).on (source v g B) A
private theorem serial (g : Geometry) (B : Nat) (v : Bool) (xs : List (ComputeKernel × LaunchProgram))
    (hs : Serialization [launch (source v g B) g] xs) :
    ∃ ids : List (Nat × Nat),ids.Perm (programGrid g.parameters) ∧
      xs=ids.map fun id=>(source v g B,program id) := by
  apply serialization_mapped (source v g B) (programGrid g.parameters) program
    (fun data=>(data.pids 0,data.pids 1)) (fun id=>by cases id; rfl)
  exact hs
private theorem same_schedule (A : Algebra Ext) (g : Geometry) (B : Nat) (ids : List (Nat × Nat)) (s : State Ext) :
    runSchedule (ids.map (genericInvocation Bool.false A g B)) s =
      runSchedule (ids.map (genericInvocation Bool.true A g B)) s ∧
    ∀ bounds, ScheduleSafe bounds (ids.map (genericInvocation Bool.false A g B)) s ↔
      ScheduleSafe bounds (ids.map (genericInvocation Bool.true A g B)) s :=
  schedule_congruence (genericInvocation Bool.false A g B) (genericInvocation Bool.true A g B)
    (fun id t=>(same A g B ((genericInvocation Bool.false A g B id).initial t)).1)
    (fun id t b=>(same A g B ((genericInvocation Bool.false A g B id).initial t)).2 b) ids s

theorem no_strong_refutation (g : Geometry) (B : Nat) : ¬ ((original g B).pair (candidate g B)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩ := h
  obtain ⟨ids,perm,le⟩ := serial g B Bool.false xs hxs
  let ys := ids.map (fun q=>(source Bool.true g B,program q))
  have hy : Serialization ((candidate g B).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ids.map program,?_,?_⟩
    · exact perm.map program
    · simp [ys,List.map_map,Function.comp_def,launch]
  obtain ⟨_,b,br,o,j,active,ne⟩ := rest ys hy
  have eq : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,le]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (same_schedule _ g B ids s).1
  rw [ar,br] at eq
  cases eq
  exact ne rfl

/-- The declared public FP32 exact cells do not match the real-tagged values
read by `ComputeOp.load .fp32` in the actual source. -/
theorem input_channel_dtype (g : Geometry) (i : Fin (IO.FP.io g).inputs.length) :
    (IO.FP.io g).inputs[i].dtype=.fp32 := by
  unfold IO.FP.io ofAlgorithmAt ofAlgorithm
  rw [Algorithm.get_ofFn]
  rfl

theorem public_input_reads_default (g : Geometry) (vals : (IO.FP.io g).Inputs)
    (initial : State Ext) (bound : (IO.FP.io g).InputCells vals initial)
    (i : Fin (IO.FP.io g).inputs.length) (j : TileIndex ((IO.FP.io g).inputs[i]).shape)
    (active : (IO.FP.io g).inputMask i vals j) :
    (initial.mem (IO.FP.io g).inputs[i].buf ((IO.FP.io g).read i vals j)).read .real =
      defaultValue .real := by
  rw [bound i j active]
  simp only [Cell.read]
  split
  · rename_i h
    have e := input_channel_dtype g i
    rw [h] at e
    contradiction
  · rfl

private def sourceAddress (g : Geometry) (B : Nat) : Op .nat [B] :=
  .add .nat .scalarL (.ref .nat [] "offs_m")
    (.mul .nat .scalarR (.ref .nat [B] "offs_n") (.constNat (g.input.stride 2)))

private def sourceInput (g : Geometry) (B : Nat) : ComputeOp .fp32 [B] :=
  .load .fp32 (.region ⟨"x"⟩ (sourceAddress g B))
    (.maskOther (.ref .bool [B] "x_ptr_mask") ((Op.const 0.0).broadcast [B]))

/-- Locate the actual first-pass X load, rather than an alternate kernel. -/
theorem actual_input_load (v : Bool) (g : Geometry) (B : Nat) :
    (match ((source v g B).surfaceBody[5]? : Option ComputeStmt) with
       | some (ComputeStmt.forRange _ _ _ _ body) => body[2]?
       | _ => none) = some (ComputeStmt.assign .real [B] "x" (.compute (sourceInput g B))) := by
  cases v <;> rfl

/-- The actual FP32 source load is evaluated through a `.real` memory read
before the backend's FP32 load conversion. -/
theorem actual_load_uses_real_cells (A : Algebra Ext) (g : Geometry) (B : Nat) (s : State Ext) :
    evalComputeOp A (sourceInput g B) s = (do
      let v ← evalOp A (some .fp32) (.load .real (.region ⟨"x"⟩ (sourceAddress g B))
        (.maskOther (.ref .bool [B] "x_ptr_mask") ((Op.const 0.0).broadcast [B]))) s
      return fun i=>A.fp32Load (v i)) := rfl

#axiomsClean same
#axiomsClean no_strong_refutation
#axiomsClean input_channel_dtype
#axiomsClean public_input_reads_default
#axiomsClean actual_input_load
#axiomsClean actual_load_uses_real_cells
end
end VeriTile.Bench.Repairs.RmsnormTriton.RoundedFP
