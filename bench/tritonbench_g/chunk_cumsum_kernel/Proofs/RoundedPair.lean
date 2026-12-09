import bench.tritonbench_g.chunk_cumsum_kernel.Proofs.RoundedExecution
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.Exact
import bench.support.FP.Rounded.StrictLaunches

/-! Instantiate the legacy local operations with the actual typed scan and sum plan; prove complete source equality by strict extended-real addition commutativity and finite loop induction. -/

namespace VeriTile.Bench.Repairs.ChunkCumsumKernel.Actual
open VeriTile Triton FP.Structural FP.ProfiledRewrite FPRow RoundedExt
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def AddComm (M : Algebra Ext) : Prop :=
  ∀ a b, M.binary (some .fp32) .real .add a b = M.binary (some .fp32) .real .add b a

def ports (r : Rounding) (plans : Plans) : FPRow.Ops Ext where
  scalar := RoundedKernelPair.backend r plans
  scan := fun p {_} op ax dir xs => scanValues r p plans.scans op ax dir xs
  sum := fun p dtype {shape} ax keepDims xs i =>
    ofFloat dtype (treeSum r p dtype none
      (fun k => toFloat dtype (axisLanes shape ax keepDims xs i k))
      (plans.sums p shape ax keepDims i).tree)

theorem ports_backend (r : Rounding) (plans : Plans) :
    (ports r plans).algebra = RoundedKernelPair.backend r plans := rfl

def Good (M : Algebra Ext) : Prop := ∃ ops : FPRow.Ops Ext, ops.algebra=M ∧ AddComm M

theorem good_rounded (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) := by
  refine ⟨ports r plans,ports_backend r plans,?_⟩
  intro x y
  change r.apply none (some .fp32) .real (x.add y)=r.apply none (some .fp32) .real (y.add x)
  have eq : x.add y=y.add x := by cases x <;> cases y <;> simp [Ext.add,add_comm]
  rw [eq]

theorem body_eq (ops : FPRow.Ops Ext) (comm : AddComm ops.algebra)
    (input output : RegionName) (T BT pid index : Nat) (s : State Ext)
    (ready : FPRow.Ready pid s) :
    run ops.algebra (FPIndexBridge.parts input output T BT).body
      (s.setReg "i_t" .int [] (fun _ => (index:Int))) =
    run ops.algebra (Rewrite.candidateParts input output T BT).body
      (s.setReg "i_t" .int [] (fun _ => (index:Int))) := by
  obtain ⟨hp,hz⟩ := ready
  obtain ⟨carry,hz⟩ := Option.isSome_iff_exists.mp hz
  simp (config := {maxSteps := 400000}) [FPIndexBridge.parts,FPRow.parts,Rewrite.candidateParts,
    chunk_global_cumsum_scalar_kernel_repairedKernel,chunk_global_cumsum_scalar_kernel_sum_leftKernel,
    ComputeKernel.surfaceBody,Source.intRange?,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,FP.Structural.store,Option.bind,FPRow.Ops.algebra,ComputeDType.eraseDType,
    numeric,numericLt,bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,hp,hz,TileShape.indexToList]
  have hc (a b : Values Ext .real []) :
      bop (ops.scalar.binary (some .fp32) .real .add) Broadcast.nil a b =
      bop (ops.scalar.binary (some .fp32) .real .add) Broadcast.nil b a := by
    funext i
    exact comm _ _
  rw [hc carry]

theorem loop_eq (ops : FPRow.Ops Ext) (comm : AddComm ops.algebra)
    (input output : RegionName) (T BT pid q stop : Nat) (s : State Ext)
    (ready : FPRow.Ready pid s) :
    rangeInt ops.algebra "i_t" q stop 1 (FPIndexBridge.parts input output T BT).body s=
    rangeInt ops.algebra "i_t" q stop 1 (Rewrite.candidateParts input output T BT).body s := by
  have aux : ∀ fuel q (s : State Ext), stop-q=fuel → FPRow.Ready pid s →
      rangeInt ops.algebra "i_t" q stop 1 (FPIndexBridge.parts input output T BT).body s=
      rangeInt ops.algebra "i_t" q stop 1 (Rewrite.candidateParts input output T BT).body s := by
    intro fuel
    induction fuel with
    | zero =>
      intro q s eq ready
      have active : ¬ (q:Int)<(stop:Int) := by omega
      rw [rangeInt.eq_1 ops.algebra "i_t" q stop 1 (FPIndexBridge.parts input output T BT).body s,
          rangeInt.eq_1 ops.algebra "i_t" q stop 1 (Rewrite.candidateParts input output T BT).body s]
      simp only [if_neg (by decide : (1:Nat)≠0),if_neg active]
    | succ fuel ih =>
      intro q s eq ready
      have active : q<stop := by omega
      have activeInt : (q:Int)<(stop:Int) := by exact_mod_cast active
      obtain ⟨u,ran,ready',_⟩ := Actual.body ops input output T BT pid s ready q
      have other := (body_eq ops comm input output T BT pid q s ready).symm.trans ran
      rw [rangeInt.eq_1 ops.algebra "i_t" q stop 1 (FPIndexBridge.parts input output T BT).body s,
          rangeInt.eq_1 ops.algebra "i_t" q stop 1 (Rewrite.candidateParts input output T BT).body s]
      simp only [if_neg (by decide : (1:Nat)≠0),if_pos activeInt,ran,other,bind,Option.bind_some]
      change rangeInt ops.algebra "i_t" ((q:Int)+1) stop 1 (FPIndexBridge.parts input output T BT).body u=
        rangeInt ops.algebra "i_t" ((q:Int)+1) stop 1 (Rewrite.candidateParts input output T BT).body u
      have he : (q:Int)+1=((q+1:Nat):Int) := by omega
      rw [he]
      exact ih (q+1) u (by omega) ready'
  exact aux _ q s rfl ready

theorem execution_eq (ops : FPRow.Ops Ext) (comm : AddComm ops.algebra)
    (input output : RegionName) (T BT : Nat) (s : State Ext) :
    FP.Structural.exec ops.algebra (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T BT) s =
    FP.Structural.exec ops.algebra (chunk_global_cumsum_scalar_kernel_sum_leftKernel .fp32 .fp32 input output T BT) s := by
  obtain ⟨first,pre,ready,_⟩ := Actual.prelude ops input output T BT s
  change run ops.algebra (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T BT).surfaceBody s =
    run ops.algebra (chunk_global_cumsum_scalar_kernel_sum_leftKernel .fp32 .fp32 input output T BT).surfaceBody s
  rw [FPRow.split_source,Rewrite.candidate_split,run_append,run_append,pre]
  simp only [Option.bind_some,run]
  have steps : step ops.algebra (.forRangeInt "i_t" (FPIndexBridge.parts input output T BT).start
      (FPIndexBridge.parts input output T BT).stop (FPIndexBridge.parts input output T BT).stride
      (FPIndexBridge.parts input output T BT).body) first =
      step ops.algebra (.forRangeInt "i_t" (FPIndexBridge.parts input output T BT).start
      (FPIndexBridge.parts input output T BT).stop (FPIndexBridge.parts input output T BT).stride
      (Rewrite.candidateParts input output T BT).body) first := by
    simp only [step]
    change rangeInt ops.algebra "i_t" 0 (((T+BT-1)/BT : Nat):Int) 1
      (FPIndexBridge.parts input output T BT).body first =
      rangeInt ops.algebra "i_t" 0 (((T+BT-1)/BT : Nat):Int) 1
      (Rewrite.candidateParts input output T BT).body first
    exact loop_eq ops comm input output T BT (s.pids 0) 0 ((T+BT-1)/BT) first ready
  rw [steps]

#axiomsClean good_rounded
#axiomsClean body_eq
#axiomsClean execution_eq
end
end VeriTile.Bench.Repairs.ChunkCumsumKernel.Actual
