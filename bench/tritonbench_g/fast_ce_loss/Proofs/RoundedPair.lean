import bench.tritonbench_g.fast_ce_loss.FPEquiv
import bench.tritonbench_g.fast_ce_loss.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.StructuralSafety

/-! Actual source congruence for all three source pairs, preserving the signed-address multiplication and access traces. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.ActualPair
open VeriTile Triton FP.Structural KernelSource SourceEquivalence
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

theorem pointer_step (M : Algebra α) (p : Parameters) (s : State α) :
    step M (pointerStep Bool.false p) s = step M (pointerStep Bool.true p) s := by
  simp only [pointerStep, Bool.false_eq_true, ↓reduceIte, step, evalExpr]
  have product : evalOp M none
      (.mul .int .nil (.ref .int [] "row_idx") (.castNatToInt (.constNat p.logitsStride))) s =
    evalOp M none
      (.mul .int .nil (.castNatToInt (.constNat p.logitsStride)) (.ref .int [] "row_idx")) s := by
    change (s.regs .int [] "row_idx" >>= fun x =>
        some (bop Int.mul .nil x (fun _ => (p.logitsStride : Int)))) =
      (s.regs .int [] "row_idx" >>= fun x =>
        some (bop Int.mul .nil (fun _ => (p.logitsStride : Int)) x))
    cases s.regs .int [] "row_idx" with
    | none => rfl
    | some x =>
      apply congrArg some
      funext i
      exact Int.mul_comm _ _
  change ((evalOp M none
      (.mul .int .nil (.ref .int [] "row_idx") (.castNatToInt (.constNat p.logitsStride))) s >>= fun y =>
      some (fun i => (y i).toNat)) >>= fun y =>
      some (bop (fun (q : RegionName × Nat) (n : Nat) => (q.1,q.2+n))
        .nil (fun _ => (p.logits,0)) y)) >>= _ = _
  rw [product]
  rfl

theorem prefix_safe (M : Algebra α) (p : Parameters) (s : State α) (bounds : RegionName→Nat) (v : Bool) :
    Safety.stepSafe M bounds (pointerStep v p) s := by
  cases v <;> simp [pointerStep,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem prefix_run_congr (M : Algebra α) (l : List ComputeStmt) (p : Parameters) (s : State α) :
    run M (l++[pointerStep Bool.false p]) s = run M (l++[pointerStep Bool.true p]) s := by
  rw [run_append,run_append]
  congr 1
  funext t
  simp only [run,pointer_step]

theorem prefix_safe_congr (M : Algebra α) (l : List ComputeStmt) (p : Parameters) (s : State α) (bounds : RegionName→Nat) :
    Safety.traceSafeList M bounds (l++[pointerStep Bool.false p]) s ↔
      Safety.traceSafeList M bounds (l++[pointerStep Bool.true p]) s := by
  rw [Safety.traceSafeList_append,Safety.traceSafeList_append]
  apply and_congr_right
  intro _
  apply forall_congr'
  intro t
  apply imp_congr_right
  intro _
  simp [Safety.traceSafeList_cons,prefix_safe,pointer_step]

theorem congr_body (M : Algebra α) (l tail : List ComputeStmt) (p : Parameters) (s : State α) :
    run M (l++[pointerStep Bool.false p]++tail) s = run M (l++[pointerStep Bool.true p]++tail) s ∧
    ∀ bounds, Safety.traceSafeList M bounds (l++[pointerStep Bool.false p]++tail) s ↔
      Safety.traceSafeList M bounds (l++[pointerStep Bool.true p]++tail) s := by
  constructor
  · rw [run_append M (l++[pointerStep Bool.false p]) tail s,run_append M (l++[pointerStep Bool.true p]) tail s,prefix_run_congr]
  · intro bounds
    rw [Safety.traceSafeList_append M bounds (l++[pointerStep Bool.false p]) tail s,
      Safety.traceSafeList_append M bounds (l++[pointerStep Bool.true p]) tail s,prefix_run_congr]
    exact and_congr (prefix_safe_congr M l p s bounds) Iff.rfl

theorem forward_congr (M : Algebra α) (p : Parameters) (s : State α) :
    FP.Structural.exec M (forward p) s=FP.Structural.exec M (forwardProgram Bool.true p).kernel s ∧
    ∀ bounds, TraceSafe M bounds (forward p) s ↔ TraceSafe M bounds (forwardProgram Bool.true p).kernel s := by
  have original : forward p = (forwardProgram Bool.false p).kernel := by
    rcases p with ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,cap,scale⟩
    cases cap <;> cases scale <;> rfl
  rw [original]
  have eq := congr_body M [rowStep] ((forward p).surfaceBody.drop 2) p s
  constructor
  · change run M (forwardProgram Bool.false p).kernel.surfaceBody s =
      run M (forwardProgram Bool.true p).kernel.surfaceBody s
    rw [SourceEquivalence.forward_split,SourceEquivalence.forward_split]
    exact eq.1
  · intro bounds
    unfold TraceSafe
    rw [SourceEquivalence.forward_split,SourceEquivalence.forward_split]
    exact eq.2 bounds

theorem chunked_congr (M : Algebra α) (p : Parameters) (s : State α) :
    FP.Structural.exec M (chunked p) s=FP.Structural.exec M (chunkedProgram Bool.true p).kernel s ∧
    ∀ bounds, TraceSafe M bounds (chunked p) s ↔ TraceSafe M bounds (chunkedProgram Bool.true p).kernel s := by
  have original : chunked p = (chunkedProgram Bool.false p).kernel := by
    rcases p with ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,cap,scale⟩
    cases cap <;> cases scale <;> rfl
  rw [original]
  have eq := congr_body M [rowStep,axisStep "chunk_idx"] ((chunked p).surfaceBody.drop 3) p s
  constructor
  · change run M (chunkedProgram Bool.false p).kernel.surfaceBody s =
      run M (chunkedProgram Bool.true p).kernel.surfaceBody s
    rw [chunked_split,chunked_split]
    exact eq.1
  · intro bounds
    unfold TraceSafe
    rw [chunked_split,chunked_split]
    exact eq.2 bounds

theorem backward_congr (M : Algebra α) (p : Parameters) (s : State α) :
    FP.Structural.exec M (backward p) s=FP.Structural.exec M (backwardProgram Bool.true p).kernel s ∧
    ∀ bounds, TraceSafe M bounds (backward p) s ↔ TraceSafe M bounds (backwardProgram Bool.true p).kernel s := by
  have original : backward p = (backwardProgram Bool.false p).kernel := by
    rcases p with ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,cap,scale⟩
    cases cap <;> cases scale <;> rfl
  rw [original]
  have eq := congr_body M [rowStep,axisStep "block_idx"] ((backward p).surfaceBody.drop 3) p s
  constructor
  · change run M (backwardProgram Bool.false p).kernel.surfaceBody s =
      run M (backwardProgram Bool.true p).kernel.surfaceBody s
    rw [backward_split,backward_split]
    exact eq.1
  · intro bounds
    unfold TraceSafe
    rw [backward_split,backward_split]
    exact eq.2 bounds

#axiomsClean forward_congr
#axiomsClean chunked_congr
#axiomsClean backward_congr
end
end VeriTile.Bench.Repairs.FastCeLoss.ActualPair
