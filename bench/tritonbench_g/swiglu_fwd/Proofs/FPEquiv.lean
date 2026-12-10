import bench.tritonbench_g.swiglu_fwd.FPEquiv
import bench.tritonbench_g.swiglu_fwd.Proofs.LegacyFPEquiv
import bench.tritonbench_g.swiglu_fwd.Proofs.SourceSafety
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.SwigluFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.SwigluFwd.Whole
open VeriTile.Bench.TritonBenchG.SwigluFwd.FPProof
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private theorem same_run (M : Algebra Ext) (c : Layout) (B : Nat) (s : State Ext) :
    exec M (_swiglu_fwd_kernel c.X c.Y c.OUT c.sx c.sy c.so c.cols B) s =
      exec M (_swiglu_fwd_kernel_index_commutedKernel c.X c.Y c.OUT c.sx c.sy c.so c.cols B) s := by
  change run M (sourcePrefix Bool.false c.X c.Y c.OUT c.sx c.sy c.so B ++
      (_swiglu_fwd_kernel c.X c.Y c.OUT c.sx c.sy c.so c.cols B).surfaceBody.drop 5) s =
    run M (sourcePrefix Bool.true c.X c.Y c.OUT c.sx c.sy c.so B ++
      (_swiglu_fwd_kernel c.X c.Y c.OUT c.sx c.sy c.so c.cols B).surfaceBody.drop 5) s
  rw [run_append,run_append]
  congr 1
  have cm (a b : Nat) :
      (bop (fun x y : Nat => x*y) Broadcast.nil (fun _ => a) (fun _ => b)) =
      (bop (fun x y : Nat => x*y) Broadcast.nil (fun _ => b) (fun _ => a)) := by
    funext i
    exact Nat.mul_comm a b
  simp [sourcePrefix,base,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,numeric,bop,Region.cast]
  rw [cm (s.pids 0) c.sx, cm (s.pids 0) c.sy, cm (s.pids 0) c.so]

private theorem candidate_safe (M : Algebra Ext) (c : Layout)
    (B row tile : Nat) (s : State Ext) (bounds : RegionBounds)
    (inputX : ∀ j : Fin B, tile*B+j.val<c.cols → row*c.sx+(tile*B+j.val)<bounds c.X)
    (inputY : ∀ j : Fin B, tile*B+j.val<c.cols → row*c.sy+(tile*B+j.val)<bounds c.Y)
    (output : ∀ j : Fin B, tile*B+j.val<c.cols → row*c.so+(tile*B+j.val)<bounds c.OUT) :
    TraceSafe M bounds (_swiglu_fwd_kernel_index_commutedKernel c.X c.Y c.OUT c.sx c.sy c.so c.cols B)
      (tileState M c B row tile s) := by
  simp (maxSteps := 1400000) [TraceSafe,_swiglu_fwd_kernel_index_commutedKernel,
    ComputeKernel.surfaceBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,store,
    Option.bind,ComputeDType.eraseDType,numeric,bop,natLt,
    tileState,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    Nat.add_assoc]
  simpa only [Nat.mul_comm] using And.intro inputX (And.intro inputY output)

/-- The one selected program with both row/tile IDs: exact integer indexing
changes, all numerical operations and both input snapshots stay unchanged. -/
specification equivalence (c : Layout) (B row tile : Nat) (R : Rules) :
    original c B row tile ≡[R] candidate c B row tile := by
  apply RoundedKernelPair.of_one_program R.assumptions (original c B row tile) (candidate c B row tile) rfl rfl rfl
  intro M allowed vals dom bounds hb s _cells
  change (KernelPublic.io M id id c B row tile).InBounds bounds vals at hb
  have hx : ∀ j : Fin B, tile*B+j.val<c.cols → row*c.sx+(tile*B+j.val)<bounds c.X :=
    fun j h => hb.2.1 0 (j,()) h
  have hy : ∀ j : Fin B, tile*B+j.val<c.cols → row*c.sy+(tile*B+j.val)<bounds c.Y :=
    fun j h => hb.2.1 1 (j,()) h
  have ho : ∀ j : Fin B, tile*B+j.val<c.cols → row*c.so+(tile*B+j.val)<bounds c.OUT :=
    fun j h => hb.2.2.1 0 (j,()) h
  obtain ⟨final,run,values,frame⟩ := KernelProof.run M c B row tile s
  have cs := (same_run M c B (tileState M c B row tile s)).symm.trans run
  have framed : (IO.FP.io c B row tile).Frame vals s final := by
    intro r off outside
    apply frame r off
    by_cases eq : r=c.OUT
    · right
      intro j active he
      let port : Fin (IO.FP.io c B row tile).outputs.length := ⟨0, by change 0 < 1; decide⟩
      have h := outside.1 port j (show (IO.FP.io c B row tile).outputMask port vals j from active)
      change r ≠ c.OUT ∨ off ≠ row*c.so+(tile*B+j.1.val) at h
      exact h.elim (fun hn => hn eq) (fun hn => hn he)
    · exact Or.inl eq
  refine ⟨?_,?_,final,final,?_,?_,fun _ _ _ => rfl,framed,framed⟩
  · change ScheduleSafe bounds [_] s
    rw [scheduleSafe_singleton]
    exact KernelProof.trace_safe M c B row tile s bounds hx hy ho
  · change ScheduleSafe bounds [_] s
    rw [scheduleSafe_singleton]
    exact candidate_safe M c B row tile s bounds hx hy ho
  · change runSchedule [_] s = some final
    rw [runSchedule_singleton]; exact run
  · change runSchedule [_] s = some final
    rw [runSchedule_singleton]; exact cs

theorem legal_inputs (c : Layout) (B row tile : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io c B row tile).Inputs,
      IO.FP.admissible c B row tile vals ∧ StandardInputs (IO.FP.io c B row tile) vals ∧
      ∃ bounds s, (IO.FP.io c B row tile).InBounds bounds vals ∧
        (IO.FP.io c B row tile).InputCells vals s := by
  classical
  let vals : (IO.FP.io c B row tile).Inputs := fun i _ => defaultValue (IO.FP.io c B row tile).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let cap := row*c.sx+row*c.sy+row*c.so+tile*B+B+1
  let bounds (r : RegionName) := if r ∈ (IO.FP.io c B row tile).buffers then cap else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 2 at i
      fin_cases i
      · change row*c.sx+(tile*B+j.1.val) < bounds c.X
        have h := j.1.isLt
        simp [bounds, IO.FP.io, windows, KernelPublic.io, cap]
        omega
      · change row*c.sy+(tile*B+j.1.val) < bounds c.Y
        have h := j.1.isLt
        simp [bounds, IO.FP.io, windows, KernelPublic.io, cap]
        omega
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change row*c.so+(tile*B+j.1.val) < bounds c.OUT
      have h := j.1.isLt
      simp [bounds, IO.FP.io, windows, KernelPublic.io, cap]
      omega
    · intro i; exact i.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.SwigluFwd.RoundedFP
