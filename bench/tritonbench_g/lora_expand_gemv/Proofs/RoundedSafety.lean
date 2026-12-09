import bench.tritonbench_g.lora_expand_gemv.Proofs.RoundedExecution
import VeriTile.Triton.Float.StructuralSafetyLoops
namespace VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.ActualSafety
open VeriTile Triton FP.Structural FPValue Actual
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem range_one {α : Type} [Inhabited α] (M : Algebra α) (body : List ComputeStmt) (s : State α) :
    range M "n" 0 1 256 body s = run M body (s.setReg "n" .nat [] (fun _=>0)) := by
  rw [range.eq_1]
  simp only [show (256:Nat)≠0 by decide,if_false,show (0:Nat)<1 by decide,if_true]
  cases h : run M body (s.setReg "n" .nat [] (fun _=>0)) with
  | none => rfl
  | some t =>
    change range M "n" 256 1 256 body t = some t
    rw [range.eq_1]
    simp

theorem source_safe {α : Type} [Inhabited α] (p : Ports α) (g : Geometry) (s : State α)
    (positive : 0<g.N) (bounds : RegionName→Nat)
    (valid : (s.mem "I" (s.pids 1)).read .int=-1 ∨ 0≤(s.mem "I" (s.pids 1)).read .int)
    (hi : s.pids 1<bounds "I")
    (hx : (s.mem "I" (s.pids 1)).read .int≠-1 → ∀ k : Fin g.block,
      g.even=Bool.true ∨ k.val<g.K → xoff g (s.pids 1) k.val<bounds "X")
    (hw : (s.mem "I" (s.pids 1)).read .int≠-1 → ∀ k : Fin g.block,
      k.val<g.K → woff g ((s.mem "I" (s.pids 1)).read .int).toNat (s.pids 0) k.val<bounds "W")
    (hy : (s.mem "I" (s.pids 1)).read .int≠-1 → yoff g (s.pids 1) (s.pids 0)<bounds "Y") :
    TraceSafe p.model bounds (source .singleHalf .single g.parameters) s := by
  have sourceEq : source .singleHalf .single g.parameters =
      VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_kernel .single .half .single .i64
      "X" "W" "Y" "I" g.N g.K g.xm g.xk g.l0 g.wn g.wk g.ym g.yn 256 g.block g.N g.even g.add Bool.true := rfl
  rw [sourceEq]
  have one := length_one g positive
  change (g.N+g.N-1)/g.N=1 at one
  have hb : (s.mem "I" (s.pids 1)).read .int≠-1 →
      ((g.l0:Int)*(s.mem "I" (s.pids 1)).read .int+(s.pids 0:Int)*g.wn).toNat=
          ((s.mem "I" (s.pids 1)).read .int).toNat*g.l0+s.pids 0*g.wn :=
    fun active=>Actual.signed_weight_base g _ _ (valid.resolve_left active)
  cases he : g.even <;> cases ha : g.add
  all_goals
    by_cases skipped : (s.mem "I" (s.pids 1)).read .int=-1
    all_goals
      simp (maxSteps := 1500000) [TraceSafe,ComputeKernel.surfaceBody,
        VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_kernel,
        Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
        Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
        Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,Safety.rangeSafe_unfold,range_one,
        run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,numeric,
        bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,FloatDType.numericDType,
        FloatDType.toTileDType,Region.cast,Option.bind,State.setReg,he,ha,one,skipped,hi,
        p.sum_support,hb,Nat.add_assoc]
    all_goals
      simp only [xoff,woff,yoff] at hx hw hy
    all_goals repeat' constructor
    all_goals intros
    all_goals try first
      | exact hx skipped _ (.inr (by assumption))
      | exact hx skipped _ (.inl he)
      | exact hy skipped
      | have hz : (‹Fin 256›).val=0 := by omega
        simpa [hz] using hy skipped
      | have hz : (‹Fin 256›).val=0 := by omega
        simpa [hz,Nat.mul_comm,Nat.add_assoc] using hw skipped ‹Fin g.block› (by assumption)

#axiomsClean source_safe
end
end VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.ActualSafety
