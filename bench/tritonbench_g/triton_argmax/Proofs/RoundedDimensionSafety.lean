import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionExecution
import VeriTile.Triton.Float.StructuralSafety

namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
open VeriTile.Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem body_safe (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (O : Region .int)
    (M N K BM BN base row inner cur : Nat) (index64 : Bool) (positive : 0 < BN)
    (current : Fin BM → Ext × Nat) (ready : Ready M N K BM row inner current s)
    (bounds : RegionName → Nat)
    (inputBounds : ∀ i j, i < M → j < N → i*N*K+j*K+inner < bounds X) :
    Safety.traceSafeList (model r plans) bounds (JITDimension.body X O BM BN index64)
      (s.setReg "start_n" .int [] (fun _ => (cur : Int))) := by
  obtain ⟨hM,hN,hK,hk,hm,hv,hi⟩ := ready
  simp [JITDimension.body, JITDimension.rangeBody, JITSource.argmax_kernel_repairedKernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold,
    Safety.safeCompute_unfold, Safety.safeOp_unfold, Safety.safeAddress_unfold,
    Safety.safeMask_unfold, Safety.addressSafe_unfold, Safety.maskActive_unfold,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, ComputeDType.eraseDType,
    model,FP.ScalarReduction.algebra,algebraOf, hM, hN, hK, hk, hm, hv, hi, Rounding.apply,
    TileShape.axisDim, positive, Nat.ne_of_gt positive, TileShape.insertAxisIndex,
    TileShape.eraseAxis, ofFloat, toFloat, bop, numeric, numericLt, numericEq,
    natLt, TileShape.discreteMaximum, TileShape.discreteIntArgMax, Option.bind,-Nat.cast_add,-Nat.cast_mul,← Int.natCast_add,← Int.natCast_mul]
  try simp only [← apply_ite (fun n : Nat => (n : Int)), ← Int.natCast_add, ← Int.natCast_mul, Int.toNat_natCast]
  constructor
  · intro i j hm hn
    exact inputBounds _ _ hm hn
  · intro i hm hn
    exact inputBounds _ _ hm (Int.ofNat_lt.mp hn)

theorem prefix_safe (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (O : Region .int)
    (M N K BM BN base : Nat) (index64 : Bool) (bounds : RegionName → Nat) :
    Safety.traceSafeList (model r plans) bounds
      ((JITSource.argmax_kernel_repairedKernel X O BM BN index64).surfaceBody.take 7) (JITDimension.arguments s M N K base) := by
  cases index64 <;>
    simp [JITSource.argmax_kernel_repairedKernel, ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold,
      Safety.safeCompute_unfold, Safety.safeOp_unfold, Safety.safeAddress_unfold,
      Safety.safeMask_unfold, Safety.addressSafe_unfold, Safety.maskActive_unfold,
      run, step, evalExpr, evalComputeOp, evalOp_unfold,
      model,FP.ScalarReduction.algebra,algebraOf, JITDimension.arguments, ofFloat, toFloat, bop, numeric, numericLt, natLt, IntegerExpr.sameShape,
      integralFloorDiv, integralMod, ComputeDType.eraseDType, Option.bind,-Nat.cast_add,-Nat.cast_mul,← Int.natCast_add,← Int.natCast_mul]

theorem tail_safe (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (O : Region .int)
    (M N K BM BN base row inner : Nat) (index64 : Bool)
    (current : Fin BM → Ext × Nat) (ready : Ready M N K BM row inner current s)
    (bounds : RegionName → Nat)
    (outputBounds : ∀ i : Fin BM, row+i.val < M → (row+i.val)*K+inner < bounds (Region.cast O)) :
    Safety.traceSafeList (model r plans) bounds
      ((JITSource.argmax_kernel_repairedKernel X O BM BN index64).surfaceBody.drop 8) s := by
  obtain ⟨hM,hN,hK,hk,hm,hv,hi⟩ := ready
  simp [JITSource.argmax_kernel_repairedKernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold,
    Safety.safeCompute_unfold, Safety.safeOp_unfold, Safety.safeAddress_unfold,
    Safety.safeMask_unfold, Safety.addressSafe_unfold, Safety.maskActive_unfold,
    run, step, evalExpr, evalComputeOp, evalOp_unfold,
    model,FP.ScalarReduction.algebra,algebraOf, hM, hN, hK, hk, hm, hv, hi, ofFloat, toFloat, bop, numeric,
    numericLt, natLt, ComputeDType.eraseDType, Option.bind, store, Region.cast,-Nat.cast_add,-Nat.cast_mul,← Int.natCast_add,← Int.natCast_mul]
  intro i hm
  exact outputBounds i hm

theorem range_safe (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (O : Region .int)
    (M N K BM BN base row inner cur : Nat) (index64 : Bool) (positive : 0 < BN)
    (current : Fin BM → Ext × Nat) (ready : Ready M N K BM row inner current s)
    (bounds : RegionName → Nat)
    (inputBounds : ∀ i j, i < M → j < N → i*N*K+j*K+inner < bounds X) :
    Safety.rangeIntSafe (model r plans) bounds "start_n" (cur : Int) (N : Int) BN
      (JITDimension.body X O BM BN index64) s := by
  rw [Safety.rangeIntSafe]
  simp only [Nat.ne_of_gt positive, if_false]
  split
  · rename_i active
    refine ⟨body_safe r plans s X O M N K BM BN base row inner cur index64 positive
      current ready bounds inputBounds, ?_⟩
    obtain ⟨t, ran, _, next⟩ := body_run r plans s X O M N K BM BN base row inner cur
      index64 positive current ready
    rw [ran]
    simpa only [← Int.natCast_add] using range_safe r plans t X O M N K BM BN base row inner (cur+BN) index64 positive
      _ next bounds inputBounds
  · trivial
termination_by N-cur
decreasing_by omega

theorem source_safe (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (O : Region .int)
    (M N K BM BN base : Nat) (index64 : Bool) (positive : 0 < BN)
    (bounds : RegionName → Nat)
    (inputBounds : ∀ i j, i < M → j < N →
      i*N*K+j*K+(s.pids 0+base)%K < bounds X)
    (outputBounds : ∀ i : Fin BM, ((s.pids 0+base)/K)*BM+i.val < M →
      (((s.pids 0+base)/K)*BM+i.val)*K+(s.pids 0+base)%K < bounds (Region.cast O)) :
    TraceSafe (model r plans) bounds (JITSource.argmax_kernel_repairedKernel X O BM BN index64) (JITDimension.arguments s M N K base) := by
  obtain ⟨a,ha,ma,ra⟩ := prefix_run r plans s X O M N K BM BN base index64
  obtain ⟨b,hb,mb,rb⟩ := range_run r plans s a ma X O M N K BM BN base
    (((s.pids 0+base)/K)*BM) ((s.pids 0+base)%K) 0 index64 positive _ ra
  let code := (JITSource.argmax_kernel_repairedKernel X O BM BN index64).surfaceBody
  change Safety.traceSafeList (model r plans) bounds code (JITDimension.arguments s M N K base)
  rw [←List.take_append_drop 7 code, Safety.traceSafeList_append]
  refine ⟨prefix_safe r plans s X O M N K BM BN base index64 bounds, ?_⟩
  intro initial ran
  have eq : initial = a := Option.some.inj (ran.symm.trans ha)
  subst initial
  have splitCode : code.drop 7 = [.forRangeInt "start_n" (.constInt 0) (.ref .int [] "N") (.constNat BN) (JITDimension.body X O BM BN index64)] ++ code.drop 8 := rfl
  rw [splitCode, Safety.traceSafeList_append]
  have bound := ra.2.1
  constructor
  · simp only [Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeOp_unfold,evalOp_unfold,bound,true_and]
    refine ⟨range_safe r plans a X O M N K BM BN base (((s.pids 0+base)/K)*BM)
      ((s.pids 0+base)%K) 0 index64 positive _ ra bounds inputBounds, ?_⟩
    cases step (model r plans) (.forRangeInt "start_n" (.constInt 0) (.ref .int [] "N") (.constNat BN)
      (JITDimension.body X O BM BN index64)) a <;> trivial
  · intro last ran
    have eq : last = b := by
      apply Option.some.inj
      simpa only [run, step, evalOp_unfold, bound, bind, pure, Option.bind, ← Int.natCast_zero, hb, Option.bind_some] using ran.symm
    subst last
    exact tail_safe r plans b X O M N K BM BN base (((s.pids 0+base)/K)*BM)
      ((s.pids 0+base)%K) index64 _ rb bounds outputBounds

#axiomsClean source_safe
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
