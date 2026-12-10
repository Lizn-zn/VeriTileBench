import bench.tritonbench_g.chunk_gated_attention.Proofs.RoundedAdd
import bench.tritonbench_g.chunk_gated_attention.Proofs.HSourceFP
namespace VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ChunkGatedAttention
open VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.SourcePair
open VeriTile.Bench.TritonBenchG.ChunkGatedAttention
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

theorem site_step (r : Rounding) (plans : Plans) (c : HostFP.Inner) (s : State Ext) :
    step (model r plans) (site Bool.false c) s=step (model r plans) (site Bool.true c) s := by
  simp only [site,step,Bool.false_eq_true,↓reduceIte,evalExpr,evalComputeOp]
  exact congrArg (fun (e : Option (Values Ext .real [c.BK,c.BV])) =>
    e.bind (fun v=>some (s.setReg "b_h" .real [c.BK,c.BV] v))) (commuted_op r plans c.BK c.BV s _ _)

theorem site_safe (r : Rounding) (plans : Plans) (c : HostFP.Inner) (s : State Ext) (b : RegionBounds) :
    Safety.stepSafe (model r plans) b (site Bool.false c) s ↔
      Safety.stepSafe (model r plans) b (site Bool.true c) s := by
  simp [site,HSourceFP.blockDot,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem arm_pair (r : Rounding) (plans : Plans) (side : Bool) (c : HostFP.Inner) (base : Nat) (s : State Ext) :
    run (model r plans) (arm Bool.false side c base) s=run (model r plans) (arm Bool.true side c base) s ∧
    ∀ b, Safety.traceSafeList (model r plans) b (arm Bool.false side c base) s ↔
      Safety.traceSafeList (model r plans) b (arm Bool.true side c base) s := by
  constructor
  · rw [arm_split Bool.false,arm_split Bool.true]
    simp only [run_append,run,site_step]
  · intro b
    rw [arm_split Bool.false,arm_split Bool.true]
    simp only [Safety.traceSafeList_append,Safety.traceSafeList_cons,site_safe,site_step]

theorem body_pair (r : Rounding) (plans : Plans) (c : HostFP.Inner) (base : Nat) (s : State Ext) :
    run (model r plans) (parts Bool.false c base).body s=run (model r plans) (parts Bool.true c base).body s ∧
    ∀ b, Safety.traceSafeList (model r plans) b (parts Bool.false c base).body s ↔
      Safety.traceSafeList (model r plans) b (parts Bool.true c base).body s := by
  constructor
  · rw [branch_split Bool.false,branch_split Bool.true,run_append,run_append]
    congr 1
    funext t
    simp only [run,step,evalOp_unfold]
    cases h : c.gateK <;> simp [h,Option.bind,pure,bind,(arm_pair r plans Bool.false c base t).1,(arm_pair r plans Bool.true c base t).1]
  · intro b
    rw [branch_split Bool.false,branch_split Bool.true,Safety.traceSafeList_append,Safety.traceSafeList_append]
    apply and_congr_right
    intro _
    apply forall_congr'
    intro t
    apply imp_congr_right
    intro _
    simp only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,implies_true,forall_const,and_true,Safety.stepSafe_unfold]
    cases h : c.gateK <;> simp [h,evalOp_unfold,Safety.safeOp_unfold,(arm_pair r plans Bool.false c base t).2 b,(arm_pair r plans Bool.true c base t).2 b]

theorem range_pair (r : Rounding) (plans : Plans) (c : HostFP.Inner) (base : Nat) (stop : Int) (stride : Nat) :
    ∀ start s, rangeInt (model r plans) "i_t" start stop stride (parts Bool.false c base).body s =
      rangeInt (model r plans) "i_t" start stop stride (parts Bool.true c base).body s ∧
    ∀ b, Safety.rangeIntSafe (model r plans) b "i_t" start stop stride (parts Bool.false c base).body s ↔
      Safety.rangeIntSafe (model r plans) b "i_t" start stop stride (parts Bool.true c base).body s := by
  intro start
  induction start using (measure (fun i : Int=>(stop-i).toNat)).wf.induction with
  | h cur ih =>
    intro s
    by_cases zero : stride=0
    · simp [rangeInt,Safety.rangeIntSafe_unfold,zero]
    by_cases inside : cur < stop
    · have less : (stop-(cur+stride : Int)).toNat < (stop-cur).toNat := by omega
      have next:=ih (cur+stride) less
      constructor
      · rw [rangeInt,rangeInt]
        simp only [zero,if_false,inside,if_true,(body_pair r plans c base _).1]
        cases h : run (model r plans) (parts Bool.true c base).body (s.setReg "i_t" .int [] (fun _=>cur)) with
        | none=>rfl
        | some t=>exact (next t).1
      · intro b
        rw [Safety.rangeIntSafe_unfold,Safety.rangeIntSafe_unfold]
        simp only [zero,if_false,inside,if_true,(body_pair r plans c base _).1,(body_pair r plans c base _).2 b]
        cases h : run (model r plans) (parts Bool.true c base).body (s.setReg "i_t" .int [] (fun _=>cur)) with
        | none=>rfl
        | some t=>exact and_congr Iff.rfl ((next t).2 b)
    · simp [rangeInt,Safety.rangeIntSafe_unfold,zero,inside]

theorem inner_pair (r : Rounding) (plans : Plans) (c : HostFP.Inner) (base : Nat) (s : State Ext) :
    FP.Structural.exec (model r plans) (innerSource Bool.false c base) s = FP.Structural.exec (model r plans) (innerSource Bool.true c base) s ∧
    ∀ b, TraceSafe (model r plans) b (innerSource Bool.false c base) s ↔ TraceSafe (model r plans) b (innerSource Bool.true c base) s := by
  have e (t : State Ext) := (range_pair r plans c base (c.NT:Int) 1 0 t)
  have middle : ∀ t, step (model r plans) (.forRangeInt "i_t" (.castNatToInt (.constNat 0)) (.castNatToInt (.constNat c.NT)) (.castIntToNat (.castNatToInt (.constNat 1))) (parts Bool.false c base).body) t =
      step (model r plans) (.forRangeInt "i_t" (.castNatToInt (.constNat 0)) (.castNatToInt (.constNat c.NT)) (.castIntToNat (.castNatToInt (.constNat 1))) (parts Bool.true c base).body) t := by
    intro t
    simpa [step,evalOp_unfold,Option.bind,pure,bind] using (e t).1
  have smiddle (b : RegionBounds) : ∀ t, Safety.stepSafe (model r plans) b (.forRangeInt "i_t" (.castNatToInt (.constNat 0)) (.castNatToInt (.constNat c.NT)) (.castIntToNat (.castNatToInt (.constNat 1))) (parts Bool.false c base).body) t ↔
      Safety.stepSafe (model r plans) b (.forRangeInt "i_t" (.castNatToInt (.constNat 0)) (.castNatToInt (.constNat c.NT)) (.castIntToNat (.castNatToInt (.constNat 1))) (parts Bool.true c base).body) t := by
    intro t
    simpa [Safety.stepSafe_unfold,Safety.safeOp_unfold,evalOp_unfold,Option.bind,pure,bind] using (e t).2 b
  constructor
  · change run (model r plans) (innerSource Bool.false c base).surfaceBody s=run (model r plans) (innerSource Bool.true c base).surfaceBody s
    rw [inner_split Bool.false,inner_split Bool.true]
    simp only [run_append,run,middle]
  · intro b
    unfold TraceSafe
    rw [inner_split Bool.false,inner_split Bool.true]
    simp only [List.append_assoc,List.cons_append,List.nil_append,Safety.traceSafeList_append,Safety.traceSafeList_cons,middle,smiddle]

#axiomsClean inner_pair
end
end VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
