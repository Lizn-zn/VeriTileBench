import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.RoundedSafety
import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.FPExecution
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPProgram
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

theorem pointer_safe (M : Algebra Ext) (h : Call) (c : Config) (b : RegionBounds) (u : State Ext) :
    Safety.stepSafe M b (.assign .ptr [c.BT] "p_s" (.alg (pointerOp h c h.input h.inputStrides))) u ∧
    Safety.stepSafe M b (.assign .ptr [c.BT] "p_s" (.alg (Rewrite.candidatePointer h c))) u := by
  simp [Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,pointerOp,baseOp,
    Rewrite.candidatePointer,Rewrite.candidateBase,Op.tritonDiv,Op.tritonMod,Op.truncDiv,Op.truncMod]

theorem body_safe (M : Algebra Ext) (h : Call) (c : Config) (b : RegionBounds) (u : State Ext) :
    Safety.traceSafeList M b (loopBody h c) u ↔ Safety.traceSafeList M b (Rewrite.candidateBody h c) u := by
  conv_lhs => rw [Rewrite.source_split h c]
  unfold Rewrite.candidateBody
  simp only [Safety.traceSafeList_append,Safety.traceSafeList_cons,Rewrite.pointer_step,
    (pointer_safe M h c b _).1,(pointer_safe M h c b _).2,true_and]

theorem range_safe_pair (M : Algebra Ext) (h : Call) (c : Config) (b : RegionBounds)
    (stop : Int) (stride : Nat) (start : Int) (s : State Ext) :
    Safety.rangeIntSafe M b "__rev_i_t" start stop stride (loopBody h c) s ↔
      Safety.rangeIntSafe M b "__rev_i_t" start stop stride (Rewrite.candidateBody h c) s := by
  by_cases hz : stride=0
  · simp [Safety.rangeIntSafe_unfold,hz]
  by_cases hl : start<stop
  · rw [Safety.rangeIntSafe_unfold,Safety.rangeIntSafe_unfold]
    simp only [hz,if_false,hl,if_true,Rewrite.body_equiv,body_safe]
    cases he : run M (Rewrite.candidateBody h c) (s.setReg "__rev_i_t" .int [] (fun _=>start))
    · rfl
    · exact and_congr Iff.rfl (range_safe_pair M h c b stop stride (start+stride) _)
  · simp [Safety.rangeIntSafe_unfold,hz,hl]
termination_by (stop-start).toNat
decreasing_by omega

theorem source_safe_pair (M : Algebra Ext) (h : Call) (c : Config) (b : RegionBounds) (u : State Ext) :
    TraceSafe M b (Kernels.chunk_global_reversed_cumsum_scalar_kernel h c) u ↔
      TraceSafe M b (Kernels.chunk_global_reversed_cumsum_scalar_kernel_index_commutedKernel h c) u := by
  unfold TraceSafe
  rw [source_body,Rewrite.candidate_source,body,Safety.traceSafeList_append,Safety.traceSafeList_append]
  apply and_congr Iff.rfl
  apply forall_congr'
  intro t
  apply imp_congr_right
  intro ht
  simp only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,implies_true,forall_const,and_true,statement,Safety.stepSafe_unfold]
  cases evalOp M none (loopStart h c) t <;> simp [evalOp_unfold,range_safe_pair]

theorem range_complete (r : Rounding) (plans : Plans) (h : Call) (c : Config)
    (row : Nat) (remaining : Nat) (hin : remaining≤Geometry.chunks h c)
    (s : State Ext)
    (hr : s.regs .int [] "i_bh"=some (fun _=>(row:Int)))
    (ha : ∃ acc, s.regs .real [] "b_z"=some (fun _=>acc))
    (bounds : RegionBounds)
    (read : ∀ t,t<h.T → h.inputStrides.address h.H row t<bounds h.input)
    (write : ∀ t,t<h.T → h.outputStrides.address h.H row t<bounds h.output) :
    ∃ t, rangeInt (model r plans) "__rev_i_t" (1-(remaining:Int)) 1 1 (loopBody h c) s=some t ∧
      Safety.rangeIntSafe (model r plans) bounds "__rev_i_t" (1-(remaining:Int)) 1 1 (loopBody h c) s ∧
      FPMemory.Frame h row s t := by
  induction remaining generalizing s with
  | zero =>
    refine ⟨s,?_,?_,fun _ _ _=>rfl⟩
    · rw [rangeInt]; simp
    · rw [Safety.rangeIntSafe_unfold]; simp
  | succ q ih =>
    have pos : 0<c.BT := by
      by_contra no
      have zz : c.BT=0 := by omega
      simp [Geometry.chunks,zz] at hin
    have start : q*c.BT<h.T := Geometry.chunk_start h c pos q (by omega)
    obtain ⟨acc,hacc⟩:=ha
    obtain ⟨u,ran,hu,hcarry,frame⟩:=iteration r plans h c row q s acc hr hacc start
    have safe := iteration_safe r plans h c row q s acc hr hacc start bounds read write
    obtain ⟨t,rt,st,ft⟩:=ih (by omega) u hu hcarry
    have before : (1-(q.succ:Nat):Int)=-(q:Int) := by omega
    have next : -(q:Int)+1=1-(q:Int) := by omega
    have lt : -(q:Int)<1 := by omega
    refine ⟨t,?_,?_,?_⟩
    · rw [show (1-(q.succ:ℕ):Int)=-(q:Int) from before,rangeInt]
      simp only [one_ne_zero,if_false,lt,if_true,ran,Option.bind_some,Int.natCast_one,next]
      exact rt
    · rw [show (1-(q.succ:ℕ):Int)=-(q:Int) from before,Safety.rangeIntSafe_unfold]
      simp only [one_ne_zero,if_false,lt,if_true,ran,Int.natCast_one,next]
      exact ⟨safe,st⟩
    · intro rg off outside
      exact (frame rg off outside).trans (ft rg off outside)

theorem kernel_complete (r : Rounding) (plans : Plans) (h : Call) (c : Config) (row : Nat)
    (s : State Ext) (hr : s.pids 0=row) (bounds : RegionBounds)
    (read : ∀ t,t<h.T → h.inputStrides.address h.H row t<bounds h.input)
    (write : ∀ t,t<h.T → h.outputStrides.address h.H row t<bounds h.output) :
    ∃ t, FP.Structural.exec (model r plans) (Kernels.chunk_global_reversed_cumsum_scalar_kernel h c) s=some t ∧
      TraceSafe (model r plans) bounds (Kernels.chunk_global_reversed_cumsum_scalar_kernel h c) s ∧
      FPMemory.Frame h row s t := by
  let M:=model r plans
  let i:=FPExecution.initial M s
  have init : run M initCode s=some i := by
    simp [initCode,run,step,evalExpr,evalComputeOp,evalOp_unfold,FPExecution.initial,Option.bind]
    rfl
  have isafe : Safety.traceSafeList M bounds initCode s := by
    simp [initCode,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind]
  have hh : i.regs .int [] "i_bh"=some (fun _=>(row:Int)) := by simp [i,FPExecution.initial,hr]
  have ha : ∃ acc, i.regs .real [] "b_z"=some (fun _=>acc) := ⟨M.literal (some .fp32) .real 0,rfl⟩
  obtain ⟨t,ran,safe,frame⟩:=range_complete r plans h c row (Geometry.chunks h c) le_rfl i hh ha bounds read write
  refine ⟨t,?_,?_,frame⟩
  · change run M (Kernels.chunk_global_reversed_cumsum_scalar_kernel h c).surfaceBody s=some t
    rw [source_body,body,run_append,init]
    simp only [Option.bind_some,run,FPExecution.statement_eval]
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ran
  · unfold TraceSafe
    rw [source_body,body,Safety.traceSafeList_append]
    refine ⟨isafe,?_⟩
    intro v hv
    rw [init] at hv
    cases hv
    apply Safety.traceSafeList_cons_intro ?_ (fun _ _=>Safety.traceSafeList_nil _ _ _)
    simp only [statement,Safety.stepSafe_unfold,Safety.safeOp_unfold,loopStart,countOp,evalOp_unfold,
      numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,Geometry.chunks,bind,pure,Option.bind,Option.pure_def,true_and]
    convert safe using 1 <;> simp only [Geometry.chunks,Int.ofNat_eq_natCast] <;> omega

#axiomsClean source_safe_pair
#axiomsClean kernel_complete
end
end VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
