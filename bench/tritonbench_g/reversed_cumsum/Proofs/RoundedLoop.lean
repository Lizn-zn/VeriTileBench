import bench.tritonbench_g.reversed_cumsum.Proofs.RoundedSafety
namespace VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPProgram IndexProgram
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem prefix_safe (M : Algebra Ext) (h : Call) (c : Config) (bounds : RegionBounds) (s : State Ext) :
    Safety.traceSafeList M bounds ((Kernels.chunk_global_reversed_cumsum_vector_kernel h c).surfaceBody.take 4) s ∧
    Safety.traceSafeList M bounds ((Kernels.chunk_global_reversed_cumsum_vector_kernel_compare_rightKernel h c).surfaceBody.take 4) s := by
  simp [Kernels.chunk_global_reversed_cumsum_vector_kernel,Kernels.chunk_global_reversed_cumsum_vector_kernel_compare_rightKernel,
    ComputeKernel.surfaceBody,List.take,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,natLe,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind]

theorem source_safe_pair (M : Algebra Ext) (h : Call) (c : Config) (b : RegionBounds) (u : State Ext) :
    TraceSafe M b (Kernels.chunk_global_reversed_cumsum_vector_kernel h c) u ↔
      TraceSafe M b (Kernels.chunk_global_reversed_cumsum_vector_kernel_compare_rightKernel h c) u := by
  unfold TraceSafe
  conv_lhs => rw [←List.take_append_drop 4 (Kernels.chunk_global_reversed_cumsum_vector_kernel h c).surfaceBody]
  conv_rhs => rw [←List.take_append_drop 4 (Kernels.chunk_global_reversed_cumsum_vector_kernel_compare_rightKernel h c).surfaceBody]
  simp only [Safety.traceSafeList_append,Rewrite.prefix_run,Rewrite.common_suffix,(prefix_safe M h c b u).1,(prefix_safe M h c b u).2,true_and]

theorem range_complete (r : Rounding) (plans : Plans) (h : Call) (c : Config)
    (row f : Nat) (remaining : Nat) (hin : remaining≤Geometry.chunks h c)
    (s : State Ext) (tri : Values Ext .real [c.BT,c.BT])
    (hr : s.regs .int [] "i_bh"=some (fun _=>(row:Int)))
    (hf : s.regs .int [] "i_s"=some (fun _=>(f:Int)))
    (hm : s.regs .real [c.BT,c.BT] "m_s"=some tri)
    (ha : ∃ acc, s.regs .real [BS] "b_z"=some acc)
    (bounds : RegionBounds)
    (read : ∀ t (j : Fin BS), t<h.T → f*BS+j.val<h.S → Geometry.address h row t (f*BS+j.val)<bounds h.input)
    (write : ∀ t (j : Fin BS), t<h.T → f*BS+j.val<h.S → Geometry.address h row t (f*BS+j.val)<bounds h.output) :
    ∃ t, rangeInt (model r plans) "__rev_i_t" (1-(remaining:Int)) 1 1 (loopBody h c) s=some t ∧
      Safety.rangeIntSafe (model r plans) bounds "__rev_i_t" (1-(remaining:Int)) 1 1 (loopBody h c) s ∧
      Frame h row f s t := by
  induction remaining generalizing s with
  | zero =>
    refine ⟨s,?_,?_,fun _ _ _=>rfl⟩
    · rw [rangeInt];simp
    · rw [Safety.rangeIntSafe_unfold];simp
  | succ q ih =>
    have pos : 0<c.BT := by
      by_contra no
      have zz : c.BT=0 := by omega
      simp [Geometry.chunks,ReversedCumsumScalar.Geometry.chunks,zz] at hin
    have start : q*c.BT<h.T := Geometry.chunk_start h c pos q (by omega)
    obtain ⟨acc,hacc⟩:=ha
    obtain ⟨u,ran,hu,hf',hm',hcarry,frame⟩:=iteration r plans h c row f q s acc tri hr hf hacc hm start
    have safe := iteration_safe r plans h c row f q s acc tri hr hf hacc hm start bounds read write
    obtain ⟨t,rt,st,ft⟩:=ih (by omega) u hu hf' hm' hcarry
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

theorem init_complete (M : Algebra Ext) (h : Call) (c : Config) (bounds : RegionBounds) (s : State Ext) :
    ∃ t, run M (initCode c) s=some t ∧
      t.regs .int [] "i_bh"=some (fun _=>(s.pids 1:Int)) ∧
      t.regs .int [] "i_s"=some (fun _=>(s.pids 0:Int)) ∧
      (∃ tri,t.regs .real [c.BT,c.BT] "m_s"=some tri) ∧
      (∃ acc,t.regs .real [BS] "b_z"=some acc) ∧ t.mem=s.mem := by
  simp [initCode,triOp,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,bind,pure,Option.pure_def,
    State.setReg_same,State.setReg_ne_name,State.setReg_mem,ComputeDType.eraseDType,natLe]

theorem kernel_complete (r : Rounding) (plans : Plans) (h : Call) (c : Config) (row f : Nat)
    (s : State Ext) (hr : s.pids 1=row) (hf : s.pids 0=f) (bounds : RegionBounds)
    (read : ∀ t (j : Fin BS), t<h.T → f*BS+j.val<h.S → Geometry.address h row t (f*BS+j.val)<bounds h.input)
    (write : ∀ t (j : Fin BS), t<h.T → f*BS+j.val<h.S → Geometry.address h row t (f*BS+j.val)<bounds h.output) :
    ∃ t, FP.Structural.exec (model r plans) (Kernels.chunk_global_reversed_cumsum_vector_kernel h c) s=some t ∧
      TraceSafe (model r plans) bounds (Kernels.chunk_global_reversed_cumsum_vector_kernel h c) s ∧
      Frame h row f s t := by
  let M:=model r plans
  obtain ⟨i,init,hir,hif,⟨tri,htri⟩,hcarry,imem⟩ := init_complete M h c bounds s
  have hh : i.regs .int [] "i_bh"=some (fun _=>(row:Int)) := by simpa [hr] using hir
  have fh : i.regs .int [] "i_s"=some (fun _=>(f:Int)) := by simpa [hf] using hif
  obtain ⟨t,ran,safe,frame⟩:=range_complete r plans h c row f (Geometry.chunks h c) le_rfl i tri hh fh htri hcarry bounds read write
  have initSafe : Safety.traceSafeList M bounds (initCode c) s := (prefix_safe M h c bounds s).1
  have stepEq : step M (statement h c) i=some t := by
    simp only [statement,reverseStart,stopOp,step,evalOp_unfold,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,bind,pure,Option.bind,Option.pure_def]
    have e : 0-((Geometry.chunks h c:Int)-1)=1-(Geometry.chunks h c:Int) := by omega
    change rangeInt M "__rev_i_t" (0-((Geometry.chunks h c:Int)-1)) 1 1 (loopBody h c) i=some t
    rw [e]
    exact ran
  refine ⟨t,?_,?_,?_⟩
  · change run M (Kernels.chunk_global_reversed_cumsum_vector_kernel h c).surfaceBody s=some t
    rw [source_body,body,run_append,init]
    simp only [Option.bind_some,run,stepEq]
    rfl
  · unfold TraceSafe
    rw [source_body,body,Safety.traceSafeList_append]
    refine ⟨initSafe,?_⟩
    intro v hv
    rw [init] at hv
    cases hv
    apply Safety.traceSafeList_cons_intro ?_ (fun _ _=>Safety.traceSafeList_nil _ _ _)
    simp only [statement,Safety.stepSafe_unfold,Safety.safeOp_unfold,reverseStart,stopOp,evalOp_unfold,
      numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,bind,pure,Option.bind,Option.pure_def,true_and]
    convert safe using 1 <;> simp only [Geometry.chunks,ReversedCumsumScalar.Geometry.chunks,Call.timeView,Int.ofNat_eq_natCast] <;> omega
  · intro rg off outside
    rw [←imem]
    exact frame rg off outside

#axiomsClean source_safe_pair
#axiomsClean kernel_complete
end
end VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
