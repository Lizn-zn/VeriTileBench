import bench.tritonbench_g.rmsnorm_fused.FPEquiv
import bench.tritonbench_g.rmsnorm_fused.Proofs.LegacyFPEquiv
import bench.tritonbench_g.rmsnorm_fused.Proofs.IOInterface
import bench.support.FP.Rounded.LaunchPermutation
namespace VeriTile.Bench.Repairs.RmsnormFused.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
private theorem candidate_run (M : Algebra Ext) (X Y W : RegionName) (N B : Nat) (s : State Ext) :
    exec M (rms_norm_fwd_fused_index_commutedKernel X Y W N B) s=exec M (rms_norm_fwd_fusedKernel X Y W N B) s := by
  let source := (rms_norm_fwd_fusedKernel X Y W N B).surfaceBody
  let candidate := (rms_norm_fwd_fused_index_commutedKernel X Y W N B).surfaceBody
  have h : run M (candidate.take 2) s=run M (source.take 2) s := by
    simp [candidate,source,rms_norm_fwd_fused_index_commutedKernel,rms_norm_fwd_fusedKernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg,Option.bind,Int.mul_comm]
  change run M (candidate.take 2 ++ source.drop 2) s=run M (source.take 2 ++ source.drop 2) s
  rw [run_append,run_append,h]
private theorem candidate_safe (A : Algebra Ext) (bounds : RegionName → Nat) (s : State Ext)
    (X Y W : RegionName) (N B : Nat) (eps : Ext) (hN : 0<N) (hNB : N≤B)
    (hx : ∀ j : Fin B, j.val<N → s.pids 0*N+j.val<bounds X)
    (hw : ∀ j : Fin B, j.val<N → j.val<bounds W)
    (hy : ∀ j : Fin B, j.val<N → s.pids 0*N+j.val<bounds Y) :
    TraceSafe A bounds (rms_norm_fwd_fused_index_commutedKernel X Y W N B) (Runtime.bind s eps) := by
  have hB : B≠0 := by omega
  have hz : (0.0 : ℝ)=0 := by norm_num
  simp [TraceSafe,rms_norm_fwd_fused_index_commutedKernel,Runtime.bind,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeAlg_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    Safety.rangeSafe_unfold,Safety.precisionContext,
    FP.Structural.exec,FP.Structural.run,FP.Structural.step,FP.Structural.range,evalExpr,evalComputeOp,evalOp_unfold,store,
    numeric,numericLt,numericLe,natLt,natLe,bop,ofFloat,toFloat,Region.cast,
    ComputeKernel.surfaceBody,ComputeDType.eraseDType,State.setReg,Option.bind,hN,hB,hz,Nat.not_lt.mpr hNB,Int.mul_comm]
  have hx' : ∀ j : Fin B, j.val<N → N*s.pids 0+j.val<bounds X := by simpa [Nat.mul_comm] using hx
  have hy' : ∀ j : Fin B, j.val<N → N*s.pids 0+j.val<bounds Y := by simpa [Nat.mul_comm] using hy
  simpa only [← Int.natCast_mul, Int.toNat_natCast,Nat.mul_comm] using ⟨hx', hw, hx', hy'⟩
private def cand (M : Algebra Ext) (shape : Shape) (eps : Ext) (row : Nat) : Invocation Ext :=
  {Interface.invocation M shape eps row with kernel := rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" shape.width shape.block}
private theorem cand_schedule_run (M : Algebra Ext) (shape : Shape) (eps : Ext) (rows : List Nat) (s : State Ext) :
    runSchedule (rows.map (cand M shape eps)) s=runSchedule (rows.map (Interface.invocation M shape eps)) s := by
  induction rows generalizing s with
  | nil => rfl
  | cons row rows ih =>
    have eq : (cand M shape eps row).run s=(Interface.invocation M shape eps row).run s := candidate_run M "X" "Y" "W" shape.width shape.block _
    simp only [List.map_cons,runSchedule,eq]
    congr 1; funext t; exact ih t
private theorem cand_schedule_safe (M : Algebra Ext) (shape : Shape) (valid : shape.Valid) (eps : Ext) (rows : List Nat)
    (members : ∀ row∈rows,row<shape.rows) (bounds : RegionName → Nat)
    (hx : ∀ i,i<shape.rows*shape.width → i<bounds "X") (hw : ∀ i,i<shape.width → i<bounds "W")
    (hy : ∀ i,i<shape.rows*shape.width → i<bounds "Y") (s : State Ext) : ScheduleSafe bounds (rows.map (cand M shape eps)) s := by
  induction rows generalizing s with
  | nil => trivial
  | cons row rows ih =>
    refine ⟨?_,fun t _ => ih (fun r hr => members r (by simp [hr])) t⟩
    apply candidate_safe M bounds (Runtime.setup shape.rows row s) "X" "Y" "W" shape.width shape.block eps valid.1 valid.2.1
    · intro j active; apply hx; exact offset_bounded shape row j.val (members row (by simp)) active
    · intro j active; exact hw j.val active
    · intro j active; apply hy; exact offset_bounded shape row j.val (members row (by simp)) active
private def prog (shape : Shape) (eps : Ext) (pid : Nat) : LaunchProgram := programOf (Interface.invocation Exact.back shape eps pid) (Interface.invocation Exact.back shape eps pid).arguments
private theorem serialized (shape : Shape) (eps : Ext) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs shape eps)] order) :
    ∃ ids : List Nat, ids.Perm shape.grid ∧ order=ids.map (fun i=>(k,prog shape eps i)) := by
  exact serialization_mapped k shape.grid (prog shape eps) (fun g=>g.pids 0) (fun i=>by simp [prog,programOf,Interface.invocation]) order (by simpa [KernelLaunch.ofInvocations,jobs,prog,List.map_map] using h)

/-- The old geometry domain suffices for the actual complete rounded pair.
The unconditioned public problem also admits multi-tile and zero-width cases. -/
theorem conditional_equivalence (shape : Shape) (eps : Ext) (R : Rules) (valid : shape.Valid) : equivalenceProblem shape eps R := by
  change original shape eps ≡[R] candidate shape eps
  apply RoundedKernelPair.of_strict_launches R.assumptions (original shape eps) (candidate shape eps) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized shape eps (rms_norm_fwd_fusedKernel "X" "Y" "W" shape.width shape.block) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized shape eps (rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" shape.width shape.block) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (Interface.invocation M shape eps) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,Interface.invocation]
  have rs : runsOn (ys vals) M=r.map (cand M shape eps) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,Interface.invocation,cand]
  obtain ⟨a,ha,va,fa⟩ := KernelInterface.complete_typed M shape valid eps l lp initial
  obtain ⟨b,hb,vb,fb⟩ := KernelInterface.complete_typed M shape valid eps r rp initial
  have hx : ∀ i,i<shape.rows*shape.width → i<bounds "X" := fun i hi => bounded.2.1 (0 : Fin 2) (⟨i,hi⟩,()) trivial
  have hw : ∀ i,i<shape.width → i<bounds "W" := fun i hi => bounded.2.1 (1 : Fin 2) (⟨i,hi⟩,()) trivial
  have hy : ∀ i,i<shape.rows*shape.width → i<bounds "Y" := fun i hi => bounded.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  have frame (t : State Ext) (h : ∀ (region : RegionName) o,region≠"Y" ∨ shape.rows*shape.width≤o → t.mem region o=initial.mem region o) : (IO.FP.io shape).Frame vals initial t := by
    intro reg off outside
    apply h
    by_cases eq : reg="Y"
    · right; by_contra hn
      have miss := outside.1 (0 : Fin 1) (⟨off,by omega⟩,()) trivial
      exact miss.elim (fun h=>h eq) (fun h=>h rfl)
    · exact Or.inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a fa,frame b fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact Interface.schedule_safe M shape valid eps l (fun _ h=>List.mem_range.mp (lp.subset h)) bounds hx hw hy initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact cand_schedule_safe M shape valid eps r (fun _ h=>List.mem_range.mp (rp.subset h)) bounds hx hw hy initial
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,Interface.schedule_run]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,cand_schedule_run,Interface.schedule_run]; exact hb
  · intro o j _; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem "Y" j.1.val)=mapCell id (b.mem "Y" j.1.val)
    have hr : j.1.val/shape.width<shape.rows := (Nat.div_lt_iff_lt_mul valid.1).mpr j.1.isLt
    have hk : j.1.val%shape.width<shape.width := Nat.mod_lt _ valid.1
    have eq : j.1.val/shape.width*shape.width+j.1.val%shape.width=j.1.val := by simpa [Nat.mul_comm] using Nat.div_add_mod j.1.val shape.width
    rw [←eq]
    rw [va _ _ hr hk,vb _ _ hr hk]
#axiomsClean conditional_equivalence
end
end VeriTile.Bench.Repairs.RmsnormFused.RoundedFP
