import bench.tritonbench_g.matmul_triton_autotune.Proofs.RoundedBridge
import bench.support.FP.Rounded.LaunchPermutation
import bench.tritonbench_g.matmul_triton_autotune.Proofs.Interface
namespace VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole FPValue
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

private theorem round_zero (r : Rounding) (p : Option ComputeDType) (d : FloatDType) : r.round none p d 0 = .fin 0 := by
  have bd : |(0:ℝ)| ≤ safeMax p d := by simp [safeMax]; positivity
  obtain ⟨x,hx⟩:=r.finite none p d 0 bd
  have odd:=r.odd p d 0
  rw [neg_zero,hx] at odd
  change Ext.fin x=Ext.fin (-x) at odd
  have e : x = -x := Ext.fin.inj odd
  have e0 : x=0 := by linarith
  simpa only [e0] using hx

def numerics (r : Rounding) (pl : Plans) : Numerics Ext where
  zero := (actual r pl).literal (some .fp32) .real 0
  dotAcc k a b acc := dotEntry r (some .fp32) ⟨r.apply (some .tf32) (some .fp32) .real,some .mma,some .mma,.real⟩ (pl.dots k) (some acc) a b
  nonnegative x := Ext.le ((actual r pl).literal (some .fp32) .real 0) x
  slopeMul x := (actual r pl).binary (some .fp32) .real .mul ((actual r pl).literal (some .fp32) .real 0.01) x
  castHalf x := (actual r pl).cast none .real .fp16 x

theorem primitive_laws (r : Rounding) (pl : Plans) : PrimitiveLaws (actual r pl) (roundedDot r pl) (numerics r pl) := by
  constructor
  · rfl
  · rw [show (0.0:ℝ)=0 by norm_num]
    change r.apply none none .fp32 (r.round none none .real 0)=r.round none (some .fp32) .real 0
    rw [round_zero,round_zero]
    exact round_zero r none .fp32
  · intro m k n a b acc i
    rcases i with ⟨i,j,⟨⟩⟩
    rfl
  · intro x; rw [show (0.0:ℝ)=0 by norm_num]; rfl
  · intro x; rfl
  · intro x; rfl

private theorem source_pair_safe (M : Algebra Ext) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    TraceSafe M b (source p .single) s↔TraceSafe M b (Source.kernel p) s := by
  have hrun (t : State Ext) : run M [SourcePair.originalIndex p] t=run M [SourcePair.candidateIndex p] t := by
    simp [run,SourcePair.index_equal]
  have hs (t : State Ext) (q : ComputeStmt) (h : q=SourcePair.originalIndex p ∨ q=SourcePair.candidateIndex p) :
      Safety.traceSafeList M b [q] t := by
    rcases h with rfl|rfl <;>
      simp [SourcePair.originalIndex,SourcePair.candidateIndex,source,typed,Source.kernel,Source.typed,
        Pasted.matmul_kernel,Pasted.matmul_kernel_candidateKernel,ComputeKernel.surfaceBody,
        Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
        run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,Option.bind]
    all_goals cases hreg : t.regs .int [] "num_pid_n" <;> simp [hreg]
  unfold TraceSafe
  simp only [SourcePair.original_split,SourcePair.candidate_split,List.append_assoc,Safety.traceSafeList_append,hrun]
  simp only [hs _ _ (Or.inl rfl),hs _ _ (Or.inr rfl),true_and]

def program (g : Geometry) (pid : Nat) : LaunchProgram :=
  {pids:=axis0 pid,numPids:=some fun ax=>if ax=0 then programs g.request else 1}
def invocation (r : Rounding) (pl : Plans) (g : Geometry) (k : ComputeKernel) (pid : Nat) : Invocation Ext :=
  (program g pid).invocation k r pl
private theorem serialize (g : Geometry) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs k g)] xs) :
    ∃ ids : List Nat,ids.Perm (List.range (programs g.request)) ∧ xs=ids.map (fun pid=>(k,program g pid)) := by
  apply serialization_mapped k (List.range (programs g.request)) (program g) (fun pp=>pp.pids 0) (fun _=>rfl)
  simpa [KernelLaunch.ofInvocations,jobs,job,programOf,List.map_map,Function.comp_def,program,axis0] using h

private theorem run_origin (r : Rounding) (pl : Plans) (g : Geometry) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (invocation r pl g (source g.request.parameters .single))) s =
      Whole.runPrograms (actual r pl) (roundedDot r pl) g.request ids s := by
  induction ids generalizing s with
  | nil=>rfl
  | cons pid ids ih=>
    change (exec (actual r pl) (source g.request.parameters .single) (instanceState g.request pid s)).bind
      (runSchedule (ids.map (invocation r pl g (source g.request.parameters .single)))) =
      (exec (backend (actual r pl) (roundedDot r pl)) (source g.request.parameters .single) (instanceState g.request pid s)).bind
        (Whole.runPrograms (actual r pl) (roundedDot r pl) g.request ids)
    rw [(source_agree r pl g.request.parameters _).1,show runSchedule (ids.map (invocation r pl g (source g.request.parameters .single))) =
        Whole.runPrograms (actual r pl) (roundedDot r pl) g.request ids from funext ih]

private theorem run_candidate (r : Rounding) (pl : Plans) (g : Geometry) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (invocation r pl g (sourceKernel g.request))) s =
      Whole.runPrograms (actual r pl) (roundedDot r pl) g.request ids s := by
  rw [←run_origin r pl g ids s]
  induction ids generalizing s with
  | nil=>rfl
  | cons pid ids ih=>
    simp only [List.map_cons,runSchedule]
    have eq:(invocation r pl g (sourceKernel g.request) pid).run s=
      (invocation r pl g (source g.request.parameters .single) pid).run s :=
      (SourcePair.execution_equal (actual r pl) g.request.parameters _).symm
    rw [eq]
    exact congrArg (fun f=>((invocation r pl g (source g.request.parameters .single) pid).run s).bind f) (funext ih)

theorem source_schedule_safe (r : Rounding) (pl : Plans) (g : Geometry) (k : Bool)
    (ids : List Nat) (valid : ∀ pid∈ids,pid<programs g.request) (vals : (IO.FP.io g).Inputs)
    (bounds : RegionName→Nat) (hb : (IO.FP.io g).InBounds bounds vals) (s : State Ext) :
    ScheduleSafe bounds (ids.map (invocation r pl g (if k then sourceKernel g.request else source g.request.parameters .single))) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons pid ids ih=>
    have safe := Interface.schedule_safe (actual r pl) (roundedDot r pl) g [pid]
      (fun q hm=>by simpa using valid q (by simp only [List.mem_singleton] at hm; simp [hm])) vals bounds hb s
    have cs : TraceSafe (backend (actual r pl) (roundedDot r pl)) bounds (sourceKernel g.request) (instanceState g.request pid s) := safe.1
    have os := (source_pair_safe (backend (actual r pl) (roundedDot r pl)) g.request.parameters bounds (instanceState g.request pid s)).mpr cs
    have ac := (source_agree r pl g.request.parameters (instanceState g.request pid s)).2 bounds |>.mp os
    refine ⟨?_,?_⟩
    · cases k
      · exact ac
      · exact (source_pair_safe (actual r pl) g.request.parameters bounds (instanceState g.request pid s)).mp ac
    · intro t _
      exact ih (fun q m=>valid q (by simp [m])) t

/-- Separation is absent from the current public contract; with the exact
legacy fresh-output requirement, the actual full rounded pair is proved. -/
theorem conditional_equivalence (g : Geometry) (R : Rules) (ha : g.C≠g.A) (hb : g.C≠g.B) : equivalenceProblem g R := by
  apply RoundedKernelPair.of_equivalent R (p:=original g) (q:=candidate g) rfl
  intro r ok pl vals adm std bounds bounded s cells xs hx ys hy
  obtain ⟨l,lp,le⟩:=serialize g (source g.request.parameters .single) xs hx
  obtain ⟨rr,rp,re⟩:=serialize g (sourceKernel g.request) ys hy
  have ls : runs xs r pl=l.map (invocation r pl g (source g.request.parameters .single)) := by
    rw [le]; simp [runs,List.map_map,Function.comp_def,invocation]
  have rs : runs ys r pl=rr.map (invocation r pl g (sourceKernel g.request)) := by
    rw [re]; simp [runs,List.map_map,Function.comp_def,invocation]
  obtain ⟨a,ar,ao,af⟩:=Whole.grid_order_correct (actual r pl) (roundedDot r pl) (numerics r pl) (primitive_laws r pl) g.request s l lp ha hb
  obtain ⟨b,br,bo,bf⟩:=Whole.grid_order_correct (actual r pl) (roundedDot r pl) (numerics r pl) (primitive_laws r pl) g.request s rr rp ha hb
  have frame (t : State Ext) (f : ∀ region offset, ¬ Footprint g.request region offset → t.mem region offset=s.mem region offset) :
      (IO.FP.io g).Frame vals s t := by
    intro reg off outside
    apply f
    rintro ⟨h,row,hr,col,hc,eq⟩
    have out:=outside.1 (0:Fin 1) (⟨row,hr⟩,⟨col,hc⟩,()) trivial
    exact out.elim (fun ne=>ne h) (fun ne=>ne eq)
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a af,frame b bf⟩
  · rw [ls]; exact source_schedule_safe r pl g Bool.false l (fun pid m=>List.mem_range.mp (lp.mem_iff.mp m)) vals bounds bounded s
  · rw [rs]; exact source_schedule_safe r pl g Bool.true rr (fun pid m=>List.mem_range.mp (rp.mem_iff.mp m)) vals bounds bounded s
  · rw [ls,run_origin]; exact ar
  · rw [rs,run_candidate]; exact br
  · intro o j active
    have eo : o=(0:Fin 1):=Fin.eq_zero o
    subst o
    change mapCell id (a.mem g.request.C (outputOffset g.request j.1.val j.2.1.val))=
      mapCell id (b.mem g.request.C (outputOffset g.request j.1.val j.2.1.val))
    rw [ao j.1.val j.1.isLt j.2.1.val j.2.1.isLt,bo j.1.val j.1.isLt j.2.1.val j.2.1.isLt]

#axiomsClean round_zero
#axiomsClean primitive_laws
#axiomsClean source_pair_safe
#axiomsClean source_schedule_safe
#axiomsClean conditional_equivalence
end
end VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
