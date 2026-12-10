import bench.tritonbench_g.rmsnorm_implementation.FPEquiv
import bench.tritonbench_g.rmsnorm_implementation.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.RmsnormImplementation.Actual
open VeriTile Triton FP.Structural FPSuccess
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

def Coordinates (B base pb pm : Nat) (s : State α) : Prop :=
  s.regs .nat [] "pid_batch"=some (fun _=>pb) ∧
  s.regs .nat [] "pid_m"=some (fun _=>pm) ∧
  s.regs .nat [] "offset_m"=some (fun _=>base) ∧
  s.regs .nat [B] "block_n_size"=some (fun i=>i.1.val)

def Variance (B base pb pm : Nat) (s : State α) : Prop :=
  Coordinates B base pb pm s ∧ ∃ v,s.regs .real [B] "var"=some v

def Standard (B base pb pm : Nat) (s : State α) : Prop :=
  Coordinates B base pb pm s ∧ ∃ v,s.regs .real [] "std"=some v

def Frame (n ob sok : Nat) (start current : State α) : Prop :=
  ∀ (r : RegionName) o,(r≠"out" ∨ ∀ k<n,o≠ob+k*sok) → current.mem r o=start.mem r o

private theorem prelude_run (M : Algebra α) (sxb sxm B : Nat) (s : State α) :
    ∃ t,run M (prelude sxb sxm B) s=some t ∧
      Variance B (s.pids 0*sxb+s.pids 1*sxm) (s.pids 0) (s.pids 1) t ∧ t.mem=s.mem := by
  refine ⟨?_,?_,?_⟩
  rotate_left
  · simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,prelude,kernel,
      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
      ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop]
    rfl
  · simp [Variance,Coordinates,State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]
    rfl

private theorem var_run (M : Algebra α) (sxk n B off base pb pm : Nat) (s : State α)
    (inv : Variance B base pb pm s) :
    ∃ t, run M (varBody sxk n B) (s.setReg "block_n_strart_ptr" .nat [] (fun _=>off))=some t ∧
      Variance B base pb pm t ∧ t.mem=s.mem := by
  rcases inv with ⟨⟨hpb,hpm,ho,hl⟩,⟨acc,ha⟩⟩
  refine ⟨?_,?_,?_⟩
  rotate_left
  · simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,
      varBody,bodyOf,kernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      evalOffsets,evalDeltas,ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,
      State.setReg,numeric,bop,natLt,ho,hl,ha]
    rfl
  · simp [Variance,Coordinates,State.setReg,hpb,hpm,ho,hl]

private theorem post_run (M : Algebra α) (n B base pb pm : Nat) (eps : ℝ) (s : State α)
    (inv : Variance B base pb pm s) :
    ∃ t,run M (post n B eps) s=some t ∧ Standard B base pb pm t ∧ t.mem=s.mem := by
  rcases inv with ⟨⟨hpb,hpm,ho,hl⟩,⟨acc,ha⟩⟩
  refine ⟨?_,?_,?_⟩
  rotate_left
  · simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,
      post,kernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      evalOffsets,evalDeltas,ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop,ha]
    rfl
  · simp [Standard,Coordinates,State.setReg,hpb,hpm,ho,hl]

private theorem out_run (M : Algebra α) (sxk sw sob som sok n B off base pb pm : Nat) (s : State α)
    (inv : Standard B base pb pm s) :
    ∃ t,run M (outBody sxk sw sob som sok n B)
      (s.setReg "block_n_strart_ptr" .nat [] (fun _=>off))=some t ∧
      Standard B base pb pm t ∧ Frame n (pb*sob+pm*som) sok s t := by
  rcases inv with ⟨⟨hpb,hpm,ho,hl⟩,⟨std,hs⟩⟩
  refine ⟨?_,?_,?_⟩
  rotate_left
  · simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,
      outBody,bodyOf,kernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      evalOffsets,evalDeltas,ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop,natLt,
      ho,hl,hpb,hpm,hs,store,Region.cast]
    rfl
  · constructor
    · simp [Standard,Coordinates,masked_write_regs,State.setReg,hpb,hpm,ho,hl]
      exact ⟨std,hs⟩
    · intro r o outside
      apply State.masked_scatter_frame
      rcases outside with h|h
      · exact Or.inl h
      · right; intro i _ active
        exact h (off+i.1.val) active

private theorem prelude_safe (M : Algebra α) (sxb sxm B : Nat) (bounds : RegionName→Nat) (s : State α) :
    Safety.traceSafeList M bounds (prelude sxb sxm B) s := by
  simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,prelude,kernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,
    evalDeltas,ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop]

private theorem var_safe (M : Algebra α) (sxk n B off base pb pm : Nat) (bounds : RegionName→Nat)
    (s : State α) (inv : Variance B base pb pm s)
    (hx : ∀ k<n,base+k*sxk<bounds "x") :
    Safety.traceSafeList M bounds (varBody sxk n B)
      (s.setReg "block_n_strart_ptr" .nat [] (fun _=>off)) := by
  rcases inv with ⟨⟨hpb,hpm,ho,hl⟩,⟨acc,ha⟩⟩
  simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,varBody,bodyOf,kernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
    ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop,natLt,ho,hl,ha]
  intro i h
  exact hx (off+i.val) h

private theorem post_safe (M : Algebra α) (n B base pb pm : Nat) (eps : ℝ) (bounds : RegionName→Nat)
    (s : State α) (inv : Variance B base pb pm s) :
    Safety.traceSafeList M bounds (post n B eps) s := by
  rcases inv with ⟨⟨hpb,hpm,ho,hl⟩,⟨acc,ha⟩⟩
  simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,post,kernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,
    evalDeltas,ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop,ha]

private theorem out_safe (M : Algebra α) (sxk sw sob som sok n B off base pb pm : Nat)
    (bounds : RegionName→Nat) (s : State α) (inv : Standard B base pb pm s)
    (hx : ∀ k<n,base+k*sxk<bounds "x")
    (hw : ∀ k<n,k*sw<bounds "weights")
    (ho' : ∀ k<n,pb*sob+pm*som+k*sok<bounds "out") :
    Safety.traceSafeList M bounds (outBody sxk sw sob som sok n B)
      (s.setReg "block_n_strart_ptr" .nat [] (fun _=>off)) := by
  rcases inv with ⟨⟨hpb,hpm,ho,hl⟩,⟨std,hs⟩⟩
  simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,outBody,bodyOf,kernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
    ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop,natLt,ho,hl,hpb,hpm,hs,store,Region.cast]
  refine ⟨?_,?_,?_⟩
  · intro i h; exact hw (off+i.val) h
  · intro i h; exact hx (off+i.val) h
  · intro i h; exact ho' (off+i.val) h


private theorem join_safe {M : Algebra α} {bounds : RegionName→Nat} {x y : List ComputeStmt}
    {s t : State α} (safeX : Safety.traceSafeList M bounds x s) (ran : run M x s=some t)
    (safeY : Safety.traceSafeList M bounds y t) : Safety.traceSafeList M bounds (x++y) s := by
  apply (Safety.traceSafeList_append M bounds x y s).mpr
  refine ⟨safeX,?_⟩
  intro next execNext
  have eq : next=t := Option.some.inj (execNext.symm.trans ran)
  subst next
  exact safeY

private theorem loop_list_safe (M : Algebra α) (bounds : RegionName→Nat) (n B : Nat)
    (code : List ComputeStmt) (s : State α)
    (h : Safety.rangeSafe M bounds "block_n_strart_ptr" 0 n B code s) :
    Safety.traceSafeList M bounds [.forRange "block_n_strart_ptr" 0 n B code] s := by
  apply Safety.traceSafeList_cons_intro
  · simpa only [Safety.stepSafe_unfold] using h
  · intro t _; exact Safety.traceSafeList_nil M bounds t

theorem complete (M : Algebra α) (sxb sxm sxk sw sob som sok n B : Nat) (eps : ℝ)
    (bounds : RegionName→Nat) (s : State α)
    (hx : ∀ k<n,s.pids 0*sxb+s.pids 1*sxm+k*sxk<bounds "x")
    (hw : ∀ k<n,k*sw<bounds "weights")
    (ho : ∀ k<n,s.pids 0*sob+s.pids 1*som+k*sok<bounds "out") :
    TraceSafe M bounds (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) s ∧
    ∃ final, exec M (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) s=some final ∧
      Frame n (s.pids 0*sob+s.pids 1*som) sok s final := by
  let base := s.pids 0*sxb+s.pids 1*sxm
  let ob := s.pids 0*sob+s.pids 1*som
  let V := fun t : State α=>Variance B base (s.pids 0) (s.pids 1) t ∧ t.mem=s.mem
  obtain ⟨s1,h1,inv1,mem1⟩:=prelude_run M sxb sxm B s
  have initV : V s1 := ⟨inv1,mem1⟩
  have stepV (off : Nat) (t : State α) (h : V t) :
      ∃ u, run M (varBody sxk n B) (t.setReg "block_n_strart_ptr" .nat [] (fun _=>off))=some u ∧ V u := by
    obtain ⟨u,r,i,mem⟩:=var_run M sxk n B off base (s.pids 0) (s.pids 1) t h.1
    exact ⟨u,r,i,mem.trans h.2⟩
  obtain ⟨s2,h2,i2⟩:=range_success M "block_n_strart_ptr" n B (varBody sxk n B) V stepV 0 s1 initV
  have safeV : Safety.rangeSafe M bounds "block_n_strart_ptr" 0 n B (varBody sxk n B) s1 := by
    apply Safety.rangeSafe_of_invariant M bounds _ n B _ (fun _=>V)
    · intro off _ t h
      exact var_safe M sxk n B off base (s.pids 0) (s.pids 1) bounds t h.1 hx
    · intro off _ t h u r
      obtain ⟨v,hv,hi⟩ := stepV off t h
      have eq : u=v := Option.some.inj (r.symm.trans hv)
      simpa only [eq] using hi
    · exact initV
  obtain ⟨s3,h3,i3,m3⟩:=post_run M n B base (s.pids 0) (s.pids 1) eps s2 i2.1
  let O := fun t : State α=>Standard B base (s.pids 0) (s.pids 1) t ∧ Frame n ob sok s3 t
  have initO : O s3 := ⟨i3,fun _ _ _=>rfl⟩
  have stepO (off : Nat) (t : State α) (h : O t) :
      ∃ u, run M (outBody sxk sw sob som sok n B) (t.setReg "block_n_strart_ptr" .nat [] (fun _=>off))=some u ∧ O u := by
    obtain ⟨u,r,i,frame⟩:=out_run M sxk sw sob som sok n B off base (s.pids 0) (s.pids 1) t h.1
    exact ⟨u,r,i,fun r o outside=>(frame r o outside).trans (h.2 r o outside)⟩
  obtain ⟨s4,h4,i4⟩:=range_success M "block_n_strart_ptr" n B (outBody sxk sw sob som sok n B) O stepO 0 s3 initO
  have safeO : Safety.rangeSafe M bounds "block_n_strart_ptr" 0 n B (outBody sxk sw sob som sok n B) s3 := by
    apply Safety.rangeSafe_of_invariant M bounds _ n B _ (fun _=>O)
    · intro off _ t h
      exact out_safe M sxk sw sob som sok n B off base (s.pids 0) (s.pids 1) bounds t h.1 hx hw ho
    · intro off _ t h u r
      obtain ⟨v,hv,hi⟩:=stepO off t h
      have eq : u=v := Option.some.inj (r.symm.trans hv)
      simpa only [eq] using hi
    · exact initO
  have shape : (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps).surfaceBody =
      prelude sxb sxm B ++ [.forRange "block_n_strart_ptr" 0 n B (varBody sxk n B)] ++
      post n B eps ++ [.forRange "block_n_strart_ptr" 0 n B (outBody sxk sw sob som sok n B)] := rfl
  have h2' : run M [.forRange "block_n_strart_ptr" 0 n B (varBody sxk n B)] s1=some s2 := by
    simpa [run,step] using h2
  have hs12 := join_safe (prelude_safe M sxb sxm B bounds s) h1 (loop_list_safe M bounds n B _ s1 safeV)
  have r12 : run M (prelude sxb sxm B ++ [.forRange "block_n_strart_ptr" 0 n B (varBody sxk n B)]) s=some s2 := by
    rw [run_append,h1,Option.bind_some,h2']
  have hs123 := join_safe hs12 r12 (post_safe M n B base (s.pids 0) (s.pids 1) eps bounds s2 i2.1)
  have r123 : run M (prelude sxb sxm B ++ [.forRange "block_n_strart_ptr" 0 n B (varBody sxk n B)] ++ post n B eps) s=some s3 := by
    rw [run_append,r12,Option.bind_some,h3]
  refine ⟨?_,s4,?_,?_⟩
  · unfold TraceSafe; rw [shape]
    exact join_safe hs123 r123 (loop_list_safe M bounds n B _ s3 safeO)
  · change run M (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps).surfaceBody s=some s4
    rw [shape,run_append,r123,Option.bind_some]
    simpa [run,step] using h4
  · intro r o outside
    exact (i4.2 r o outside).trans (by rw [m3,i2.2])

private def candidatePrelude (sxb sxm B : Nat) : List ComputeStmt :=
  (indexCommutedKernel "x" "weights" "out" sxb sxm 1 1 1 1 1 1 B 0).surfaceBody.take 5

theorem candidate_run (M : Algebra α) (sxb sxm sxk sw sob som sok n B : Nat) (eps : ℝ) (s : State α) :
    exec M (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) s =
    exec M (indexCommutedKernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) s := by
  simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,
    kernel,indexCommutedKernel,ComputeKernel.surfaceBody,FP.Structural.exec,FP.Structural.run,FP.Structural.step,evalExpr,evalOp_unfold,numeric,bop,State.setReg,Option.bind,Nat.mul_comm]
  unfold bop
  simp only [Nat.mul_comm]

theorem candidate_safe (M : Algebra α) (sxb sxm sxk sw sob som sok n B : Nat) (eps : ℝ)
    (bounds : RegionName→Nat) (s : State α) :
    TraceSafe M bounds (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) s ↔
    TraceSafe M bounds (indexCommutedKernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) s := by
  let a := kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps
  let b := indexCommutedKernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps
  have shape : a.surfaceBody=prelude sxb sxm B++a.surfaceBody.drop 5 := rfl
  have shape' : b.surfaceBody=candidatePrelude sxb sxm B++a.surfaceBody.drop 5 := rfl
  have h : run M (prelude sxb sxm B) s=run M (candidatePrelude sxb sxm B) s := by
    simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,
      prelude,candidatePrelude,kernel,indexCommutedKernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalOp_unfold,numeric,bop,State.setReg,Option.bind,Nat.mul_comm]
    unfold bop
    simp only [Nat.mul_comm]
  have safeB : Safety.traceSafeList M bounds (candidatePrelude sxb sxm B) s := by
    simp [rmsnorm_tritonKernel,rmsnorm_triton_index_commutedKernel,family,
      candidatePrelude,indexCommutedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,
      evalDeltas,ComputeDType.eraseDType,ofFloat,toFloat,Option.bind,State.setReg,numeric,bop]
  change Safety.traceSafeList M bounds a.surfaceBody s ↔ Safety.traceSafeList M bounds b.surfaceBody s
  rw [shape,shape',Safety.traceSafeList_append,Safety.traceSafeList_append,h]
  simp only [prelude_safe M sxb sxm B bounds s,safeB,true_and]

#axiomsClean complete
#axiomsClean candidate_run
#axiomsClean candidate_safe
#axiomsClean prelude_run
#axiomsClean var_run
#axiomsClean post_run
#axiomsClean out_run
#axiomsClean prelude_safe
#axiomsClean var_safe
#axiomsClean post_safe
#axiomsClean out_safe
end
end VeriTile.Bench.Repairs.RmsnormImplementation.Actual
namespace VeriTile.Bench.Repairs.RmsnormImplementation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000

private def program (p₀ p₁ : Nat) : LaunchProgram :=
  { pids := fun ax=>if ax=0 then p₀ else if ax=1 then p₁ else 0 }

specification equivalence (sxb sxm sxk sw sob som sok n B : Nat) (eps : ℝ) (p₀ p₁ : Nat) (R : Rules) :
    original sxb sxm sxk sw sob som sok n B eps p₀ p₁ ≡[R]
      candidate sxb sxm sxk sw sob som sok n B eps p₀ p₁ := by
  apply RoundedKernelPair.of_one_program R.assumptions
    (original sxb sxm sxk sw sob som sok n B eps p₀ p₁) (candidate sxb sxm sxk sw sob som sok n B eps p₀ p₁) rfl
    (gp:=program p₀ p₁) (gq:=program p₀ p₁) rfl rfl
  intro M allowed vals dom bounds inb initial cells
  let a := kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps
  let b := indexCommutedKernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps
  let s := ((program p₀ p₁).on a M).initial initial
  have hx : ∀ k<n,s.pids 0*sxb+s.pids 1*sxm+k*sxk<bounds "x" :=
    fun k hk=>inb.2.1 (0 : Fin 2) (0,⟨k,hk⟩,()) trivial
  have hw : ∀ k<n,k*sw<bounds "weights" :=
    fun k hk=>inb.2.1 (1 : Fin 2) (0,⟨k,hk⟩,()) trivial
  have ho : ∀ k<n,s.pids 0*sob+s.pids 1*som+k*sok<bounds "out" :=
    fun k hk=>inb.2.2.1 (0 : Fin 1) (0,⟨k,hk⟩,()) trivial
  obtain ⟨safe,final,ran,mem⟩:=Actual.complete M sxb sxm sxk sw sob som sok n B eps bounds s hx hw ho
  have frame : (IO.FP.io sxb sxm sxk sw sob som sok n eps p₀ p₁).Frame vals initial final := by
    intro r o outside
    apply mem r o
    by_cases hr : r≠"out"
    · exact Or.inl hr
    · right; intro k hk
      exact (outside.1 (0 : Fin 1) (0,⟨k,hk⟩,()) trivial).resolve_left hr
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(program p₀ p₁).on a M] initial
    rw [scheduleSafe_singleton]; exact safe
  · change ScheduleSafe bounds [(program p₀ p₁).on b M] initial
    rw [scheduleSafe_singleton]
    exact (Actual.candidate_safe M sxb sxm sxk sw sob som sok n B eps bounds s).mp safe
  · change runSchedule [(program p₀ p₁).on a M] initial=some final
    rw [runSchedule_singleton]; exact ran
  · change runSchedule [(program p₀ p₁).on b M] initial=some final
    rw [runSchedule_singleton]
    exact (Actual.candidate_run M sxb sxm sxk sw sob som sok n B eps s).symm.trans ran
  · intro o j active; rfl

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io 1 1 1 1 1 1 1 1 1 0 0).Inputs,
      IO.FP.admissible 1 1 1 1 1 1 1 1 1 0 0 vals ∧
      StandardInputs (IO.FP.io 1 1 1 1 1 1 1 1 1 0 0) vals ∧
      ∃ bounds s, (IO.FP.io 1 1 1 1 1 1 1 1 1 0 0).InBounds bounds vals ∧
        (IO.FP.io 1 1 1 1 1 1 1 1 1 0 0).InputCells vals s := by
  let io := IO.FP.io 1 1 1 1 1 1 1 1 1 0 0
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    {mem:=fun _ _=>Cell.mk .fp32 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i
      all_goals change Fin 1 × Fin 1 × PUnit at j
      all_goals have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j; have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RmsnormImplementation.RoundedFP
