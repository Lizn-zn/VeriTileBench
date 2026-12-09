import bench.tritonbench_g.bgmv_expand_slice.Proofs.RoundedExecution
import VeriTile.Triton.Float.StructuralSafety
import bench.tritonbench_g.bgmv_expand_slice.Proofs.SourceSafety

/-! Actual signed metadata, masked X/W/Y accesses and the loop safety connection. -/

namespace VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.Actual
open VeriTile.Triton FP.Structural Direct Direct.FPValues Signed.Program
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
variable {A : Type} [Inhabited A]

theorem prelude_safe (M : Algebra A) (R : Reduction A) (h : Call)
    (batch row : Nat) (s : State A) (bounds : RegionName → Nat)
    (metadata : batch<bounds "Indices") :
    Safety.traceSafeList (machine M R) bounds (prelude h) (entry h batch row s) := by
  simpa [prelude,code,Surface.source,Kernels.source,Kernels.outputFirst,Pasted._bgmv_expand_slice_kernel,Pasted._bgmv_expand_slice_kernel_candidateKernel,ComputeKernel.surfaceBody,entry,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,run,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    Region.cast,State.setReg] using metadata

theorem setup_safe (M : Algebra A) (R : Reduction A) (h : Call)
    (batch row slot : Nat) (s : State A) (metadata : (data s).indices batch=(slot:Int))
    (bounds : RegionName → Nat)
    (input : ∀ j : Fin h.BK,h.even=Bool.true ∨ j.val<h.K → batch*h.K+j.val<bounds "X") :
    Safety.traceSafeList (machine M R) bounds (setup h) (preguard M R h batch row s).val := by
  rcases h with ⟨batches,adapters,N,K,columns,slice,BK,positive,covered,inside,ev,evExact,adds,ity,wty,oty⟩
  cases ev
  all_goals
    simp (maxSteps := 500000) [setup,castSetup,beforeCast,castYes,active,code,Surface.source,Kernels.source,Kernels.outputFirst,Pasted._bgmv_expand_slice_kernel,Pasted._bgmv_expand_slice_kernel_candidateKernel,ComputeKernel.surfaceBody,
      Source.conditional?,Source.intRange?,preguard,entry,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
      Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
      Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      step,run,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      machine,ComputeDType.eraseDType,
      numeric,integralFloorDiv,integralMod,numericLt,numericLe,numericEq,natLt,bop,
      State.setReg,ofFloat,toFloat,Region.cast,
      ←Int.natCast_add,←Int.natCast_mul,-Nat.cast_add,-Nat.cast_mul]
  · intro j hj
    exact input j (Or.inr (by exact_mod_cast hj))
  · intro j
    exact input j (Or.inl rfl)

theorem body_safe (M : Algebra A) (R : Reduction A) (h : Call)
    (batch row slot : Nat) (s : State A) (metadata : (data s).indices batch=(slot:Int))
    (positiveN : 0<h.N) (bounds : RegionName → Nat)
    (weights : ∀ j : Fin h.BK,j.val<h.K → slot*(h.N*h.K)+row*h.K+j.val<bounds "W")
    (output : batch*h.columns+row+h.slice<bounds "Y") :
    Safety.traceSafeList (machine M R) bounds (body h) (firstEntry M R h batch row slot s metadata) := by
  have length := signed_length h positiveN
  have metaRead : (s.mem "Indices" batch).read .int=(slot:Int) := metadata
  rcases h with ⟨batches,adapters,N,K,columns,slice,BK,positive,covered,inside,ev,evExact,adds,ity,wty,oty⟩
  change ((N:Int)+N-1)/N=1 at length
  have nonzero : N≠0 := by change 0<N at positiveN;omega
  have length_cast : ((↑(N+N):Int)-1)/(N:Int)=1 := by simpa only [Int.natCast_add] using length
  have positive_sum : ¬((N:Int)+N<1) := by change 0<N at positiveN;omega
  have positive_new : ¬((N : Int)+((N : Int)-1)<0) := by change 0<N at positiveN; omega
  have length_new : ((N : Int)+((N : Int)-1))/(N : Int)=1 := by
    rw [show (N : Int)+((N : Int)-1)=(N : Int)+N-1 by omega]
    exact length
  cases ev <;> cases adds
  all_goals
    simp (maxSteps := 1000000) [body,castYes,active,code,Surface.source,Kernels.source,Kernels.outputFirst,Pasted._bgmv_expand_slice_kernel,Pasted._bgmv_expand_slice_kernel_candidateKernel,ComputeKernel.surfaceBody,
      Source.conditional?,Source.intRange?,firstEntry,preloop,preguard,entry,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
      Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
      Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      step,run,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      machine,ComputeDType.eraseDType,
      numeric,integralFloorDiv,integralMod,numericLt,numericLe,numericEq,natLt,bop,
      State.setReg,ofFloat,toFloat,Region.cast,FP.Structural.store,
      ←Int.natCast_ediv,length,length_cast,nonzero,positive_sum,positive_new,length_new,metaRead,
      ←Int.natCast_add,←Int.natCast_mul,-Nat.cast_add,-Nat.cast_mul]
  all_goals repeat' constructor
  all_goals intros
  all_goals first
    | omega
    | have zero : (‹Fin 256›).val=0 := by omega
      simpa [zero,Nat.mul_comm,Nat.add_assoc] using weights ‹Fin BK› (by omega)

theorem source_safe (M : Algebra A) (R : Reduction A) (h : Call)
    (p : Geometry.Program h) (s : State A)
    (valid : (data s).indices p.batch=-1 ∨ 0≤(data s).indices p.batch)
    (bounds : RegionName → Nat) (indices : p.batch<bounds "Indices")
    (input : (data s).indices p.batch≠-1 →
      ∀ j : Fin h.BK,h.even=Bool.true ∨ j.val<h.K → p.batch*h.K+j.val<bounds "X")
    (weights : (data s).indices p.batch≠-1 →
      ∀ j : Fin h.BK,j.val<h.K →
        ((data s).indices p.batch).toNat*(h.N*h.K)+p.row*h.K+j.val<bounds "W")
    (output : (data s).indices p.batch≠-1 → FPGrid.address h p<bounds "Y") :
    (invocation M R h p.batch p.row).Safe bounds s := by
  change Safety.traceSafeList (machine M R) bounds (code h) (entry h p.batch p.row s)
  rw [complete_code,Safety.traceSafeList_append]
  refine ⟨prelude_safe M R h p.batch p.row s bounds indices,?_⟩
  intro t ran
  have same := Option.some.inj ((preguard M R h p.batch p.row s).property.symm.trans ran)
  subst t
  rw [Safety.traceSafeList_cons]
  refine ⟨?_,fun _ _ => Safety.traceSafeList_nil _ _ _⟩
  simp only [Safety.stepSafe_unfold]
  refine ⟨?_,?_⟩
  · change Safety.safeOp (machine M R) none bounds _
      (.boolNot (.eq .int .nil (.ref .int [] "lora_index") (.constInt (-1))))
    simp only [Safety.safeOp_unfold,true_and]
  rw [condition_eval]
  by_cases skipped : (data s).indices p.batch=-1
  · simp [skipped]
  · simp only [skipped,ne_eq,not_false_eq_true,decide_true,↓reduceIte]
    have metadata : (data s).indices p.batch=(((data s).indices p.batch).toNat:Int) :=
      (Int.toNat_of_nonneg (valid.resolve_left skipped)).symm
    have positiveN : 0<h.N := by have := p.rowInside;omega
    rw [active_safety_decomposition,Safety.traceSafeList_append]
    refine ⟨setup_safe M R h p.batch p.row _ s metadata bounds (input skipped),?_⟩
    intro t ran
    have same := Option.some.inj ((preloop M R h p.batch p.row _ s metadata).property.symm.trans ran)
    subst t
    rw [Safety.traceSafeList_cons]
    refine ⟨?_,fun _ _ => Safety.traceSafeList_nil _ _ _⟩
    exact PublicExecution.loop_safe (machine M R) h _ _ bounds
      (preloop_length M R h p.batch p.row _ s metadata positiveN)
      (body_safe M R h p.batch p.row _ s metadata positiveN bounds
        (weights skipped) (output skipped))
      (iteration M R h p.batch p.row _ s metadata).property


#axiomsClean source_safe
#axiomsClean prelude_safe
#axiomsClean setup_safe
#axiomsClean body_safe
end
end VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.Actual
