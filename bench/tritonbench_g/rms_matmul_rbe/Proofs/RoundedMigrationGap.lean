import bench.tritonbench_g.rms_matmul_rbe.FPEquiv
import bench.tritonbench_g.rms_matmul_rbe.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.RmsMatmulRbeScalarDomain.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000

private def actualProgram (eps theta : Ext) (pid : Nat → Nat) : LaunchProgram :=
  {arguments := [⟨"EPS",.real,[],fun _=>eps⟩,⟨"THETA",.real,[],fun _=>theta⟩],
    clearRegisters := Bool.true, pids := pid}

/-- The public list is a sequence of singleton launches, not one freely
permuted grid. Runtime arguments and register clearing remain intact. -/
theorem fixed_serialization (k : ComputeKernel) (eps theta : Ext) (order : List (Nat → Nat))
    (l : List (ComputeKernel × LaunchProgram)) :
    Serialization (launches k eps theta order) l ↔
      l=order.map (fun pid=>(k,actualProgram eps theta pid)) := by
  induction order generalizing l with
  | nil => exact serialization_nil_iff l
  | cons pid tail ih =>
    change Serialization (⟨k,[actualProgram eps theta pid]⟩::launches k eps theta tail) l ↔ _
    rw [serialization_cons_iff]
    constructor
    · rintro ⟨ps,rest,perm,serial,eq⟩
      rw [List.perm_singleton.mp perm,(ih rest).mp serial] at eq
      exact eq
    · intro eq
      refine ⟨[actualProgram eps theta pid],tail.map (fun pid=>(k,actualProgram eps theta pid)),List.Perm.refl _,(ih _).mpr rfl,?_⟩
      exact eq

private def sameCode (a b : ComputeKernel) : Prop :=
  ∀ (M : Algebra Ext) (s : State Ext), exec M a s=exec M b s ∧
    ∀ bounds, TraceSafe M bounds a s ↔ TraceSafe M bounds b s

private theorem fused_same (fp8 : Bool) (p : Fin 3 → Arguments) :
    sameCode (fused p (qkvCode Bool.false fp8 p)) (fused p (Pair.code fp8 p)) := by
  intro M s
  exact ⟨(Pair.qkv_run M fp8 p s).symm,fun bounds=>(Pair.qkv_safe M fp8 p bounds s).symm⟩

private theorem pasted_same (fp8 : Bool) (c : Pasted.ParentArguments) :
    sameCode (Pasted.pastedQKV Bool.false fp8 c) (Pasted.pastedQKV Bool.true fp8 c) := by
  intro M s
  change run M (Pasted.pastedQKV Bool.false fp8 c).surfaceBody s=run M (Pasted.pastedQKV Bool.true fp8 c).surfaceBody s ∧ _
  constructor
  · rw [Pasted.original_body,Pasted.candidate_body]
    exact (Pair.qkv_run M fp8 c.phase s).symm
  · intro bounds
    change Safety.traceSafeList M bounds (Pasted.pastedQKV Bool.false fp8 c).surfaceBody s ↔
      Safety.traceSafeList M bounds (Pasted.pastedQKV Bool.true fp8 c).surfaceBody s
    rw [Pasted.original_body,Pasted.candidate_body]
    exact (Pair.qkv_safe M fp8 c.phase bounds s).symm

private theorem schedule_same {a b : ComputeKernel} (h : sameCode a b) (M : Algebra Ext)
    (eps theta : Ext) (order : List (Nat → Nat)) (s : State Ext) :
    runSchedule (runsOn (order.map fun pid=>(a,actualProgram eps theta pid)) M) s =
      runSchedule (runsOn (order.map fun pid=>(b,actualProgram eps theta pid)) M) s ∧
    ∀ bounds, ScheduleSafe bounds (runsOn (order.map fun pid=>(a,actualProgram eps theta pid)) M) s ↔
      ScheduleSafe bounds (runsOn (order.map fun pid=>(b,actualProgram eps theta pid)) M) s := by
  simp only [runsOn,List.map_map,Function.comp_def]
  exact schedule_congruence (fun pid=> (actualProgram eps theta pid).on a M)
    (fun pid=> (actualProgram eps theta pid).on b M)
    (fun pid t=>(h M (((actualProgram eps theta pid).on a M).initial t)).1)
    (fun pid t bounds=>(h M (((actualProgram eps theta pid).on a M).initial t)).2 bounds) order s

/-- Every serialization of each *actual* source, on every algebra, yields
identical full state (including failure) and identical safety predicates. -/
theorem actual_fused (fp8 : Bool) (p : Fin 3 → Arguments) (eps theta : Ext)
    (order : List (Nat → Nat)) (M : Algebra Ext) (v : (IO.FP.io fp8 p order).Inputs)
    (xs ys : List (ComputeKernel × LaunchProgram))
    (hx : Serialization ((original fp8 p eps theta order).launches v) xs)
    (hy : Serialization ((candidate fp8 p eps theta order).launches v) ys) (s : State Ext) :
    runSchedule (runsOn xs M) s=runSchedule (runsOn ys M) s ∧
    ∀ bounds, ScheduleSafe bounds (runsOn xs M) s ↔ ScheduleSafe bounds (runsOn ys M) s := by
  rw [original,fixed_serialization] at hx
  rw [candidate,fixed_serialization] at hy
  rw [hx,hy]
  exact schedule_same (fused_same fp8 p) M eps theta order s

/-- The pasted Python parent has the same actual execution and safety on
both sides, without applying the old fixed-width numerical realization. -/
theorem actual_pasted (fp8 : Bool) (c : Pasted.ParentArguments) (eps theta : Ext)
    (order : List (Nat → Nat)) (M : Algebra Ext) (v : (IO.FP.io fp8 c.phase order).Inputs)
    (xs ys : List (ComputeKernel × LaunchProgram))
    (hx : Serialization ((originalPasted fp8 c eps theta order).launches v) xs)
    (hy : Serialization ((candidatePasted fp8 c eps theta order).launches v) ys) (s : State Ext) :
    runSchedule (runsOn xs M) s=runSchedule (runsOn ys M) s ∧
    ∀ bounds, ScheduleSafe bounds (runsOn xs M) s ↔ ScheduleSafe bounds (runsOn ys M) s := by
  rw [originalPasted,fixed_serialization] at hx
  rw [candidatePasted,fixed_serialization] at hy
  rw [hx,hy]
  exact schedule_same (pasted_same fp8 c) M eps theta order s

private theorem excludes_strong {P : RoundedExt.Pair}
    (h : ∀ M v xs ys, Serialization (P.original v) xs → Serialization (P.candidate v) ys →
      ∀ s, runSchedule (runsOn xs M) s=runSchedule (runsOn ys M) s) : ¬ P.Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let ys:=(P.candidate vals).flatMap fun l=>l.programs.map fun g=>(l.kernel,g)
  have hy : Serialization (P.candidate vals) ys := Serialization.listed _
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same:=h (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) vals xs ys hxs hy s
  rw [runs_eq_runsOn] at ar br
  rw [ar,br] at same
  cases same
  exact ne rfl

theorem no_strong_refutation (fp8 : Bool) (p : Fin 3 → Arguments) (eps theta : Ext) (order : List (Nat → Nat)) :
    ¬ ((original fp8 p eps theta order).pair (candidate fp8 p eps theta order)).Inequivalent :=
  excludes_strong (fun M v xs ys hx hy s=>(actual_fused fp8 p eps theta order M v xs ys hx hy s).1)

theorem no_strong_refutation_pasted (fp8 : Bool) (c : Pasted.ParentArguments) (eps theta : Ext) (order : List (Nat → Nat)) :
    ¬ ((originalPasted fp8 c eps theta order).pair (candidatePasted fp8 c eps theta order)).Inequivalent :=
  excludes_strong (fun M v xs ys hx hy s=>(actual_pasted fp8 c eps theta order M v xs ys hx hy s).1)

/-- The rounded K64 reduction permits explicit zero leaves. The Legacy
reduction certificate describes input leaves only, so the actual reduction
plans cannot be mapped to that interface leaf-for-leaf. -/
theorem padded_reduction_no_legacy_plan :
    ¬ ∃ p : RmsMatmulRbe.Reduction,
       (p.tree.leaves.map some).Perm
         (FP.Equational.ReductionPlan.withSeed 64).tree.leaves := by
  rintro ⟨p,h⟩
  have padding : none ∈ (FP.Equational.ReductionPlan.withSeed 64).tree.leaves := by
    simp [FP.Equational.ReductionPlan.withSeed,FP.Equational.ReductionTree.ofList_leaves]
  have impossible := h.symm.subset padding
  simp at impossible

#axiomsClean padded_reduction_no_legacy_plan
#axiomsClean fixed_serialization
#axiomsClean actual_fused
#axiomsClean actual_pasted
#axiomsClean no_strong_refutation
#axiomsClean no_strong_refutation_pasted
end
end VeriTile.Bench.Repairs.RmsMatmulRbeScalarDomain.RoundedFP
