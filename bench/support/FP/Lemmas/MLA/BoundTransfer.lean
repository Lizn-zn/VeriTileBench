import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Triton.FP.AbsorbCandidateBounds
open VeriTile Triton FP.Structural

/-- A bound change affects statement safety but leaves execution and the
predecessor state of each statement fixed. -/
def Transfers {α : Type} [Inhabited α] (M : Algebra α)
    (sourceBounds targetBounds : RegionName → Nat) (code : List ComputeStmt) : Prop :=
  ∀ stmt ∈ code, ∀ s,
    Safety.stepSafe M sourceBounds stmt s → Safety.stepSafe M targetBounds stmt s

theorem trace {α : Type} [Inhabited α] (M : Algebra α)
    (sourceBounds targetBounds : RegionName → Nat) (code : List ComputeStmt)
    (localSafety : Transfers M sourceBounds targetBounds code) (s : State α)
    (safe : Safety.traceSafeList M sourceBounds code s) :
    Safety.traceSafeList M targetBounds code s := by
  induction code generalizing s with
  | nil => simp [Safety.traceSafeList]
  | cons stmt rest ih =>
    simp only [Safety.traceSafeList] at safe ⊢
    refine ⟨localSafety stmt (List.mem_cons_self ..) s safe.1, ?_⟩
    have tail : Transfers M sourceBounds targetBounds rest := by
      intro next member t safeNext
      exact localSafety next (List.mem_cons_of_mem _ member) t safeNext
    cases stepped : step M stmt s with
    | none => trivial
    | some next =>
      exact ih tail next (by simpa only [stepped] using safe.2)

theorem range {α : Type} [Inhabited α] (M : Algebra α)
    (sourceBounds targetBounds : RegionName → Nat)
    (index : RegName) (start stop stride : Nat) (body : List ComputeStmt)
    (localSafety : Transfers M sourceBounds targetBounds body) (s : State α)
    (safe : Safety.rangeSafe M sourceBounds index start stop stride body s) :
    Safety.rangeSafe M targetBounds index start stop stride body s := by
  rw [Safety.rangeSafe] at safe ⊢
  by_cases empty : stride = 0
  · simp only [empty, if_true]
  · simp only [empty, if_false] at safe ⊢
    by_cases within : start < stop
    · simp only [within, if_true] at safe ⊢
      let seeded := s.setReg index .nat [] (fun _ => start)
      refine ⟨trace M sourceBounds targetBounds body localSafety seeded safe.1, ?_⟩
      cases ran : FP.Structural.run M body seeded with
      | none => simpa only [seeded, ran]
      | some next =>
        have tail : Safety.rangeSafe M sourceBounds index (start + stride) stop stride body next := by
          simpa only [seeded, ran] using safe.2
        simpa only [seeded, ran] using
          range M sourceBounds targetBounds index (start + stride) stop stride body localSafety next tail
    · simp only [within, if_false]
termination_by stop - start
decreasing_by omega

theorem dynamicRange {α : Type} [Inhabited α] (M : Algebra α)
    (sourceBounds targetBounds : RegionName → Nat) (index : RegName)
    (start stop stride : Op .nat []) (body : List ComputeStmt)
    (startSafe : ∀ s, Safety.safeOp M none sourceBounds s start → Safety.safeOp M none targetBounds s start)
    (stopSafe : ∀ s, Safety.safeOp M none sourceBounds s stop → Safety.safeOp M none targetBounds s stop)
    (strideSafe : ∀ s, Safety.safeOp M none sourceBounds s stride → Safety.safeOp M none targetBounds s stride)
    (localSafety : Transfers M sourceBounds targetBounds body) (s : State α)
    (safe : Safety.stepSafe M sourceBounds (.forRangeDyn index start stop stride body) s) :
    Safety.stepSafe M targetBounds (.forRangeDyn index start stop stride body) s := by
  simp only [Safety.stepSafe] at safe ⊢
  refine ⟨startSafe s safe.1, stopSafe s safe.2.1, strideSafe s safe.2.2.1, ?_⟩
  have inner := safe.2.2.2
  cases a : evalOp M none start s <;>
    cases b : evalOp M none stop s <;>
    cases d : evalOp M none stride s <;> simp only [a,b,d] at inner ⊢
  exact range M sourceBounds targetBounds index _ _ _ body localSafety s inner

theorem empty {α : Type} [Inhabited α] {M : Algebra α}
    {source target : RegionName → Nat} : Transfers M source target [] := by
  intro _ listed
  exact (List.not_mem_nil listed).elim

theorem cons {α : Type} [Inhabited α] {M : Algebra α}
    {source target : RegionName → Nat} {head : ComputeStmt} {tail : List ComputeStmt}
    (first : ∀ s, Safety.stepSafe M source head s → Safety.stepSafe M target head s)
    (rest : Transfers M source target tail) : Transfers M source target (head :: tail) := by
  intro stmt member s safe
  cases List.mem_cons.mp member with
  | inl here => subst stmt; exact first s safe
  | inr after => exact rest stmt after s safe

theorem append {α : Type} [Inhabited α] {M : Algebra α}
    {source target : RegionName → Nat} {left right : List ComputeStmt}
    (first : Transfers M source target left) (next : Transfers M source target right) :
    Transfers M source target (left ++ right) := by
  intro stmt member s safe
  cases List.mem_append.mp member with
  | inl here => exact first stmt here s safe
  | inr here => exact next stmt here s safe

/-- Use a proof of equal capacities for the regions named in the source slice. -/
macro "prove_bound_transfer " sameBounds:ident : tactic => `(tactic|
  repeat' first
    | apply VeriTile.Triton.FP.AbsorbCandidateBounds.empty
    | apply VeriTile.Triton.FP.AbsorbCandidateBounds.cons
    | apply VeriTile.Triton.FP.AbsorbCandidateBounds.dynamicRange
    | (intro s safe
       simpa (disch := kernel_decide) only
         [Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
          Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold,
          Safety.addressSafe_unfold, Region.cast_id, $sameBounds:ident] using safe))

#axiomsClean trace
#axiomsClean range
#axiomsClean dynamicRange

end VeriTile.Triton.FP.AbsorbCandidateBounds
