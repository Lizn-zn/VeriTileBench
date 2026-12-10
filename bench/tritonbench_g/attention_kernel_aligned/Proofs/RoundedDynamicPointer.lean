import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedOffsetList
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 30000

theorem ptr_statement (A : Algebra Ext) (s : State Ext) (name : String) (reg : RegionName) (base offset : String)
    (parent block strides : List Nat) (d : Nat) :
    let st : ComputeStmt := .assign .blockPtr block name (.alg (.makeBlockPtrDynOffsets reg (.ref .nat [] base)
      parent block strides [.mul .nat .nil (.ref .nat [] offset) (.constNat d),.constNat 0]))
    step A st s=step (totalize A) st s ∧ ∀ b,Safety.stepSafe A b st s ↔ Safety.stepSafe (totalize A) b st s := by
  dsimp only
  constructor
  · simp only [step,evalExpr,evalOp_unfold]
    rw [offset_list A s offset d]
  · intro b
    have h (X : Algebra Ext) :
        Safety.stepSafe X b (.assign .blockPtr block name (.alg (.makeBlockPtrDynOffsets reg (.ref .nat [] base)
          parent block strides [.mul .nat .nil (.ref .nat [] offset) (.constNat d),.constNat 0]))) s := by
      rw [Safety.stepSafe_unfold]
      change Safety.safeExpr X b s (.alg (.makeBlockPtrDynOffsets reg (.ref .nat [] base)
        parent block strides [.mul .nat .nil (.ref .nat [] offset) (.constNat d),.constNat 0]))
      rw [Safety.safeExpr_unfold]
      change Safety.safeOp X none b s (.makeBlockPtrDynOffsets reg (.ref .nat [] base)
        parent block strides [.mul .nat .nil (.ref .nat [] offset) (.constNat d),.constNat 0])
      rw [Safety.safeOp_unfold]
      change Safety.safeOp X none b s (.ref .nat [] base) ∧
        ∀ off ∈ ([.mul .nat .nil (.ref .nat [] offset) (.constNat d),.constNat 0] : List (Op .nat [])),
          Safety.safeOp X none b s off
      constructor
      · rw [Safety.safeOp_unfold]
        trivial
      · intro off hm
        rw [List.mem_cons,List.mem_singleton] at hm
        rcases hm with e|e
        · subst off
          rw [Safety.safeOp_unfold]
          constructor <;> rw [Safety.safeOp_unfold] <;> trivial
        · subst off
          rw [Safety.safeOp_unfold]
          trivial
    exact iff_of_true (h A) (h (totalize A))

#axiomsClean ptr_statement
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
