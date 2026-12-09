import bench.support.FP.Lemmas.StableTopK.ScratchBase
namespace VeriTile.Triton.FP.StableTopKScratch
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

attribute [local irreducible] TileShape.allIndices

def flagsCode (n : Nat) (scratch : Scratch) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let visnan_ptr : RegionName := scratch.isnan
  triton {
    r1_z = tl.arange($(n))
    r1_value = (tl.load($(input0_ptr) + ((((r1_z / $(4096)) % $(256)) * $(4096)) + (r1_z % $(4096))), dtype=tl.bfloat16) != tl.load($(input0_ptr) + ((((r1_z / $(4096)) % $(256)) * $(4096)) + (r1_z % $(4096))), dtype=tl.bfloat16))
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(visnan_ptr) + r1_z, r1_value)
  }

theorem flags_code (d : Scratch) : (stage1 d).surfaceBody=(flagsCode 1048576 d).surfaceBody := rfl

def flagsRun {α : Type} [Inhabited α] (n : Nat) (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Scratch) (s : State α) :
    {t : State α // run (model rest eq lt) (flagsCode n d).surfaceBody s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [flagsCode,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,comparison_eq]
  rfl

theorem flags_safe {α : Type} [Inhabited α] (n : Nat) (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Scratch) (s : State α) (bounds : RegionName → Nat)
    (input : 1048576≤bounds "input0") (flags : n≤bounds d.isnan) :
    Safety.traceSafeList (model rest eq lt) bounds (flagsCode n d).surfaceBody s := by
  simp [flagsCode,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
    Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,comparison_eq]
  repeat' apply And.intro
  all_goals first
    | intro i; exact i.isLt.trans_le flags
    | intro i; exact (address_bound i.val i.val).trans_le input

theorem flags_frame {α : Type} [Inhabited α] (n : Nat) (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Scratch) (s : State α) (r : RegionName) (i : Nat) (outside : Or (r ≠ d.isnan) (n ≤ i)) :
    (flagsRun n rest eq lt d s).val.mem r i=s.mem r i := by
  simp only [flagsRun]
  exact dense_frame n d.isnan _ _ r i outside

theorem same_flags {α : Type} [Inhabited α] (n : Nat) (rest : Algebra α) (eq lt : α→α→Bool)
    (a b : Scratch) (s t : State α) (inputs : Agree 1048576 s t "input0" "input0") :
    Agree n (flagsRun n rest eq lt a s).val (flagsRun n rest eq lt b t).val a.isnan b.isnan := by
  intro i
  simp only [flagsRun]
  rw [dense_at n a.isnan _ _ i.val i.isLt,dense_at n b.isnan _ _ i.val i.isLt]
  have read : s.mem "input0" (readIndex 4096 256 i.val i.val)=
      t.mem "input0" (readIndex 4096 256 i.val i.val) := inputs ⟨_,address_bound i.val i.val⟩
  simp only [readIndex] at read
  simp only [integralMod,ofFloat,toFloat,read]


#axiomsClean flags_safe
#axiomsClean same_flags

end
end VeriTile.Triton.FP.StableTopKScratch
