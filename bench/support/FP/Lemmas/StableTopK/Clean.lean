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

def cleanCode (n : Nat) (scratch : Scratch) : ComputeKernel :=
  let visnan_ptr : RegionName := scratch.isnan
  let literal_nan_ptr : RegionName := scratch.nan
  let input0_ptr : RegionName := "input0"
  let vwhere_ptr : RegionName := scratch.clean
  triton {
    r2_z = tl.arange($(n))
    r2_value = tl.where(tl.load($(visnan_ptr) + ((((r2_z / $(4096)) % $(256)) * $(4096)) + (r2_z % $(4096))), dtype=tl.int1), tl.load($(literal_nan_ptr) + $(0), dtype=tl.bfloat16), tl.load($(input0_ptr) + ((((r2_z / $(4096)) % $(256)) * $(4096)) + (r2_z % $(4096))), dtype=tl.bfloat16))
    r2_value = r2_value.to(tl.bfloat16)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vwhere_ptr) + r2_z, r2_value)
  }

theorem clean_code (d : Scratch) : (stage2 d).surfaceBody=(cleanCode 1048576 d).surfaceBody := rfl

def cleanRun {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Scratch) (s : State α) :
    {t : State α // run M (cleanCode n d).surfaceBody s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [cleanCode,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs]
  rfl

theorem clean_safe {α : Type} [Inhabited α] (n : Nat) (M : Algebra α)
    (d : Scratch) (s : State α) (bounds : RegionName → Nat)
    (input : 1048576≤bounds "input0") (flags : 1048576≤bounds d.isnan)
    (literal : 1≤bounds d.nan) (result : n≤bounds d.clean) :
    Safety.traceSafeList M bounds (cleanCode n d).surfaceBody s := by
  simp [cleanCode,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
    Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs]
  repeat' apply And.intro
  all_goals first
    | exact literal
    | intro i; exact i.isLt.trans_le result
    | intro i; exact (address_bound i.val i.val).trans_le input
    | intro i; exact (address_bound i.val i.val).trans_le flags

theorem clean_frame {α : Type} [Inhabited α] (n : Nat) (M : Algebra α)
    (d : Scratch) (s : State α) (r : RegionName) (i : Nat) (outside : Or (r ≠ d.clean) (n ≤ i)) :
    (cleanRun n M d s).val.mem r i=s.mem r i := by
  simp only [cleanRun]
  exact dense_frame n d.clean _ _ r i outside

theorem same_clean {α : Type} [Inhabited α] (n : Nat) (M : Algebra α)
    (a b : Scratch) (s t : State α) (inputs : Agree 1048576 s t "input0" "input0")
    (flags : Agree 1048576 s t a.isnan b.isnan) (literal : Agree 1 s t a.nan b.nan) :
    Agree n (cleanRun n M a s).val (cleanRun n M b t).val a.clean b.clean := by
  intro i
  simp only [cleanRun]
  rw [dense_at n a.clean _ _ i.val i.isLt,dense_at n b.clean _ _ i.val i.isLt]
  let offset : Fin 1048576 := ⟨readIndex 4096 256 i.val i.val,address_bound i.val i.val⟩
  have hInput := inputs offset
  have hFlags := flags offset
  have hNaN := literal 0
  simp only [offset,readIndex,show (0 : Fin 1).val=0 by rfl] at hInput hFlags hNaN
  simp only [integralMod,ofFloat,toFloat,hInput,hFlags,hNaN]

#axiomsClean clean_safe
#axiomsClean same_clean

end
end VeriTile.Triton.FP.StableTopKScratch
