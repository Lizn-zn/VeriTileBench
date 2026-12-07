import bench.support.FP.Lemmas.BaddbmmMask.CaptureTrace
namespace VeriTile.Triton.FP.BaddbmmMask
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section

theorem run_with_postcondition {α : Type} [Inhabited α] {M : Algebra α} {bounds : RegionName → Nat}
    {code : List ComputeStmt} {s : State α}
    (next : {t : State α // run M code s=some t})
    (safe : Safety.traceSafeList M bounds code s) (post : State α → Prop)
    (holds : post next.val) :
    ∃ out, Trace M bounds code s out ∧ post out :=
  ⟨next.val,⟨next.property,safe⟩,holds⟩

#axiomsClean run_with_postcondition
end
end VeriTile.Triton.FP.BaddbmmMask
