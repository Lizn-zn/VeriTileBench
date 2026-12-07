import bench.support.FP.Lemmas.StableTopK.Trace
namespace VeriTile.Triton.FP.BaddbmmMask
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section

theorem captureTrace {α : Type} [Inhabited α] {M : Algebra α} {b : RegionName→Nat}
    {cmd : List ComputeStmt} {s : State α}
    (done : {t : State α // run M cmd s=some t}) (safe : Safety.traceSafeList M b cmd s) :
    ∃ t, Trace M b cmd s t ∧ t=done.val :=
  ⟨done.val,⟨done.property,safe⟩,rfl⟩

#axiomsClean captureTrace
end
end VeriTile.Triton.FP.BaddbmmMask
