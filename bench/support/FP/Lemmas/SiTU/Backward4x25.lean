import bench.support.FP.Lemmas.SiTU.Backward

/-! The bounded-tanh/SiTU backward family at clamp bounds `a = 4.0`, `b = 25.0`.
The kernels, IO and equivalence are the shared family in
`SiTUBackwardFamily` instantiated with these literals. -/
namespace VeriTile.Triton.FP.SiTUAsymmetricBackward
open Structural PointwiseScratch DenseRoundtrip
open scoped VeriTile.Spec
noncomputable section

abbrev source := SiTUBackwardFamily.source 4.0 25.0
abbrev io := SiTUBackwardFamily.io
abbrev pipeline {α : Type} (M : Algebra α) := SiTUBackwardFamily.pipeline 4.0 25.0 M

theorem equivalent {α : Type} [Inhabited α] (M : Algebra α)
    (allowed : (io α).Inputs → Prop) :
    (pipeline M Bool.false allowed).Equivalent (pipeline M Bool.true allowed) :=
  SiTUBackwardFamily.equivalent 4.0 25.0 M allowed

#axiomsClean equivalent
end
end VeriTile.Triton.FP.SiTUAsymmetricBackward
