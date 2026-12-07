import bench.support.FP.Lemmas.SiTU.Forward

/-! The bounded-tanh/SiTU forward family at clamp bounds `a = 4.0`, `b = 25.0`.
The kernels, IO and equivalence are the shared family in
`SiTUForwardFamily` instantiated with these literals. -/
namespace VeriTile.Triton.FP.SiTUForward4x25
open Structural PointwiseScratch DenseRoundtrip
open scoped VeriTile.Spec
noncomputable section

abbrev source := SiTUForwardFamily.source 4.0 25.0
abbrev io := SiTUForwardFamily.io
abbrev pipeline {α : Type} (M : Algebra α) := SiTUForwardFamily.pipeline 4.0 25.0 M

theorem equivalent {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (allowed : (io α n).Inputs → Prop) :
    (pipeline M Bool.false n allowed).Equivalent (pipeline M Bool.true n allowed) :=
  SiTUForwardFamily.equivalent 4.0 25.0 M n bounded allowed

#axiomsClean equivalent
end
end VeriTile.Triton.FP.SiTUForward4x25
