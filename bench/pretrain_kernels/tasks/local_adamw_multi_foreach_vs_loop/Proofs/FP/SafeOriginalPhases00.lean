import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original_phase_safe_000 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 0 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 0 32 (by decide) i).val) := by
  fin_cases i
  · exact original0_safe M bounds wide.b1 wide.b3 (t.states 0)
  · exact original1_safe M bounds wide.b0 wide.b4 (t.states 1)
  · exact original2_safe M bounds wide.b3 wide.b5 (t.states 2)
  · exact original3_safe M bounds wide.b6 (t.states 3)
  · exact original4_safe M bounds wide.b6 wide.b3 wide.b7 (t.states 4)
  · exact original5_safe M bounds wide.b7 wide.b8 (t.states 5)
  · exact original6_safe M bounds wide.b8 wide.b9 (t.states 6)
  · exact original7_safe M bounds wide.b9 wide.b10 (t.states 7)
  · exact original8_safe M bounds wide.b4 wide.b5 wide.b10 wide.b11 (t.states 8)
  · exact original9_safe M bounds wide.b1 wide.b12 (t.states 9)
  · exact original10_safe M bounds wide.b0 wide.b13 (t.states 10)
  · exact original11_safe M bounds wide.b12 wide.b14 (t.states 11)
  · exact original12_safe M bounds wide.b15 (t.states 12)
  · exact original13_safe M bounds wide.b15 wide.b12 wide.b16 (t.states 13)
  · exact original14_safe M bounds wide.b16 wide.b17 (t.states 14)
  · exact original15_safe M bounds wide.b17 wide.b18 (t.states 15)
  · exact original16_safe M bounds wide.b18 wide.b19 (t.states 16)
  · exact original17_safe M bounds wide.b13 wide.b14 wide.b19 wide.b20 (t.states 17)
  · exact original18_safe M bounds wide.b1 wide.b21 (t.states 18)
  · exact original19_safe M bounds wide.b0 wide.b22 (t.states 19)
  · exact original20_safe M bounds wide.b21 wide.b23 (t.states 20)
  · exact original21_safe M bounds wide.b24 (t.states 21)
  · exact original22_safe M bounds wide.b24 wide.b21 wide.b25 (t.states 22)
  · exact original23_safe M bounds wide.b25 wide.b26 (t.states 23)
  · exact original24_safe M bounds wide.b26 wide.b27 (t.states 24)
  · exact original25_safe M bounds wide.b27 wide.b28 (t.states 25)
  · exact original26_safe M bounds wide.b22 wide.b23 wide.b28 wide.b29 (t.states 26)
  · exact original27_safe M bounds wide.b1 wide.b30 (t.states 27)
  · exact original28_safe M bounds wide.b0 wide.b31 (t.states 28)
  · exact original29_safe M bounds wide.b30 wide.b32 (t.states 29)
  · exact original30_safe M bounds wide.b33 (t.states 30)
  · exact original31_safe M bounds wide.b33 wide.b30 wide.b34 (t.states 31)

#axiomsClean original_phase_safe_000

theorem original_phase_safe_032 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 32 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 32 32 (by decide) i).val) := by
  fin_cases i
  · exact original32_safe M bounds wide.b34 wide.b35 (t.states 32)
  · exact original33_safe M bounds wide.b35 wide.b36 (t.states 33)
  · exact original34_safe M bounds wide.b36 wide.b37 (t.states 34)
  · exact original35_safe M bounds wide.b31 wide.b32 wide.b37 wide.b38 (t.states 35)
  · exact original36_safe M bounds wide.b1 wide.b39 (t.states 36)
  · exact original37_safe M bounds wide.b0 wide.b40 (t.states 37)
  · exact original38_safe M bounds wide.b39 wide.b41 (t.states 38)
  · exact original39_safe M bounds wide.b42 (t.states 39)
  · exact original40_safe M bounds wide.b42 wide.b39 wide.b43 (t.states 40)
  · exact original41_safe M bounds wide.b43 wide.b44 (t.states 41)
  · exact original42_safe M bounds wide.b44 wide.b45 (t.states 42)
  · exact original43_safe M bounds wide.b45 wide.b46 (t.states 43)
  · exact original44_safe M bounds wide.b40 wide.b41 wide.b46 wide.b47 (t.states 44)
  · exact original45_safe M bounds wide.b1 wide.b48 (t.states 45)
  · exact original46_safe M bounds wide.b0 wide.b49 (t.states 46)
  · exact original47_safe M bounds wide.b48 wide.b50 (t.states 47)
  · exact original48_safe M bounds wide.b51 (t.states 48)
  · exact original49_safe M bounds wide.b51 wide.b48 wide.b52 (t.states 49)
  · exact original50_safe M bounds wide.b52 wide.b53 (t.states 50)
  · exact original51_safe M bounds wide.b53 wide.b54 (t.states 51)
  · exact original52_safe M bounds wide.b54 wide.b55 (t.states 52)
  · exact original53_safe M bounds wide.b49 wide.b50 wide.b55 wide.b56 (t.states 53)
  · exact original54_safe M bounds wide.b1 wide.b57 (t.states 54)
  · exact original55_safe M bounds wide.b0 wide.b58 (t.states 55)
  · exact original56_safe M bounds wide.b57 wide.b59 (t.states 56)
  · exact original57_safe M bounds wide.b60 (t.states 57)
  · exact original58_safe M bounds wide.b60 wide.b57 wide.b61 (t.states 58)
  · exact original59_safe M bounds wide.b61 wide.b62 (t.states 59)
  · exact original60_safe M bounds wide.b62 wide.b63 (t.states 60)
  · exact original61_safe M bounds wide.b63 wide.b64 (t.states 61)
  · exact original62_safe M bounds wide.b58 wide.b59 wide.b64 wide.b65 (t.states 62)
  · exact original63_safe M bounds wide.b1 wide.b66 (t.states 63)

#axiomsClean original_phase_safe_032

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
