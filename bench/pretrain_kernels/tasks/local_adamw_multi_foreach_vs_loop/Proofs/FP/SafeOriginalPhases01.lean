import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original_phase_safe_064 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 64 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 64 32 (by decide) i).val) := by
  fin_cases i
  · exact original64_safe M bounds wide.b0 wide.b67 (t.states 64)
  · exact original65_safe M bounds wide.b66 wide.b68 (t.states 65)
  · exact original66_safe M bounds wide.b69 (t.states 66)
  · exact original67_safe M bounds wide.b69 wide.b66 wide.b70 (t.states 67)
  · exact original68_safe M bounds wide.b70 wide.b71 (t.states 68)
  · exact original69_safe M bounds wide.b71 wide.b72 (t.states 69)
  · exact original70_safe M bounds wide.b72 wide.b73 (t.states 70)
  · exact original71_safe M bounds wide.b67 wide.b68 wide.b73 wide.b74 (t.states 71)
  · exact original72_safe M bounds wide.b1 wide.b75 (t.states 72)
  · exact original73_safe M bounds wide.b0 wide.b76 (t.states 73)
  · exact original74_safe M bounds wide.b75 wide.b77 (t.states 74)
  · exact original75_safe M bounds wide.b78 (t.states 75)
  · exact original76_safe M bounds wide.b78 wide.b75 wide.b79 (t.states 76)
  · exact original77_safe M bounds wide.b79 wide.b80 (t.states 77)
  · exact original78_safe M bounds wide.b80 wide.b81 (t.states 78)
  · exact original79_safe M bounds wide.b81 wide.b82 (t.states 79)
  · exact original80_safe M bounds wide.b76 wide.b77 wide.b82 wide.b83 (t.states 80)
  · exact original81_safe M bounds wide.b1 wide.b84 (t.states 81)
  · exact original82_safe M bounds wide.b0 wide.b85 (t.states 82)
  · exact original83_safe M bounds wide.b84 wide.b86 (t.states 83)
  · exact original84_safe M bounds wide.b87 (t.states 84)
  · exact original85_safe M bounds wide.b87 wide.b84 wide.b88 (t.states 85)
  · exact original86_safe M bounds wide.b88 wide.b89 (t.states 86)
  · exact original87_safe M bounds wide.b89 wide.b90 (t.states 87)
  · exact original88_safe M bounds wide.b90 wide.b91 (t.states 88)
  · exact original89_safe M bounds wide.b85 wide.b86 wide.b91 wide.b92 (t.states 89)
  · exact original90_safe M bounds wide.b1 wide.b93 (t.states 90)
  · exact original91_safe M bounds wide.b0 wide.b94 (t.states 91)
  · exact original92_safe M bounds wide.b93 wide.b95 (t.states 92)
  · exact original93_safe M bounds wide.b96 (t.states 93)
  · exact original94_safe M bounds wide.b96 wide.b93 wide.b97 (t.states 94)
  · exact original95_safe M bounds wide.b97 wide.b98 (t.states 95)

#axiomsClean original_phase_safe_064

theorem original_phase_safe_096 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 96 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 96 32 (by decide) i).val) := by
  fin_cases i
  · exact original96_safe M bounds wide.b98 wide.b99 (t.states 96)
  · exact original97_safe M bounds wide.b99 wide.b100 (t.states 97)
  · exact original98_safe M bounds wide.b94 wide.b95 wide.b100 wide.b101 (t.states 98)
  · exact original99_safe M bounds wide.b1 wide.b102 (t.states 99)
  · exact original100_safe M bounds wide.b0 wide.b103 (t.states 100)
  · exact original101_safe M bounds wide.b102 wide.b104 (t.states 101)
  · exact original102_safe M bounds wide.b105 (t.states 102)
  · exact original103_safe M bounds wide.b105 wide.b102 wide.b106 (t.states 103)
  · exact original104_safe M bounds wide.b106 wide.b107 (t.states 104)
  · exact original105_safe M bounds wide.b107 wide.b108 (t.states 105)
  · exact original106_safe M bounds wide.b108 wide.b109 (t.states 106)
  · exact original107_safe M bounds wide.b103 wide.b104 wide.b109 wide.b110 (t.states 107)
  · exact original108_safe M bounds wide.b1 wide.b111 (t.states 108)
  · exact original109_safe M bounds wide.b0 wide.b112 (t.states 109)
  · exact original110_safe M bounds wide.b111 wide.b113 (t.states 110)
  · exact original111_safe M bounds wide.b114 (t.states 111)
  · exact original112_safe M bounds wide.b114 wide.b111 wide.b115 (t.states 112)
  · exact original113_safe M bounds wide.b115 wide.b116 (t.states 113)
  · exact original114_safe M bounds wide.b116 wide.b117 (t.states 114)
  · exact original115_safe M bounds wide.b117 wide.b118 (t.states 115)
  · exact original116_safe M bounds wide.b112 wide.b113 wide.b118 wide.b119 (t.states 116)
  · exact original117_safe M bounds wide.b1 wide.b120 (t.states 117)
  · exact original118_safe M bounds wide.b0 wide.b121 (t.states 118)
  · exact original119_safe M bounds wide.b120 wide.b122 (t.states 119)
  · exact original120_safe M bounds wide.b123 (t.states 120)
  · exact original121_safe M bounds wide.b123 wide.b120 wide.b124 (t.states 121)
  · exact original122_safe M bounds wide.b124 wide.b125 (t.states 122)
  · exact original123_safe M bounds wide.b125 wide.b126 (t.states 123)
  · exact original124_safe M bounds wide.b126 wide.b127 (t.states 124)
  · exact original125_safe M bounds wide.b121 wide.b122 wide.b127 wide.b128 (t.states 125)
  · exact original126_safe M bounds wide.b1 wide.b129 (t.states 126)
  · exact original127_safe M bounds wide.b0 wide.b130 (t.states 127)

#axiomsClean original_phase_safe_096

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
