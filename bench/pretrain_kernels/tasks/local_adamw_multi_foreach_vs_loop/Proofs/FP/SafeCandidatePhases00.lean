import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate_phase_safe_000 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 0 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 0 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate0_safe M bounds wide.b1 wide.b292 (t.states 0)
  · exact candidate1_safe M bounds wide.b1 wide.b293 (t.states 1)
  · exact candidate2_safe M bounds wide.b1 wide.b294 (t.states 2)
  · exact candidate3_safe M bounds wide.b1 wide.b295 (t.states 3)
  · exact candidate4_safe M bounds wide.b1 wide.b296 (t.states 4)
  · exact candidate5_safe M bounds wide.b1 wide.b297 (t.states 5)
  · exact candidate6_safe M bounds wide.b1 wide.b298 (t.states 6)
  · exact candidate7_safe M bounds wide.b1 wide.b299 (t.states 7)
  · exact candidate8_safe M bounds wide.b1 wide.b300 (t.states 8)
  · exact candidate9_safe M bounds wide.b1 wide.b301 (t.states 9)
  · exact candidate10_safe M bounds wide.b1 wide.b302 (t.states 10)
  · exact candidate11_safe M bounds wide.b1 wide.b303 (t.states 11)
  · exact candidate12_safe M bounds wide.b1 wide.b304 (t.states 12)
  · exact candidate13_safe M bounds wide.b1 wide.b305 (t.states 13)
  · exact candidate14_safe M bounds wide.b1 wide.b306 (t.states 14)
  · exact candidate15_safe M bounds wide.b1 wide.b307 (t.states 15)
  · exact candidate16_safe M bounds wide.b1 wide.b308 (t.states 16)
  · exact candidate17_safe M bounds wide.b1 wide.b309 (t.states 17)
  · exact candidate18_safe M bounds wide.b1 wide.b310 (t.states 18)
  · exact candidate19_safe M bounds wide.b1 wide.b311 (t.states 19)
  · exact candidate20_safe M bounds wide.b1 wide.b312 (t.states 20)
  · exact candidate21_safe M bounds wide.b1 wide.b313 (t.states 21)
  · exact candidate22_safe M bounds wide.b1 wide.b314 (t.states 22)
  · exact candidate23_safe M bounds wide.b1 wide.b315 (t.states 23)
  · exact candidate24_safe M bounds wide.b1 wide.b316 (t.states 24)
  · exact candidate25_safe M bounds wide.b1 wide.b317 (t.states 25)
  · exact candidate26_safe M bounds wide.b1 wide.b318 (t.states 26)
  · exact candidate27_safe M bounds wide.b1 wide.b319 (t.states 27)
  · exact candidate28_safe M bounds wide.b1 wide.b320 (t.states 28)
  · exact candidate29_safe M bounds wide.b1 wide.b321 (t.states 29)
  · exact candidate30_safe M bounds wide.b1 wide.b322 (t.states 30)
  · exact candidate31_safe M bounds wide.b1 wide.b323 (t.states 31)

#axiomsClean candidate_phase_safe_000

theorem candidate_phase_safe_032 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 32 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 32 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate32_safe M bounds wide.b0 wide.b324 (t.states 32)
  · exact candidate33_safe M bounds wide.b0 wide.b325 (t.states 33)
  · exact candidate34_safe M bounds wide.b0 wide.b326 (t.states 34)
  · exact candidate35_safe M bounds wide.b0 wide.b327 (t.states 35)
  · exact candidate36_safe M bounds wide.b0 wide.b328 (t.states 36)
  · exact candidate37_safe M bounds wide.b0 wide.b329 (t.states 37)
  · exact candidate38_safe M bounds wide.b0 wide.b330 (t.states 38)
  · exact candidate39_safe M bounds wide.b0 wide.b331 (t.states 39)
  · exact candidate40_safe M bounds wide.b0 wide.b332 (t.states 40)
  · exact candidate41_safe M bounds wide.b0 wide.b333 (t.states 41)
  · exact candidate42_safe M bounds wide.b0 wide.b334 (t.states 42)
  · exact candidate43_safe M bounds wide.b0 wide.b335 (t.states 43)
  · exact candidate44_safe M bounds wide.b0 wide.b336 (t.states 44)
  · exact candidate45_safe M bounds wide.b0 wide.b337 (t.states 45)
  · exact candidate46_safe M bounds wide.b0 wide.b338 (t.states 46)
  · exact candidate47_safe M bounds wide.b0 wide.b339 (t.states 47)
  · exact candidate48_safe M bounds wide.b0 wide.b340 (t.states 48)
  · exact candidate49_safe M bounds wide.b0 wide.b341 (t.states 49)
  · exact candidate50_safe M bounds wide.b0 wide.b342 (t.states 50)
  · exact candidate51_safe M bounds wide.b0 wide.b343 (t.states 51)
  · exact candidate52_safe M bounds wide.b0 wide.b344 (t.states 52)
  · exact candidate53_safe M bounds wide.b0 wide.b345 (t.states 53)
  · exact candidate54_safe M bounds wide.b0 wide.b346 (t.states 54)
  · exact candidate55_safe M bounds wide.b0 wide.b347 (t.states 55)
  · exact candidate56_safe M bounds wide.b0 wide.b348 (t.states 56)
  · exact candidate57_safe M bounds wide.b0 wide.b349 (t.states 57)
  · exact candidate58_safe M bounds wide.b0 wide.b350 (t.states 58)
  · exact candidate59_safe M bounds wide.b0 wide.b351 (t.states 59)
  · exact candidate60_safe M bounds wide.b0 wide.b352 (t.states 60)
  · exact candidate61_safe M bounds wide.b0 wide.b353 (t.states 61)
  · exact candidate62_safe M bounds wide.b0 wide.b354 (t.states 62)
  · exact candidate63_safe M bounds wide.b0 wide.b355 (t.states 63)

#axiomsClean candidate_phase_safe_032

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
