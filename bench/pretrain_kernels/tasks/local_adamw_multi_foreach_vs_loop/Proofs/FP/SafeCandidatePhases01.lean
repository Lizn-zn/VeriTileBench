import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate_phase_safe_064 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 64 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 64 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate64_safe M bounds wide.b292 wide.b356 (t.states 64)
  · exact candidate65_safe M bounds wide.b293 wide.b357 (t.states 65)
  · exact candidate66_safe M bounds wide.b294 wide.b358 (t.states 66)
  · exact candidate67_safe M bounds wide.b295 wide.b359 (t.states 67)
  · exact candidate68_safe M bounds wide.b296 wide.b360 (t.states 68)
  · exact candidate69_safe M bounds wide.b297 wide.b361 (t.states 69)
  · exact candidate70_safe M bounds wide.b298 wide.b362 (t.states 70)
  · exact candidate71_safe M bounds wide.b299 wide.b363 (t.states 71)
  · exact candidate72_safe M bounds wide.b300 wide.b364 (t.states 72)
  · exact candidate73_safe M bounds wide.b301 wide.b365 (t.states 73)
  · exact candidate74_safe M bounds wide.b302 wide.b366 (t.states 74)
  · exact candidate75_safe M bounds wide.b303 wide.b367 (t.states 75)
  · exact candidate76_safe M bounds wide.b304 wide.b368 (t.states 76)
  · exact candidate77_safe M bounds wide.b305 wide.b369 (t.states 77)
  · exact candidate78_safe M bounds wide.b306 wide.b370 (t.states 78)
  · exact candidate79_safe M bounds wide.b307 wide.b371 (t.states 79)
  · exact candidate80_safe M bounds wide.b308 wide.b372 (t.states 80)
  · exact candidate81_safe M bounds wide.b309 wide.b373 (t.states 81)
  · exact candidate82_safe M bounds wide.b310 wide.b374 (t.states 82)
  · exact candidate83_safe M bounds wide.b311 wide.b375 (t.states 83)
  · exact candidate84_safe M bounds wide.b312 wide.b376 (t.states 84)
  · exact candidate85_safe M bounds wide.b313 wide.b377 (t.states 85)
  · exact candidate86_safe M bounds wide.b314 wide.b378 (t.states 86)
  · exact candidate87_safe M bounds wide.b315 wide.b379 (t.states 87)
  · exact candidate88_safe M bounds wide.b316 wide.b380 (t.states 88)
  · exact candidate89_safe M bounds wide.b317 wide.b381 (t.states 89)
  · exact candidate90_safe M bounds wide.b318 wide.b382 (t.states 90)
  · exact candidate91_safe M bounds wide.b319 wide.b383 (t.states 91)
  · exact candidate92_safe M bounds wide.b320 wide.b384 (t.states 92)
  · exact candidate93_safe M bounds wide.b321 wide.b385 (t.states 93)
  · exact candidate94_safe M bounds wide.b322 wide.b386 (t.states 94)
  · exact candidate95_safe M bounds wide.b323 wide.b387 (t.states 95)

#axiomsClean candidate_phase_safe_064

theorem candidate_phase_safe_096 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 96 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 96 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate96_safe M bounds wide.b388 (t.states 96)
  · exact candidate97_safe M bounds wide.b389 (t.states 97)
  · exact candidate98_safe M bounds wide.b390 (t.states 98)
  · exact candidate99_safe M bounds wide.b391 (t.states 99)
  · exact candidate100_safe M bounds wide.b392 (t.states 100)
  · exact candidate101_safe M bounds wide.b393 (t.states 101)
  · exact candidate102_safe M bounds wide.b394 (t.states 102)
  · exact candidate103_safe M bounds wide.b395 (t.states 103)
  · exact candidate104_safe M bounds wide.b396 (t.states 104)
  · exact candidate105_safe M bounds wide.b397 (t.states 105)
  · exact candidate106_safe M bounds wide.b398 (t.states 106)
  · exact candidate107_safe M bounds wide.b399 (t.states 107)
  · exact candidate108_safe M bounds wide.b400 (t.states 108)
  · exact candidate109_safe M bounds wide.b401 (t.states 109)
  · exact candidate110_safe M bounds wide.b402 (t.states 110)
  · exact candidate111_safe M bounds wide.b403 (t.states 111)
  · exact candidate112_safe M bounds wide.b404 (t.states 112)
  · exact candidate113_safe M bounds wide.b405 (t.states 113)
  · exact candidate114_safe M bounds wide.b406 (t.states 114)
  · exact candidate115_safe M bounds wide.b407 (t.states 115)
  · exact candidate116_safe M bounds wide.b408 (t.states 116)
  · exact candidate117_safe M bounds wide.b409 (t.states 117)
  · exact candidate118_safe M bounds wide.b410 (t.states 118)
  · exact candidate119_safe M bounds wide.b411 (t.states 119)
  · exact candidate120_safe M bounds wide.b412 (t.states 120)
  · exact candidate121_safe M bounds wide.b413 (t.states 121)
  · exact candidate122_safe M bounds wide.b414 (t.states 122)
  · exact candidate123_safe M bounds wide.b415 (t.states 123)
  · exact candidate124_safe M bounds wide.b416 (t.states 124)
  · exact candidate125_safe M bounds wide.b417 (t.states 125)
  · exact candidate126_safe M bounds wide.b418 (t.states 126)
  · exact candidate127_safe M bounds wide.b419 (t.states 127)

#axiomsClean candidate_phase_safe_096

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
