import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate_phase_safe_256 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 256 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 256 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate256_safe M bounds wide.b324 wide.b356 wide.b516 wide.b548 (t.states 256)
  · exact candidate257_safe M bounds wide.b325 wide.b357 wide.b517 wide.b549 (t.states 257)
  · exact candidate258_safe M bounds wide.b326 wide.b358 wide.b518 wide.b550 (t.states 258)
  · exact candidate259_safe M bounds wide.b327 wide.b359 wide.b519 wide.b551 (t.states 259)
  · exact candidate260_safe M bounds wide.b328 wide.b360 wide.b520 wide.b552 (t.states 260)
  · exact candidate261_safe M bounds wide.b329 wide.b361 wide.b521 wide.b553 (t.states 261)
  · exact candidate262_safe M bounds wide.b330 wide.b362 wide.b522 wide.b554 (t.states 262)
  · exact candidate263_safe M bounds wide.b331 wide.b363 wide.b523 wide.b555 (t.states 263)
  · exact candidate264_safe M bounds wide.b332 wide.b364 wide.b524 wide.b556 (t.states 264)
  · exact candidate265_safe M bounds wide.b333 wide.b365 wide.b525 wide.b557 (t.states 265)
  · exact candidate266_safe M bounds wide.b334 wide.b366 wide.b526 wide.b558 (t.states 266)
  · exact candidate267_safe M bounds wide.b335 wide.b367 wide.b527 wide.b559 (t.states 267)
  · exact candidate268_safe M bounds wide.b336 wide.b368 wide.b528 wide.b560 (t.states 268)
  · exact candidate269_safe M bounds wide.b337 wide.b369 wide.b529 wide.b561 (t.states 269)
  · exact candidate270_safe M bounds wide.b338 wide.b370 wide.b530 wide.b562 (t.states 270)
  · exact candidate271_safe M bounds wide.b339 wide.b371 wide.b531 wide.b563 (t.states 271)
  · exact candidate272_safe M bounds wide.b340 wide.b372 wide.b532 wide.b564 (t.states 272)
  · exact candidate273_safe M bounds wide.b341 wide.b373 wide.b533 wide.b565 (t.states 273)
  · exact candidate274_safe M bounds wide.b342 wide.b374 wide.b534 wide.b566 (t.states 274)
  · exact candidate275_safe M bounds wide.b343 wide.b375 wide.b535 wide.b567 (t.states 275)
  · exact candidate276_safe M bounds wide.b344 wide.b376 wide.b536 wide.b568 (t.states 276)
  · exact candidate277_safe M bounds wide.b345 wide.b377 wide.b537 wide.b569 (t.states 277)
  · exact candidate278_safe M bounds wide.b346 wide.b378 wide.b538 wide.b570 (t.states 278)
  · exact candidate279_safe M bounds wide.b347 wide.b379 wide.b539 wide.b571 (t.states 279)
  · exact candidate280_safe M bounds wide.b348 wide.b380 wide.b540 wide.b572 (t.states 280)
  · exact candidate281_safe M bounds wide.b349 wide.b381 wide.b541 wide.b573 (t.states 281)
  · exact candidate282_safe M bounds wide.b350 wide.b382 wide.b542 wide.b574 (t.states 282)
  · exact candidate283_safe M bounds wide.b351 wide.b383 wide.b543 wide.b575 (t.states 283)
  · exact candidate284_safe M bounds wide.b352 wide.b384 wide.b544 wide.b576 (t.states 284)
  · exact candidate285_safe M bounds wide.b353 wide.b385 wide.b545 wide.b577 (t.states 285)
  · exact candidate286_safe M bounds wide.b354 wide.b386 wide.b546 wide.b578 (t.states 286)
  · exact candidate287_safe M bounds wide.b355 wide.b387 wide.b547 wide.b579 (t.states 287)

#axiomsClean candidate_phase_safe_256

theorem candidate_phase_safe_288 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 2) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 288 2 (by decide) i)).surfaceBody
      (t.states (phaseIn 288 2 (by decide) i).val) := by
  fin_cases i
  · exact candidate288_safe M bounds wide.b548 wide.b549 wide.b550 wide.b551 wide.b552 wide.b553 wide.b554 wide.b555 wide.b556 wide.b557 wide.b558 wide.b559 wide.b560 wide.b561 wide.b562 wide.b563 wide.b564 wide.b565 wide.b566 wide.b567 wide.b568 wide.b569 wide.b570 wide.b571 wide.b572 wide.b573 wide.b574 wide.b575 wide.b576 wide.b577 wide.b578 wide.b579 wide.b580 (t.states 288)
  · exact candidate289_safe M bounds wide.b580 wide.b2 (t.states 289)

#axiomsClean candidate_phase_safe_288

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
