import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate_phase_safe_192 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 192 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 192 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate192_safe M bounds wide.b452 wide.b484 (t.states 192)
  · exact candidate193_safe M bounds wide.b453 wide.b485 (t.states 193)
  · exact candidate194_safe M bounds wide.b454 wide.b486 (t.states 194)
  · exact candidate195_safe M bounds wide.b455 wide.b487 (t.states 195)
  · exact candidate196_safe M bounds wide.b456 wide.b488 (t.states 196)
  · exact candidate197_safe M bounds wide.b457 wide.b489 (t.states 197)
  · exact candidate198_safe M bounds wide.b458 wide.b490 (t.states 198)
  · exact candidate199_safe M bounds wide.b459 wide.b491 (t.states 199)
  · exact candidate200_safe M bounds wide.b460 wide.b492 (t.states 200)
  · exact candidate201_safe M bounds wide.b461 wide.b493 (t.states 201)
  · exact candidate202_safe M bounds wide.b462 wide.b494 (t.states 202)
  · exact candidate203_safe M bounds wide.b463 wide.b495 (t.states 203)
  · exact candidate204_safe M bounds wide.b464 wide.b496 (t.states 204)
  · exact candidate205_safe M bounds wide.b465 wide.b497 (t.states 205)
  · exact candidate206_safe M bounds wide.b466 wide.b498 (t.states 206)
  · exact candidate207_safe M bounds wide.b467 wide.b499 (t.states 207)
  · exact candidate208_safe M bounds wide.b468 wide.b500 (t.states 208)
  · exact candidate209_safe M bounds wide.b469 wide.b501 (t.states 209)
  · exact candidate210_safe M bounds wide.b470 wide.b502 (t.states 210)
  · exact candidate211_safe M bounds wide.b471 wide.b503 (t.states 211)
  · exact candidate212_safe M bounds wide.b472 wide.b504 (t.states 212)
  · exact candidate213_safe M bounds wide.b473 wide.b505 (t.states 213)
  · exact candidate214_safe M bounds wide.b474 wide.b506 (t.states 214)
  · exact candidate215_safe M bounds wide.b475 wide.b507 (t.states 215)
  · exact candidate216_safe M bounds wide.b476 wide.b508 (t.states 216)
  · exact candidate217_safe M bounds wide.b477 wide.b509 (t.states 217)
  · exact candidate218_safe M bounds wide.b478 wide.b510 (t.states 218)
  · exact candidate219_safe M bounds wide.b479 wide.b511 (t.states 219)
  · exact candidate220_safe M bounds wide.b480 wide.b512 (t.states 220)
  · exact candidate221_safe M bounds wide.b481 wide.b513 (t.states 221)
  · exact candidate222_safe M bounds wide.b482 wide.b514 (t.states 222)
  · exact candidate223_safe M bounds wide.b483 wide.b515 (t.states 223)

#axiomsClean candidate_phase_safe_192

theorem candidate_phase_safe_224 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 224 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 224 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate224_safe M bounds wide.b484 wide.b516 (t.states 224)
  · exact candidate225_safe M bounds wide.b485 wide.b517 (t.states 225)
  · exact candidate226_safe M bounds wide.b486 wide.b518 (t.states 226)
  · exact candidate227_safe M bounds wide.b487 wide.b519 (t.states 227)
  · exact candidate228_safe M bounds wide.b488 wide.b520 (t.states 228)
  · exact candidate229_safe M bounds wide.b489 wide.b521 (t.states 229)
  · exact candidate230_safe M bounds wide.b490 wide.b522 (t.states 230)
  · exact candidate231_safe M bounds wide.b491 wide.b523 (t.states 231)
  · exact candidate232_safe M bounds wide.b492 wide.b524 (t.states 232)
  · exact candidate233_safe M bounds wide.b493 wide.b525 (t.states 233)
  · exact candidate234_safe M bounds wide.b494 wide.b526 (t.states 234)
  · exact candidate235_safe M bounds wide.b495 wide.b527 (t.states 235)
  · exact candidate236_safe M bounds wide.b496 wide.b528 (t.states 236)
  · exact candidate237_safe M bounds wide.b497 wide.b529 (t.states 237)
  · exact candidate238_safe M bounds wide.b498 wide.b530 (t.states 238)
  · exact candidate239_safe M bounds wide.b499 wide.b531 (t.states 239)
  · exact candidate240_safe M bounds wide.b500 wide.b532 (t.states 240)
  · exact candidate241_safe M bounds wide.b501 wide.b533 (t.states 241)
  · exact candidate242_safe M bounds wide.b502 wide.b534 (t.states 242)
  · exact candidate243_safe M bounds wide.b503 wide.b535 (t.states 243)
  · exact candidate244_safe M bounds wide.b504 wide.b536 (t.states 244)
  · exact candidate245_safe M bounds wide.b505 wide.b537 (t.states 245)
  · exact candidate246_safe M bounds wide.b506 wide.b538 (t.states 246)
  · exact candidate247_safe M bounds wide.b507 wide.b539 (t.states 247)
  · exact candidate248_safe M bounds wide.b508 wide.b540 (t.states 248)
  · exact candidate249_safe M bounds wide.b509 wide.b541 (t.states 249)
  · exact candidate250_safe M bounds wide.b510 wide.b542 (t.states 250)
  · exact candidate251_safe M bounds wide.b511 wide.b543 (t.states 251)
  · exact candidate252_safe M bounds wide.b512 wide.b544 (t.states 252)
  · exact candidate253_safe M bounds wide.b513 wide.b545 (t.states 253)
  · exact candidate254_safe M bounds wide.b514 wide.b546 (t.states 254)
  · exact candidate255_safe M bounds wide.b515 wide.b547 (t.states 255)

#axiomsClean candidate_phase_safe_224

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
