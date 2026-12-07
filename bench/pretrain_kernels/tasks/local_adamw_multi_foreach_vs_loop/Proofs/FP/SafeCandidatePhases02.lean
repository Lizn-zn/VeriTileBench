import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate_phase_safe_128 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 128 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 128 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate128_safe M bounds wide.b388 wide.b292 wide.b420 (t.states 128)
  · exact candidate129_safe M bounds wide.b389 wide.b293 wide.b421 (t.states 129)
  · exact candidate130_safe M bounds wide.b390 wide.b294 wide.b422 (t.states 130)
  · exact candidate131_safe M bounds wide.b391 wide.b295 wide.b423 (t.states 131)
  · exact candidate132_safe M bounds wide.b392 wide.b296 wide.b424 (t.states 132)
  · exact candidate133_safe M bounds wide.b393 wide.b297 wide.b425 (t.states 133)
  · exact candidate134_safe M bounds wide.b394 wide.b298 wide.b426 (t.states 134)
  · exact candidate135_safe M bounds wide.b395 wide.b299 wide.b427 (t.states 135)
  · exact candidate136_safe M bounds wide.b396 wide.b300 wide.b428 (t.states 136)
  · exact candidate137_safe M bounds wide.b397 wide.b301 wide.b429 (t.states 137)
  · exact candidate138_safe M bounds wide.b398 wide.b302 wide.b430 (t.states 138)
  · exact candidate139_safe M bounds wide.b399 wide.b303 wide.b431 (t.states 139)
  · exact candidate140_safe M bounds wide.b400 wide.b304 wide.b432 (t.states 140)
  · exact candidate141_safe M bounds wide.b401 wide.b305 wide.b433 (t.states 141)
  · exact candidate142_safe M bounds wide.b402 wide.b306 wide.b434 (t.states 142)
  · exact candidate143_safe M bounds wide.b403 wide.b307 wide.b435 (t.states 143)
  · exact candidate144_safe M bounds wide.b404 wide.b308 wide.b436 (t.states 144)
  · exact candidate145_safe M bounds wide.b405 wide.b309 wide.b437 (t.states 145)
  · exact candidate146_safe M bounds wide.b406 wide.b310 wide.b438 (t.states 146)
  · exact candidate147_safe M bounds wide.b407 wide.b311 wide.b439 (t.states 147)
  · exact candidate148_safe M bounds wide.b408 wide.b312 wide.b440 (t.states 148)
  · exact candidate149_safe M bounds wide.b409 wide.b313 wide.b441 (t.states 149)
  · exact candidate150_safe M bounds wide.b410 wide.b314 wide.b442 (t.states 150)
  · exact candidate151_safe M bounds wide.b411 wide.b315 wide.b443 (t.states 151)
  · exact candidate152_safe M bounds wide.b412 wide.b316 wide.b444 (t.states 152)
  · exact candidate153_safe M bounds wide.b413 wide.b317 wide.b445 (t.states 153)
  · exact candidate154_safe M bounds wide.b414 wide.b318 wide.b446 (t.states 154)
  · exact candidate155_safe M bounds wide.b415 wide.b319 wide.b447 (t.states 155)
  · exact candidate156_safe M bounds wide.b416 wide.b320 wide.b448 (t.states 156)
  · exact candidate157_safe M bounds wide.b417 wide.b321 wide.b449 (t.states 157)
  · exact candidate158_safe M bounds wide.b418 wide.b322 wide.b450 (t.states 158)
  · exact candidate159_safe M bounds wide.b419 wide.b323 wide.b451 (t.states 159)

#axiomsClean candidate_phase_safe_128

theorem candidate_phase_safe_160 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : CandidateTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (candidateKernels.get (phaseIn 160 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 160 32 (by decide) i).val) := by
  fin_cases i
  · exact candidate160_safe M bounds wide.b420 wide.b452 (t.states 160)
  · exact candidate161_safe M bounds wide.b421 wide.b453 (t.states 161)
  · exact candidate162_safe M bounds wide.b422 wide.b454 (t.states 162)
  · exact candidate163_safe M bounds wide.b423 wide.b455 (t.states 163)
  · exact candidate164_safe M bounds wide.b424 wide.b456 (t.states 164)
  · exact candidate165_safe M bounds wide.b425 wide.b457 (t.states 165)
  · exact candidate166_safe M bounds wide.b426 wide.b458 (t.states 166)
  · exact candidate167_safe M bounds wide.b427 wide.b459 (t.states 167)
  · exact candidate168_safe M bounds wide.b428 wide.b460 (t.states 168)
  · exact candidate169_safe M bounds wide.b429 wide.b461 (t.states 169)
  · exact candidate170_safe M bounds wide.b430 wide.b462 (t.states 170)
  · exact candidate171_safe M bounds wide.b431 wide.b463 (t.states 171)
  · exact candidate172_safe M bounds wide.b432 wide.b464 (t.states 172)
  · exact candidate173_safe M bounds wide.b433 wide.b465 (t.states 173)
  · exact candidate174_safe M bounds wide.b434 wide.b466 (t.states 174)
  · exact candidate175_safe M bounds wide.b435 wide.b467 (t.states 175)
  · exact candidate176_safe M bounds wide.b436 wide.b468 (t.states 176)
  · exact candidate177_safe M bounds wide.b437 wide.b469 (t.states 177)
  · exact candidate178_safe M bounds wide.b438 wide.b470 (t.states 178)
  · exact candidate179_safe M bounds wide.b439 wide.b471 (t.states 179)
  · exact candidate180_safe M bounds wide.b440 wide.b472 (t.states 180)
  · exact candidate181_safe M bounds wide.b441 wide.b473 (t.states 181)
  · exact candidate182_safe M bounds wide.b442 wide.b474 (t.states 182)
  · exact candidate183_safe M bounds wide.b443 wide.b475 (t.states 183)
  · exact candidate184_safe M bounds wide.b444 wide.b476 (t.states 184)
  · exact candidate185_safe M bounds wide.b445 wide.b477 (t.states 185)
  · exact candidate186_safe M bounds wide.b446 wide.b478 (t.states 186)
  · exact candidate187_safe M bounds wide.b447 wide.b479 (t.states 187)
  · exact candidate188_safe M bounds wide.b448 wide.b480 (t.states 188)
  · exact candidate189_safe M bounds wide.b449 wide.b481 (t.states 189)
  · exact candidate190_safe M bounds wide.b450 wide.b482 (t.states 190)
  · exact candidate191_safe M bounds wide.b451 wide.b483 (t.states 191)

#axiomsClean candidate_phase_safe_160

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
