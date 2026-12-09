import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original_phase_safe_256 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 256 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 256 32 (by decide) i).val) := by
  fin_cases i
  · exact original256_safe M bounds wide.b258 wide.b255 wide.b259 (t.states 256)
  · exact original257_safe M bounds wide.b259 wide.b260 (t.states 257)
  · exact original258_safe M bounds wide.b260 wide.b261 (t.states 258)
  · exact original259_safe M bounds wide.b261 wide.b262 (t.states 259)
  · exact original260_safe M bounds wide.b256 wide.b257 wide.b262 wide.b263 (t.states 260)
  · exact original261_safe M bounds wide.b1 wide.b264 (t.states 261)
  · exact original262_safe M bounds wide.b0 wide.b265 (t.states 262)
  · exact original263_safe M bounds wide.b264 wide.b266 (t.states 263)
  · exact original264_safe M bounds wide.b267 (t.states 264)
  · exact original265_safe M bounds wide.b267 wide.b264 wide.b268 (t.states 265)
  · exact original266_safe M bounds wide.b268 wide.b269 (t.states 266)
  · exact original267_safe M bounds wide.b269 wide.b270 (t.states 267)
  · exact original268_safe M bounds wide.b270 wide.b271 (t.states 268)
  · exact original269_safe M bounds wide.b265 wide.b266 wide.b271 wide.b272 (t.states 269)
  · exact original270_safe M bounds wide.b1 wide.b273 (t.states 270)
  · exact original271_safe M bounds wide.b0 wide.b274 (t.states 271)
  · exact original272_safe M bounds wide.b273 wide.b275 (t.states 272)
  · exact original273_safe M bounds wide.b276 (t.states 273)
  · exact original274_safe M bounds wide.b276 wide.b273 wide.b277 (t.states 274)
  · exact original275_safe M bounds wide.b277 wide.b278 (t.states 275)
  · exact original276_safe M bounds wide.b278 wide.b279 (t.states 276)
  · exact original277_safe M bounds wide.b279 wide.b280 (t.states 277)
  · exact original278_safe M bounds wide.b274 wide.b275 wide.b280 wide.b281 (t.states 278)
  · exact original279_safe M bounds wide.b1 wide.b282 (t.states 279)
  · exact original280_safe M bounds wide.b0 wide.b283 (t.states 280)
  · exact original281_safe M bounds wide.b282 wide.b284 (t.states 281)
  · exact original282_safe M bounds wide.b285 (t.states 282)
  · exact original283_safe M bounds wide.b285 wide.b282 wide.b286 (t.states 283)
  · exact original284_safe M bounds wide.b286 wide.b287 (t.states 284)
  · exact original285_safe M bounds wide.b287 wide.b288 (t.states 285)
  · exact original286_safe M bounds wide.b288 wide.b289 (t.states 286)
  · exact original287_safe M bounds wide.b283 wide.b284 wide.b289 wide.b290 (t.states 287)

#axiomsClean original_phase_safe_256

theorem original_phase_safe_288 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 2) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 288 2 (by decide) i)).surfaceBody
      (t.states (phaseIn 288 2 (by decide) i).val) := by
  fin_cases i
  · exact original288_safe M bounds wide.b11 wide.b20 wide.b29 wide.b38 wide.b47 wide.b56 wide.b65 wide.b74 wide.b83 wide.b92 wide.b101 wide.b110 wide.b119 wide.b128 wide.b137 wide.b146 wide.b155 wide.b164 wide.b173 wide.b182 wide.b191 wide.b200 wide.b209 wide.b218 wide.b227 wide.b236 wide.b245 wide.b254 wide.b263 wide.b272 wide.b281 wide.b290 wide.b291 (t.states 288)
  · exact original289_safe M bounds wide.b291 wide.b2 (t.states 289)

#axiomsClean original_phase_safe_288

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
