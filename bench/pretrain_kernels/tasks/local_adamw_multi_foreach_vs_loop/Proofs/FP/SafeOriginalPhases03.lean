import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original_phase_safe_192 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 192 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 192 32 (by decide) i).val) := by
  fin_cases i
  · exact original192_safe M bounds wide.b195 (t.states 192)
  · exact original193_safe M bounds wide.b195 wide.b192 wide.b196 (t.states 193)
  · exact original194_safe M bounds wide.b196 wide.b197 (t.states 194)
  · exact original195_safe M bounds wide.b197 wide.b198 (t.states 195)
  · exact original196_safe M bounds wide.b198 wide.b199 (t.states 196)
  · exact original197_safe M bounds wide.b193 wide.b194 wide.b199 wide.b200 (t.states 197)
  · exact original198_safe M bounds wide.b1 wide.b201 (t.states 198)
  · exact original199_safe M bounds wide.b0 wide.b202 (t.states 199)
  · exact original200_safe M bounds wide.b201 wide.b203 (t.states 200)
  · exact original201_safe M bounds wide.b204 (t.states 201)
  · exact original202_safe M bounds wide.b204 wide.b201 wide.b205 (t.states 202)
  · exact original203_safe M bounds wide.b205 wide.b206 (t.states 203)
  · exact original204_safe M bounds wide.b206 wide.b207 (t.states 204)
  · exact original205_safe M bounds wide.b207 wide.b208 (t.states 205)
  · exact original206_safe M bounds wide.b202 wide.b203 wide.b208 wide.b209 (t.states 206)
  · exact original207_safe M bounds wide.b1 wide.b210 (t.states 207)
  · exact original208_safe M bounds wide.b0 wide.b211 (t.states 208)
  · exact original209_safe M bounds wide.b210 wide.b212 (t.states 209)
  · exact original210_safe M bounds wide.b213 (t.states 210)
  · exact original211_safe M bounds wide.b213 wide.b210 wide.b214 (t.states 211)
  · exact original212_safe M bounds wide.b214 wide.b215 (t.states 212)
  · exact original213_safe M bounds wide.b215 wide.b216 (t.states 213)
  · exact original214_safe M bounds wide.b216 wide.b217 (t.states 214)
  · exact original215_safe M bounds wide.b211 wide.b212 wide.b217 wide.b218 (t.states 215)
  · exact original216_safe M bounds wide.b1 wide.b219 (t.states 216)
  · exact original217_safe M bounds wide.b0 wide.b220 (t.states 217)
  · exact original218_safe M bounds wide.b219 wide.b221 (t.states 218)
  · exact original219_safe M bounds wide.b222 (t.states 219)
  · exact original220_safe M bounds wide.b222 wide.b219 wide.b223 (t.states 220)
  · exact original221_safe M bounds wide.b223 wide.b224 (t.states 221)
  · exact original222_safe M bounds wide.b224 wide.b225 (t.states 222)
  · exact original223_safe M bounds wide.b225 wide.b226 (t.states 223)

#axiomsClean original_phase_safe_192

theorem original_phase_safe_224 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 224 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 224 32 (by decide) i).val) := by
  fin_cases i
  · exact original224_safe M bounds wide.b220 wide.b221 wide.b226 wide.b227 (t.states 224)
  · exact original225_safe M bounds wide.b1 wide.b228 (t.states 225)
  · exact original226_safe M bounds wide.b0 wide.b229 (t.states 226)
  · exact original227_safe M bounds wide.b228 wide.b230 (t.states 227)
  · exact original228_safe M bounds wide.b231 (t.states 228)
  · exact original229_safe M bounds wide.b231 wide.b228 wide.b232 (t.states 229)
  · exact original230_safe M bounds wide.b232 wide.b233 (t.states 230)
  · exact original231_safe M bounds wide.b233 wide.b234 (t.states 231)
  · exact original232_safe M bounds wide.b234 wide.b235 (t.states 232)
  · exact original233_safe M bounds wide.b229 wide.b230 wide.b235 wide.b236 (t.states 233)
  · exact original234_safe M bounds wide.b1 wide.b237 (t.states 234)
  · exact original235_safe M bounds wide.b0 wide.b238 (t.states 235)
  · exact original236_safe M bounds wide.b237 wide.b239 (t.states 236)
  · exact original237_safe M bounds wide.b240 (t.states 237)
  · exact original238_safe M bounds wide.b240 wide.b237 wide.b241 (t.states 238)
  · exact original239_safe M bounds wide.b241 wide.b242 (t.states 239)
  · exact original240_safe M bounds wide.b242 wide.b243 (t.states 240)
  · exact original241_safe M bounds wide.b243 wide.b244 (t.states 241)
  · exact original242_safe M bounds wide.b238 wide.b239 wide.b244 wide.b245 (t.states 242)
  · exact original243_safe M bounds wide.b1 wide.b246 (t.states 243)
  · exact original244_safe M bounds wide.b0 wide.b247 (t.states 244)
  · exact original245_safe M bounds wide.b246 wide.b248 (t.states 245)
  · exact original246_safe M bounds wide.b249 (t.states 246)
  · exact original247_safe M bounds wide.b249 wide.b246 wide.b250 (t.states 247)
  · exact original248_safe M bounds wide.b250 wide.b251 (t.states 248)
  · exact original249_safe M bounds wide.b251 wide.b252 (t.states 249)
  · exact original250_safe M bounds wide.b252 wide.b253 (t.states 250)
  · exact original251_safe M bounds wide.b247 wide.b248 wide.b253 wide.b254 (t.states 251)
  · exact original252_safe M bounds wide.b1 wide.b255 (t.states 252)
  · exact original253_safe M bounds wide.b0 wide.b256 (t.states 253)
  · exact original254_safe M bounds wide.b255 wide.b257 (t.states 254)
  · exact original255_safe M bounds wide.b258 (t.states 255)

#axiomsClean original_phase_safe_224

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
