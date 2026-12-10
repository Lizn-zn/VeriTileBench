import bench.tritonbench_g.matmul_tma.FPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPValue Host
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def model := RoundedKernelPair.backend
def spec : DotSpec := ⟨id,some .mma,some .mma,.fp32⟩
def dot (r : Rounding) (plans : Plans) : Dot Ext := ⟨fun p o {batch} {m} {k} {n} a b =>
  dotValues r p spec plans.dots batch a b none⟩

theorem dot_actual (r : Rounding) (plans : Plans) (a : Values Ext .fp16 (batch++[m,k])) (b : Values Ext .fp16 (batch++[k,n])) :
    (model r plans).dotTyped none .fp16 .fp16 .fp32 {} a b =
      some ((dot r plans).apply none {} (batch:=batch) a b) := rfl

theorem original_memory (r : Rounding) (plans : Plans) (p : Parameters) (half : Bool) (s : State Ext) :
    ∃ t, FP.Structural.exec (model r plans) (source p half) s=some t ∧
      t.mem=(scatter p half s (outputValues (model r plans) (dot r plans) p half s)).mem := by
  cases half <;>
    simp [source,matmul_tma_load_storeKernel,FP.Structural.exec,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,ComputeDType.eraseDType,
      numeric,bop,Region.cast,BlockPtr.inBounds,BlockPtr.address_2d_zero_offsets,
      TileShape.indexToList,dot_actual,outputValues,outputValue,aValues,bValues,
      aOffset,bOffset,cOffset,outputDType,scatter,ofFloat,toFloat]
  · exact scatter_memory_congr (half:=Bool.false) _ _ _ _ rfl
  · exact scatter_memory_congr (half:=Bool.true) _ _ _ _ rfl

def candidateValue (M : Algebra Ext) (half : Bool) (value : Ext) : Ext :=
  if half then M.cast none .fp16 .fp16 (M.cast (some .fp32) .fp32 .fp16 value)
  else M.cast none .fp32 .fp32 value

def candidateValues (r : Rounding) (plans : Plans) (p : Parameters) (half : Bool) (s : State Ext) (i : CIndex p) :=
  candidateValue (model r plans) half ((dot r plans).apply none {} (batch:=[]) (aValues p s) (bValues p s) i)

theorem candidate_memory (r : Rounding) (plans : Plans) (p : Parameters) (half : Bool) (s : State Ext) :
    ∃ t, FP.Structural.exec (model r plans) (sourceDirectOutput p half) s=some t ∧
      t.mem=(scatter p half s (candidateValues r plans p half s)).mem := by
  cases half <;>
    simp [sourceDirectOutput,matmul_tma_direct_outputKernel,FP.Structural.exec,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,ComputeDType.eraseDType,
      numeric,bop,Region.cast,BlockPtr.inBounds,BlockPtr.address_2d_zero_offsets,
      TileShape.indexToList,dot_actual,candidateValues,candidateValue,aValues,bValues,
      aOffset,bOffset,cOffset,outputDType,scatter,ofFloat,toFloat]
  · exact scatter_memory_congr (half:=Bool.false) _ _ _ _ rfl
  · exact scatter_memory_congr (half:=Bool.true) _ _ _ _ rfl

#axiomsClean original_memory
#axiomsClean candidate_memory
end
end VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP
