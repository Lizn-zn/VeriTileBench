import bench.tritonbench_g.fused_rotary_embedding.FPEquiv
import bench.tritonbench_g.fused_rotary_embedding.Proofs.Program
import bench.tritonbench_g.fused_rotary_embedding.Proofs.Kernels
import bench.tritonbench_g.kcache_copy_triton.Proofs.Sources.Mathematical_TypedCopy

namespace VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Actual
open VeriTile.Triton FP.Structural FusedRotaryEmbedding
open Source
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory)
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_regs)
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

/-- Constructive execution of every statement in the shared quotation, with
the actual Q stores before the conditional K/V loads and cache writes. -/
def execution {α : Type} [Inhabited α] (M : Algebra α)
    (p : Parameters) (s : State α) :
    {final : State α // FP.Structural.exec M (decoding_fused_rotary_embedding_kernel p) s=some final} := by
  have headNonneg : ¬(s.pids 0 : Int)<0 := by omega
  have signedLeader :
      ((s.pids 0 : Int)-(p.KV_GROUP_NUM : Int)*((s.pids 0 : Int)/(p.KV_GROUP_NUM : Int))=0) ↔
        s.pids 0%p.KV_GROUP_NUM=0 := by
    rw [←Int.emod_def,←Int.natCast_emod,Int.natCast_eq_zero]
  by_cases leader : s.pids 0%p.KV_GROUP_NUM=0
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp (maxSteps := 1000000) [decoding_fused_rotary_embedding_kernel,FP.Structural.exec,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
      evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,Option.bind,
      numericLt,natLt,numericEq,bop,numeric,store,VeriTile.Triton.Region.cast,
      ComputeDType.eraseDType,ofFloat,toFloat,integralFloorDiv,integralMod,
      headNonneg,signedLeader,leader]
    rfl

variable {α : Type} [Inhabited α]
def ops (M : Algebra α) : Ops α :=
  ⟨M.binary (some .fp32) .real .mul, M.binary (some .fp32) .real .sub, M.binary (some .fp32) .real .add⟩

def load (M : Algebra α) (p : Parameters) (s : State α) (r : RegionName)
    (offset : HalfLane p→Nat) (i : HalfLane p) : α :=
  M.fp32Load (if active p i then (s.mem r (offset i)).read .real else zero M)

def pair (M : Algebra α) (p : Parameters) (s : State α)
    (key high : Bool) (i : HalfLane p) : Cell α :=
  .mk .real (component (sourcePair (ops M)
    (load M p s (if key then "k" else "q") (dataOffset p s key Bool.false) i)
    (load M p s (if key then "k" else "q") (dataOffset p s key Bool.true) i)
    (load M p s "cos" (coefficientOffset p s Bool.false) i)
    (load M p s "sin" (coefficientOffset p s Bool.true) i)) high)
def written (M : Algebra α) (p : Parameters) (s : State α) : State α :=
  let q0:=scatter (TileShape.allIndices [p.BLOCK_HALF]) "q" (active p)
    (dataOffset p s Bool.false Bool.false) (pair M p s Bool.false Bool.false) s
  let q1:=scatter (TileShape.allIndices [p.BLOCK_HALF]) "q" (active p)
    (dataOffset p s Bool.false Bool.true) (pair M p s Bool.false Bool.true) q0
  if s.pids 0%p.KV_GROUP_NUM=0 then
    let k0:=scatter (TileShape.allIndices [p.BLOCK_HALF]) "k_cache" (active p)
      (cacheOffset p s Bool.false) (pair M p s Bool.true Bool.false) q1
    let k1:=scatter (TileShape.allIndices [p.BLOCK_HALF]) "k_cache" (active p)
      (cacheOffset p s Bool.true) (pair M p s Bool.true Bool.true) k0
    scatter (TileShape.allIndices [p.BLOCK_DIM]) "v_cache" (fun i=>i.1.val<p.HEAD_DIM)
      (valueCacheOffset p s) (fun i=>.mk .real (M.fp32Load ((s.mem "v" (valueOffset p s i)).read .real))) k1
  else q1

/-- The complete quotation's memory effect equals the independent masked
Q/K/V vector stores. Metadata is loaded from the entry memory, not supplied. -/
theorem execution_memory (M : Algebra α) (p : Parameters) (s : State α) :
    (execution M p s).val.mem=(written M p s).mem := by
  have nonnegative (n : Nat) : ¬(n : Int)<0 := by omega
  by_cases leader : s.pids 0%p.KV_GROUP_NUM=0
  all_goals
    simp (config := {contextual := Bool.true, maxSteps := 1000000}) [execution,written,scatter,active,pair,load,zero,
      dataOffset,coefficientOffset,cacheOffset,valueOffset,valueCacheOffset,past,block,slot,head,dimension,
      sourcePair,ops,component,leader,bop,Broadcast.leftIndex,Broadcast.rightIndex,
      integralFloorDiv,integralMod,quot,rem,nonnegative,masked_scatter_memory]


#axiomsClean execution
#axiomsClean execution_memory
end
end VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Actual
