import bench.tritonbench_g.batched_vecmat_mult.Proofs.RoundedModel

namespace VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BatchedVecmatMult
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] treeSum

def sourceFor (v : Bool) (p : Parameters) : ComputeKernel := if v then blockFirst p else source p
def prologue (p : Parameters) := (source p).surfaceBody.take 7
def body (v : Bool) (p : Parameters) : List ComputeStmt :=
  match ((sourceFor v p).surfaceBody[7]? : Option ComputeStmt) with
  | some (ComputeStmt.forRangeInt _ _ _ _ b) => b
  | _ => []
def tail (p : Parameters) := (source p).surfaceBody.drop 8

theorem rounded_split (v : Bool) (p : Parameters) :
    (sourceFor v p).surfaceBody = prologue p ++
      [.forRangeInt "k_index" (.constInt 0) (.ref .int [] "k_blocks") (.constNat 1) (body v p)] ++
      tail p := by cases v <;> rfl

def prologueExecution (r : Rounding) (plans : Plans)
    (p : Parameters) (s : State Ext) :
    {t : State Ext // run (model r plans) (prologue p) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [prologue, source, TypedSource.original, VeriTile.Bench.Repairs.BatchedVecmatMult.batched_vecmat_kernel, ComputeKernel.surfaceBody,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
    lit_zero,reduce_typed,numeric, integralFloorDiv, ComputeDType.eraseDType,
    State.setReg, bop]
  rfl

theorem prologueInvariant (r : Rounding) (plans : Plans)
    (p : Parameters) (s : State Ext) :
    Invariant r plans p s 0 (prologueExecution r plans p s).val := by
  constructor
  all_goals simp [prologueExecution, accum, outputOffset, row, col, bop,
    Broadcast.leftIndex, Broadcast.rightIndex, TileShape.dropInsertedIndex]
  all_goals funext i
  all_goals rfl

def bodyExecution (r : Rounding) (plans : Plans) (v : Bool)
    (p : Parameters) (initial current : State Ext) (c : Nat)
    (h : Invariant r plans p initial c current) :
    {t : State Ext // run (model r plans) (body v p)
      (current.setReg "k_index" .int [] (fun _ => (c:Int))) = some t} := by
  cases v
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [body, sourceFor, blockFirst, VeriTile.Bench.Repairs.BatchedVecmatMult.batched_vecmat_block_firstKernel, source, TypedSource.original, VeriTile.Bench.Repairs.BatchedVecmatMult.batched_vecmat_kernel, ComputeKernel.surfaceBody,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
    lit_zero,reduce_typed,numeric, integralFloorDiv, ComputeDType.eraseDType,
    State.setReg, bop, h.mi, h.ni, h.offsets, h.carry, h.blocks, h.memory, Region.cast]
    rfl

theorem bodyInvariant (r : Rounding) (plans : Plans) (v : Bool)
    (p : Parameters) (initial current : State Ext) (c : Nat)
    (h : Invariant r plans p initial c current) :
    Invariant r plans p initial (c+1) (bodyExecution r plans v p initial current c h).val := by
  cases v <;> constructor
  all_goals simp [bodyExecution, h.mi, h.ni, h.offsets, h.carry, h.blocks, h.memory,
    accum, blockSum, aOffset, bOffset, row, col, axisLanes, bop,
    Broadcast.leftIndex, Broadcast.rightIndex, TileShape.dropInsertedIndex,
    TileShape.insertAxisIndex, TileShape.axisDim, Region.cast]
  all_goals try rfl
  all_goals funext i
  all_goals first | rfl | exact add_comm_actual r plans none .real _ _

#axiomsClean rounded_split
#axiomsClean prologueExecution
#axiomsClean prologueInvariant
#axiomsClean bodyExecution
#axiomsClean bodyInvariant
end
end VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
