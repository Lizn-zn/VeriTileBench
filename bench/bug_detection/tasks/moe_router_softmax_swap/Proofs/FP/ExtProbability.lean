import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtRouteLoop
import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtUniform

namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.RouterSoftmaxSwap (logitsCode sigmoidCode softmaxCode)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8500000
set_option linter.unusedVariables false


open VeriTile.Bench.RoundedExt.Exact in
theorem uniform_top (rest : Algebra Ext) (candidate : Bool)
    (s : State Ext) (routed : Routed candidate s.mem 6) :
    topValuesWith (model rest) s.mem=(fun _=>uniformScore candidate) := by
  funext i
  unfold topValuesWith
  rw [routed.score i.1 i.2.1.val i.2.1.isLt,read_word]
  exact back_load _

open VeriTile.Bench.RoundedExt.Exact in
theorem probability_word (rest : Algebra Ext) (candidate : Bool) (s : State Ext)
    (routed : Routed candidate s.mem 6) (i : TileIndex [16,6]) :
    normalizedWeight (sigmoidRest rest) Bool.false s.mem i=value16 (uniformWeight candidate) := by
  have top : topValuesWith (profile rest) s.mem = fun _ => Ext.fin (scoreReal candidate) :=
    uniform_top rest candidate s routed
  have total : back.reduceSum p32 (shape := [16,6]) 1 Bool.true (fun _ => Ext.fin (scoreReal candidate))
      (i.1, 0, PUnit.unit) = Ext.fin (∑ _k : Fin 6, scoreReal candidate) :=
    sum_row _ _ _ fun _ => rfl
  have positive : (∑ _k : Fin 6, scoreReal candidate) + 0.00000000000000000001 ≠ 0 := by
    cases candidate <;> simp [scoreReal] <;> norm_num
  unfold normalizedWeight normalizedWeightWith narrowProbability scaledProbability normalizeTop
  rw [top]
  simp only [Bool.false_eq_true, if_false, total, back_literal, back_add, back_div _ _ _ _ positive,
    back_mul, back_cast, uniformWeight, uniformReal]

attribute [local irreducible] matrixScatter in
private theorem read_probability_cell (s : State Ext)
    (z : Values Ext .bf16 [16,2048]) (p : Values Ext .bf16 [16,6])
    (row : Fin 16) (slot : Fin 6) :
    (matrixScatter "out" (fun i=>Cell.mk .bf16 (z i))
      (matrixScatter "route_prob" (fun i=>Cell.mk .bf16 (p i)) s)).mem "route_prob" (row.val*6+slot.val)=
        Cell.mk .bf16 (p (row,slot,PUnit.unit)) := by
  have kept : ("route_prob":RegionName)≠"out" := by decide
  exact (matrixScatter_frame (fun i=>Cell.mk .bf16 (z i)) _ _ kept).trans
    (matrixScatter_at "route_prob" (fun i=>Cell.mk .bf16 (p i)) s row slot)

attribute [local irreducible] matrixScatter probStage in
theorem written_with_value (M : Algebra Ext) (s : State Ext) (axes : Axes s)
    (row : Fin 16) (slot : Fin 6) (w : Ext)
    (exactWord : normalizedWeightWith M Bool.false s.mem (row,slot,PUnit.unit)=w) :
    (probStage M Bool.false s axes).val.mem "route_prob" (row.val*6+slot.val)=Cell.mk .bf16 w := by
  have mem := probability_mem_generic M Bool.false s axes
  have cell := congrArg (fun f : RegionName→Nat→Cell Ext=>f "route_prob" (row.val*6+slot.val)) mem
  have located := read_probability_cell s (zerosWith M) (normalizedWeightWith M Bool.false s.mem) row slot
  exact cell.trans (located.trans (congrArg (Cell.mk .bf16) exactWord))


end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
