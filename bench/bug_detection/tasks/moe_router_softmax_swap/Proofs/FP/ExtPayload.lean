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
set_option maxRecDepth 19000
set_option maxHeartbeats 7600000
set_option linter.unusedVariables false


/-- Neither the expert nor the shared MLP reads the router buffer after selection. -/
def withoutRouter (mem : RegionName→Nat→Cell Ext) : RegionName→Nat→Cell Ext :=
  fun r i=>if r="router" then Cell.mk .real (value32 zero32) else mem r i

abbrev Payload (mem : RegionName→Nat→Cell Ext) : Prop := SampleMemory (withoutRouter mem)

theorem preserve_payload (a b : RegionName→Nat→Cell Ext) (source : Payload a)
    (frame : ∀ (r : RegionName) i, r≠"out" → r≠"route_index" → r≠"route_score" → r≠"route_prob" → b r i=a r i) :
    Payload b := by
  apply preserve_sample _ _ source
  intro r i out index score prob
  by_cases router : r="router" <;>
    simp only [withoutRouter,router,if_true,if_false,frame r i out index score prob]

theorem payload_expert_word (rest : Algebra Ext) (mem : RegionName→Nat→Cell Ext)
    (sample : Payload mem) (token slot : Nat) :
    expertValue (sigmoidRest rest) mem token slot (0,0,PUnit.unit) =
      Ext.fin (if slot=0 then unit else 0) := by
  have frame : expertValue (sigmoidRest rest) (withoutRouter mem) token slot =
      expertValue (sigmoidRest rest) mem token slot := by
    have input : tokenInput (withoutRouter mem) token = tokenInput mem token := rfl
    have gate : gateInput (withoutRouter mem) "gate" slot = gateInput mem "gate" slot := rfl
    have up : gateInput (withoutRouter mem) "up" slot = gateInput mem "up" slot := rfl
    have down : downInput (withoutRouter mem) slot = downInput mem slot := rfl
    simp only [expertValue,expertActivation,input,gate,up,down]
  rw [←frame]
  exact VeriTile.Triton.FP.MoETopKRenorm.OnExt.expert_word (sigmoidRest rest) (withoutRouter mem) sample token slot

theorem payload_shared_zero (rest : Algebra Ext) (mem : RegionName→Nat→Cell Ext)
    (sample : Payload mem) :
    sharedDelta (sigmoidRest rest) mem (0,0,PUnit.unit)=value16 zero16 := by
  have frame : sharedDelta (sigmoidRest rest) (withoutRouter mem)=sharedDelta (sigmoidRest rest) mem := by
    have input : xValues (withoutRouter mem) = xValues mem := rfl
    have gate : sharedGate (withoutRouter mem) "shared_gate" = sharedGate mem "shared_gate" := rfl
    have up : sharedGate (withoutRouter mem) "shared_up" = sharedGate mem "shared_up" := rfl
    have down : sharedDown (withoutRouter mem) = sharedDown mem := rfl
    simp only [sharedDelta,sharedActivation,input,gate,up,down]
  rw [←frame]
  exact VeriTile.Triton.FP.MoETopKRenorm.OnExt.no_shared_delta (sigmoidRest rest) (withoutRouter mem) sample


end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
