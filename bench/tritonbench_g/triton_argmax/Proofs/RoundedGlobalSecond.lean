import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalGridSafety
import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalIntegerSecond
import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalFloatingSecond
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def bindingIndex (rd : Rounding) (plans : Plans) {casts kind} (binding : BoundSource.Binding casts kind) (c : GlobalConfig)
    (s : State Ext) (positive : 0<c.midBlock) : Nat :=
  match binding with
  | .floating k _ _ => floatSecondIndex rd plans k s BoundSource.V c.blocks c.midBlock positive
  | .integer k _ => intSecondIndex k s BoundSource.V c.blocks c.midBlock

def midIndex (rd : Rounding) (plans : Plans) (g : GlobalCall) (s : State Ext) (positive : 0<g.config.midBlock) : Nat :=
  bindingIndex rd plans g.binding g.config s positive

def secondWritten (rd : Rounding) (plans : Plans) (g : GlobalCall) (s : State Ext) (positive : 0<g.config.midBlock) : State Ext :=
  s.write (Region.cast BoundSource.O) 0 (.mk .int ((s.mem (Region.cast BoundSource.I) (midIndex rd plans g s positive)).read .int))

theorem second_run (rd : Rounding) (plans : Plans) (g : GlobalCall) (s : State Ext) (positive : 0<g.config.midBlock) :
    ∃ t,(stageTwo rd plans g).run s=some t ∧ t.mem=(secondWritten rd plans g s positive).mem := by
  rcases g with ⟨casts,kind,binding,c,wide⟩
  unfold stageTwo Invocation.run
  rw [JITIO.secondLaunch_initial]
  cases binding with
  | floating k round codec => exact floatSecond_run rd plans k s BoundSource.V BoundSource.I BoundSource.O c.blocks c.midBlock positive
  | integer k zero => exact intSecond_run k (GModel rd plans) s BoundSource.V BoundSource.I BoundSource.O c.blocks c.midBlock

theorem second_safe (rd : Rounding) (plans : Plans) (g : GlobalCall) (s : State Ext) (positive : 0<g.config.midBlock)
    (bounds : RegionName→Nat) (values : ∀ i<g.config.blocks,i<bounds BoundSource.V) (window : g.config.midBlock≤bounds (Region.cast BoundSource.I))
    (out : 0<bounds (Region.cast BoundSource.O)) : (stageTwo rd plans g).Safe bounds s := by
  rcases g with ⟨casts,kind,binding,c,wide⟩
  unfold stageTwo Invocation.Safe
  rw [JITIO.secondLaunch_initial]
  cases binding with
  | floating k round codec => exact floatSecond_safe rd plans k s BoundSource.V BoundSource.I BoundSource.O c.blocks c.midBlock positive bounds values window out
  | integer k zero =>
    apply intSecond_safe k (GModel rd plans) s BoundSource.V BoundSource.I BoundSource.O c.blocks c.midBlock bounds values _ out
    exact lt_of_lt_of_le (int_argmax_lt positive _) window

theorem second_memory (rd : Rounding) (plans : Plans) (g : GlobalCall) (s t : State Ext) (positive : 0<g.config.midBlock) (same : s.mem=t.mem) :
    (secondWritten rd plans g s positive).mem=(secondWritten rd plans g t positive).mem := by
  have hi : midIndex rd plans g s positive=midIndex rd plans g t positive := by
    rcases g with ⟨casts,kind,binding,c,wide⟩
    cases binding with
    | floating k round codec =>
      have loadEq : floatSecondLoad rd plans k s BoundSource.V c.blocks c.midBlock=
          floatSecondLoad rd plans k t BoundSource.V c.blocks c.midBlock := by
        funext lane
        cases k <;> simp [floatSecondLoad,same]
      simp [midIndex,bindingIndex,floatSecondIndex,loadEq]
    | integer k zero => simp [midIndex,bindingIndex,intSecondIndex,same]
  simp [secondWritten,State.write,hi,same]
#axiomsClean second_run
#axiomsClean second_safe
#axiomsClean second_memory
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
