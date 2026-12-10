import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedStoreSteps
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 8000000

/-- Internal carry production and postprocessing use different FP32 cast
slots in the actual source. Gates and zero are unchanged across the phases. -/
def Compatible (M W : Algebra Ext) : Prop :=
  M.literal=W.literal ∧ M.fp32Load=W.fp32Load

theorem round_compatible (r : Rounding) (plans : Plans) : Compatible (adapted r plans) (storeModel r plans) :=
  ⟨rfl,rfl⟩

theorem context_compatible (M W : Algebra Ext) (h : Compatible M W) (c : Config)
    (initial current : State Ext) (a : Carries Ext c) (ctx : Context M c initial a current) :
    Context W c initial a current := by
  rcases h with ⟨literal,load⟩
  refine ⟨ctx.memory,ctx.key,ctx.time,ctx.head,ctx.heads,ctx.rows,?_,?_,ctx.dq,ctx.dk,ctx.ds,ctx.dgLast,?_⟩
  · simpa only [gate,zero,literal,load] using ctx.gate
  · simpa only [gateLast,load] using ctx.last
  · simpa only [zero,literal] using ctx.dg

/-- The complete postprocessing and output scatter use the W port, applied
to the independently computed M carry. -/
def mixedWritten (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (a : Carries Ext c) : State Ext :=
  writeG W c s (writeQK W c s (writeQK W c s s "dq" (answerQ W dot c s a)) "dk" (answerK W dot c s a))
    (answerG W dot c s a)

def mixedFinal (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) : State Ext :=
  let middle := loopState M dot c s
  finish W dot c middle.val middle.property

theorem mixedFinal_memory (M W : Algebra Ext) (compatible : Compatible M W)
    (dot : Dot Ext) (c : Config) (s : State Ext) :
    (mixedFinal M W dot c s).mem=(mixedWritten M W dot c s (accumulated M dot c s (valueBlocks c))).mem := by
  let middle:=loopState M dot c s
  have ctx := context_compatible M W compatible c s middle.val _ (loop_context M dot c s)
  exact stores_memory W dot c s _ _
    (post_context W dot c s middle.val _ ctx middle.property)
    (post_ready W dot c middle.val middle.property)

#axiomsClean round_compatible
#axiomsClean context_compatible
#axiomsClean mixedFinal_memory
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
