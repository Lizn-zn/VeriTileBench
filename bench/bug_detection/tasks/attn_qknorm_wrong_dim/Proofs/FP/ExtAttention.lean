import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtNormExecution
import bench.support.FP.Rounded.Model

namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 5800000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 6000

def attentionStage (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (ready : KeyRegs rest candidate head s) :
    {t : State Ext // run (profile rest) (attentionCode 16 16 128) s=some t} := by
  have oracle := dot_supported rest
  unfold OnExt.DotSupport at oracle
  refine ⟨?_,?_⟩
  swap
  simp [attentionCode,OnExt.body,OnExt.originalBody,OnExt.originalSource,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,store,State.scatter_regs,
    ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale,ready.kv,ready.headIndex,ready.query,ready.key,oracle]
  rfl

theorem attention_memory (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (ready : KeyRegs rest candidate head s) :
    (attentionStage rest candidate head s ready).val.mem=
      ((TileShape.allIndices [16,128]).foldl (fun t i=>t.write "out" (OnExt.headOffset 16 128 head i)
        (Cell.mk .bf16 (result rest s.mem head (normalizedQuery rest candidate s.mem head)
          (normalizedKey rest candidate s.mem head) i))) s).mem := by
  simp only [attentionStage]
  rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  simp only [result,probabilities,exponentials,scores,OnExt.vValues,OnExt.headOffset,
    ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.insertAxisIndex]
  simp only [bop,Function.comp_apply,id_eq,show (0.0:ℝ)=0 by norm_num]
  rfl

theorem attention_written (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (ready : KeyRegs rest candidate head s) (i : TileIndex [16,128]) :
    (attentionStage rest candidate head s ready).val.mem "out" (OnExt.headOffset 16 128 head i)=
      Cell.mk .bf16 (result rest s.mem head (normalizedQuery rest candidate s.mem head)
        (normalizedKey rest candidate s.mem head) i) := by
  rw [attention_memory]
  exact State.scatter_readback "out" _ _ s i (OnExt.headOffset_injective 16 16 128 head (by decide) (by decide))

theorem attention_frame (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (ready : KeyRegs rest candidate head s) (q : RegionName) (off : Nat)
    (outside : q≠"out" ∨ ∀ i : TileIndex [16,128], OnExt.headOffset 16 128 head i≠off) :
    (attentionStage rest candidate head s ready).val.mem q off=s.mem q off := by
  rw [attention_memory]
  exact State.scatter_frame _ _ _ _ _ _ (outside.imp_right fun h i _=>Ne.symm (h i)) s

theorem attention_ready (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (ready : KeyRegs rest candidate head s) :
    Ready rest (attentionStage rest candidate head s ready).val := by
  constructor <;>
    simp [attentionStage,State.setReg,State.scatter_regs,ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale]

#axiomsClean attention_written
#axiomsClean attention_frame
end
end VeriTile.Triton.FP.QKNormDimension.Rounded
