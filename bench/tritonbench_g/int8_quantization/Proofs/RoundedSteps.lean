import bench.tritonbench_g.int8_quantization.Proofs.RoundedHalfSigns
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

abbrev old (r : Rounding) (plans : Plans) := Model.backend (model r plans) (ops r plans)

theorem prefix_steps (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (i : Fin (Revision002.segment p 0 20).length) :
    step (model r plans) (Revision002.segment p 0 20)[i] s=step (old r plans) (Revision002.segment p 0 20)[i] s := by
  change Fin 20 at i
  fin_cases i <;> cases hq : p.query
  all_goals simp (maxSteps:=300000) [Revision002.segment,_per_block_int8_repairedKernel,ComputeKernel.surfaceBody,step,run,evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,numericLt,numericLe,numericEq,natLt,natLe,bop,numeric,
    ofFloat,toFloat,Region.cast,ComputeDType.eraseDType,Model.backend,old,ops,hq,model,FP.ScalarReduction.algebra,
    algebraOf,State.setReg]
  all_goals try rfl

theorem candidate_steps (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (i : Fin (BiasFold.segment p 0 20).length) :
    step (model r plans) (BiasFold.segment p 0 20)[i] s=step (old r plans) (BiasFold.segment p 0 20)[i] s := by
  change Fin 20 at i
  fin_cases i <;> cases hq : p.query
  all_goals simp (maxSteps:=300000) [BiasFold.segment,_per_block_int8_repaired_candidateKernel,ComputeKernel.surfaceBody,step,run,evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,numericLt,numericLe,numericEq,natLt,natLe,bop,numeric,
    ofFloat,toFloat,Region.cast,ComputeDType.eraseDType,Model.backend,old,ops,hq,model,FP.ScalarReduction.algebra,
    algebraOf,State.setReg]
  all_goals try rfl

theorem stores_steps (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (i : Fin (Revision002.segment p 21 2).length) :
    step (model r plans) (Revision002.segment p 21 2)[i] s=step (old r plans) (Revision002.segment p 21 2)[i] s := by
  change Fin 2 at i
  fin_cases i <;> simp (maxSteps:=300000) [Revision002.segment,_per_block_int8_repairedKernel,ComputeKernel.surfaceBody,step,run,evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,numericLt,numericLe,numericEq,natLt,natLe,bop,numeric,
    ofFloat,toFloat,Region.cast,ComputeDType.eraseDType,Model.backend,old,ops,model,FP.ScalarReduction.algebra,
    algebraOf,State.setReg,FP.Structural.store]
  all_goals try rfl

#axiomsClean prefix_steps
#axiomsClean candidate_steps
#axiomsClean stores_steps
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
