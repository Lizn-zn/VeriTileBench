import bench.tritonbench_g.int8_quantization.Proofs.RoundedPrecast
import bench.tritonbench_g.int8_quantization.Proofs.RoundedNumeric
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

theorem cast_run (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    run (model r plans) (Revision002.segment p 20 1) (beforeCast (model r plans) (ops r plans) p positive entry) =
      some (registers (model r plans) (ops r plans) p positive entry) := by
  let M:=model r plans
  let O:=ops r plans
  have conv (i : Lane p) : ((M.floatToInt (some .fp32) .real 8).getD (fun _=>none))
      (biased M O p positive entry i)=some (O.int8 (biased M O p positive entry i)) := by
    obtain ⟨x,hx,hsmall⟩:=biased_small r ok plans p positive entry i
    have h : biased M O p positive entry i=.fin x:=hx
    rw [h]
    obtain ⟨z,hz⟩:=trunc8_defined r plans x hsmall
    have hz' : (M.floatToInt (some .fp32) .real 8).getD (fun _=>none) (.fin x)=some z:=hz
    rw [hz']
    change some z=some ((((M.floatToInt (some .fp32) .real 8).getD (fun _=>none)) (.fin x)).getD 0)
    rw [hz']
    rfl
  have convertFun : (fun i : Lane p => ((M.floatToInt (some .fp32) .real 8).getD (fun _=>none))
        (biased M O p positive entry i))=(fun i => some (O.int8 (biased M O p positive entry i))) := funext conv
  have ready : (beforeCast M O p positive entry).regs .real [p.width] "biased"=some (biased M O p positive entry) := by
    unfold beforeCast
    simp
  change run M (Revision002.segment p 20 1) (beforeCast M O p positive entry)=some (registers M O p positive entry)
  simp only [Revision002.segment,_per_block_int8_repairedKernel,ComputeKernel.surfaceBody,List.drop,List.take,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,ofFloat,toFloat,ready]
  -- Actual float-to-int tag and source type do not change RoundedExt's conversion.
  have cf : M.floatToInt (some .fp32) .real 8 = some ((M.floatToInt (some .fp32) .real 8).getD (fun _=>none)) := rfl
  rw [cf]
  simp only [bind, Option.bind, pure, FloatDType.toTileDType, ready, id]
  rw [convertFun,collectValues?_some]
  rfl

theorem initial_original (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    run (model r plans) (Revision002.segment p 0 21) entry=some (registers (model r plans) (ops r plans) p positive entry) := by
  have h : Revision002.segment p 0 21=Revision002.segment p 0 20 ++ Revision002.segment p 20 1:=rfl
  rw [h,run_append,original_precast r plans p positive,Option.bind_some,cast_run r plans ok p positive]

theorem initial_candidate (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    run (model r plans) (BiasFold.segment p 0 21) entry=some (registers (model r plans) (ops r plans) p positive entry) := by
  have h : BiasFold.segment p 0 21=BiasFold.segment p 0 20 ++ Revision002.segment p 20 1:=rfl
  rw [h,run_append,candidate_precast r plans ok p positive,Option.bind_some,cast_run r plans ok p positive]

theorem original_run (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    exec (model r plans) (_per_block_int8_repairedKernel p) entry=some (finalState (model r plans) (ops r plans) p positive entry) := by
  have partition : (_per_block_int8_repairedKernel p).surfaceBody=Revision002.segment p 0 21 ++ Revision002.segment p 21 2:=rfl
  change run (model r plans) (_per_block_int8_repairedKernel p).surfaceBody entry=_
  rw [partition,run_append,initial_original r plans ok p positive,Option.bind_some]
  rw [list_run _ _ _ (fun i s=>stores_steps r plans p s i)]
  exact stores_run (model r plans) (ops r plans) p positive entry

theorem candidate_run (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    exec (model r plans) (_per_block_int8_repaired_candidateKernel p) entry=some (finalState (model r plans) (ops r plans) p positive entry) := by
  have partition : (_per_block_int8_repaired_candidateKernel p).surfaceBody=BiasFold.segment p 0 21 ++ Revision002.segment p 21 2:=rfl
  change run (model r plans) (_per_block_int8_repaired_candidateKernel p).surfaceBody entry=_
  rw [partition,run_append,initial_candidate r plans ok p positive,Option.bind_some]
  rw [list_run _ _ _ (fun i s=>stores_steps r plans p s i)]
  exact stores_run (model r plans) (ops r plans) p positive entry

#axiomsClean cast_run
#axiomsClean original_run
#axiomsClean candidate_run
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
