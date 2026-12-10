import bench.tritonbench_g.int8_quantization.Proofs.RoundedSteps
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002
noncomputable section
set_option maxHeartbeats 14000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

def beforeCast (M : Algebra Ext) (ops : Model.Primitives Ext) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) : State Ext :=
  ((((reduced M ops p positive entry).setReg "normalized" .real [p.width] (quotient M ops p positive entry)).setReg
    "normalized" .real [p.width] (normalized M ops p positive entry)).setReg
    "normalized" .real [p.width] (clipped M ops p positive entry)).setReg
    "biased" .real [p.width] (biased M ops p positive entry)

private theorem old_original (M : Algebra Ext) (ops : Model.Primitives Ext) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    run (Model.backend M ops) (Revision002.segment p 16 4) (reduced M ops p positive entry)=some (beforeCast M ops p positive entry) := by
  simp [Revision002.segment,_per_block_int8_repairedKernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Model.backend,Option.bind,numericLt,numericLe,bop,numeric,ofFloat,toFloat,
    beforeCast,reduced,classified,quotient,normalized,clipped,biased,ComputeDType.eraseDType]
  all_goals
    delta bop Model.offset Model.group loaded transformed flags sanitized scalar32 maximum scale usable denominator quotient normalized clipped biased
    first | rfl | simp_all (config := {maxSteps:=1000000}) only [Bool.false_eq_true, ↓reduceIte,Parameters.factor,factorTree,Broadcast.leftIndex,Broadcast.rightIndex]
    all_goals try rfl

private theorem old_candidate (M : Algebra Ext) (signs : BiasFold.HalfSigns M)
    (ops : Model.Primitives Ext) (p : Parameters) (positive : 0 < p.width) (entry : State Ext) :
    run (Model.backend M ops) (BiasFold.segment p 16 4) (reduced M ops p positive entry) =
      some (beforeCast M ops p positive entry) := by
  have choice (test : Bool) :
      M.binary (some .fp32) .real .mul (scalar32 M 0.5)
        (if test then scalar32 M 1.0 else scalar32 M (-1.0)) =
          if test then scalar32 M 0.5 else scalar32 M (-0.5) := by
    cases test
    · exact signs.2
    · exact signs.1
  simp [BiasFold.segment,_per_block_int8_repaired_candidateKernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Model.backend,Option.bind,numericLt,numericLe,bop,numeric,ofFloat,toFloat,
    beforeCast,reduced,classified,quotient,normalized,clipped,biased,ComputeDType.eraseDType,choice]
  all_goals
    delta bop Model.offset Model.group loaded transformed flags sanitized scalar32 maximum scale usable denominator quotient normalized clipped biased
    first | rfl | simp_all (config := {maxSteps:=1000000}) only [Bool.false_eq_true, ↓reduceIte]
    all_goals try rfl

theorem list_run (A B : Algebra Ext) (code : List ComputeStmt)
    (steps : ∀ i : Fin code.length,∀ s,step A code[i] s=step B code[i] s) :
    ∀ s,run A code s=run B code s := by
  have h : ∀ st∈code,∀ s,step A st s=step B st s := by
    intro st hs s
    obtain ⟨i,hi,rfl⟩:=List.getElem_of_mem hs
    exact steps ⟨i,hi⟩ s
  clear steps
  induction code with
  | nil=>intro s; simp [run]
  | cons st rest ih=>
    intro s
    simp only [run,h st (List.mem_cons_self) s]
    cases hs : step B st s
    · rfl
    · exact ih (fun x hx=>h x (List.mem_cons_of_mem _ hx)) _

theorem original_precast (r : Rounding) (plans : Plans) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    run (model r plans) (Revision002.segment p 0 20) entry=some (beforeCast (model r plans) (ops r plans) p positive entry) := by
  rw [list_run _ _ _ (fun i s=>prefix_steps r plans p s i)]
  have h : Revision002.segment p 0 20 = Revision002.segment p 0 16 ++ Revision002.segment p 16 4 := rfl
  rw [h,run_append]
  simp only [BiasFold.early_run (model r plans) (ops r plans) p positive,
    ←BiasFold.unchanged_prefix p,Option.bind_some,old_original, old]

theorem candidate_precast (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (entry : State Ext) :
    run (model r plans) (BiasFold.segment p 0 20) entry=some (beforeCast (model r plans) (ops r plans) p positive entry) := by
  rw [list_run _ _ _ (fun i s=>candidate_steps r plans p s i)]
  have h : BiasFold.segment p 0 20 = BiasFold.segment p 0 16 ++ BiasFold.segment p 16 4 := rfl
  rw [h,run_append]
  simp only [BiasFold.early_run (model r plans) (ops r plans) p positive,Option.bind_some,old_candidate _ (half_signs r ok plans), old]

#axiomsClean original_precast
#axiomsClean candidate_precast
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
