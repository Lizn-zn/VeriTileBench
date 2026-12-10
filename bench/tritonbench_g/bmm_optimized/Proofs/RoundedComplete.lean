import bench.tritonbench_g.bmm_optimized.Proofs.RoundedBody
import bench.tritonbench_g.bmm_optimized.Proofs.RoundedPrelude

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt BmmOptimized Source Execution
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem loop_rounded_execution (r : Rounding) (plans : Plans)
    (p : Parameters) (initial current : State Ext) (k : Nat)
    (hk : k ≤ iterations p) (h : RoundedInvariant r plans p initial k current) :
    ∃ final,FP.Structural.range (model r plans) "_" k (iterations p) 1 (body p) current=some final ∧
      RoundedInvariant r plans p initial (iterations p) final := by
  have aux : ∀ fuel k (current : State Ext),iterations p-k=fuel → k ≤ iterations p →
      RoundedInvariant r plans p initial k current →
      ∃ final,FP.Structural.range (model r plans) "_" k (iterations p) 1 (body p) current=some final ∧
        RoundedInvariant r plans p initial (iterations p) final := by
    intro fuel
    induction fuel with
    | zero =>
      intro k current eq bound h
      have eq : k=iterations p := by omega
      subst k
      exact ⟨current,by rw [FP.Structural.range,if_neg (by decide),if_neg (Nat.lt_irrefl _)],h⟩
    | succ fuel ih =>
      intro k current eq bound h
      have hk : k < iterations p := by omega
      have hset:=loop_register r plans p initial current k h
      let next:=body_rounded_result r plans p initial (current.setReg "_" .nat [] (fun _=>k)) k
      have hn : RoundedInvariant r plans p initial (k+1) next := body_rounded_invariant r plans p initial _ k hset
      obtain ⟨final,run,hf⟩:=ih (k+1) next (by omega) (by omega) hn
      refine ⟨final,?_,hf⟩
      rw [FP.Structural.range,if_neg (by decide),if_pos hk,body_rounded_execution r plans p initial _ k hset]
      exact run
  exact aux _ k current rfl hk h

def scatterRounded (r : Rounding) (plans : Plans) (p : Parameters)
    (initial current : State Ext) : State Ext :=
  (TileShape.allIndices [p.TM,p.TN]).foldl (fun state i=>
    if active p initial i then state.write p.O (oOffset p initial i)
      (.mk .real (roundedAccum r plans p initial (iterations p) i)) else state) current

def epilogue_rounded_result (r : Rounding) (plans : Plans) (p : Parameters)
    (initial current : State Ext) := scatterRounded r plans p initial (storeMaskResult p initial current)

theorem epilogue_rounded_execution (r : Rounding) (plans : Plans)
    (p : Parameters) (initial current : State Ext)
    (h : RoundedInvariant r plans p initial (iterations p) current) :
    FP.Structural.run (model r plans) (epilogue p) current=some (epilogue_rounded_result r plans p initial current) := by
  have hm:=h.maskM
  have hn:=h.maskN
  cases dm : p.divM <;> cases dn : p.divN <;> cases dk : p.divK
  all_goals
    simp only [dm,dn,Bool.false_eq_true,false_implies,true_implies] at hm hn
    simp [epilogue,parts,kernel,bmm_kernel,bmm_kernel_quotient_remainderKernel,Bool.false_eq_true,Bool.true_eq,VeriTile.Triton.Source.dynamicRange?,ComputeKernel.surfaceBody,
      dm,dn,dk,epilogue_rounded_result,scatterRounded,storeMaskResult,active,
      FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      evalOffsets,FP.Structural.store,numeric,FP.Structural.bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,
      ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,
      Option.bind,integralFloorDiv,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,
      h.optrs,h.acc,hm,hn]
    try rfl

private theorem scatterRounded_rounded_memory (r : Rounding) (plans : Plans) (p : Parameters)
    (initial current : State Ext) (h : current.mem=initial.mem) :
    (scatterRounded r plans p initial current).mem=(scatterRounded r plans p initial initial).mem := by
  unfold scatterRounded
  have aux : ∀ (lanes : List (TileIndex [p.TM,p.TN])) (left right : State Ext),
      left.mem=right.mem →
      (lanes.foldl (fun state i=>if active p initial i then state.write p.O (oOffset p initial i)
        (.mk .real (roundedAccum r plans p initial (iterations p) i)) else state) left).mem=
      (lanes.foldl (fun state i=>if active p initial i then state.write p.O (oOffset p initial i)
        (.mk .real (roundedAccum r plans p initial (iterations p) i)) else state) right).mem := by
    intro lanes
    induction lanes with
    | nil=>intro left right h;exact h
    | cons i lanes ih=>
      intro left right h
      simp only [List.foldl_cons]
      split_ifs <;> apply ih
      · simp [State.write,h]
      · exact h
  exact aux _ current initial h

theorem rounded_correctness (r : Rounding) (plans : Plans)
    (p : Parameters) (initial : State Ext) :
    ∃ final,FP.Structural.exec (model r plans) (kernel p) initial=some final ∧
      final.mem=(scatterRounded r plans p initial initial).mem := by
  let start:=preludeResult zeroScalar p initial
  obtain ⟨middle,hm,hi⟩:=loop_rounded_execution r plans p initial start 0 (by omega)
    (prelude_invariant r plans p initial)
  let finish:=epilogue_rounded_result r plans p initial middle
  refine ⟨finish,?_,?_⟩
  · change FP.Structural.run (model r plans) (kernel p).surfaceBody initial=some finish
    rw [source_decomposition]
    have hp:=prelude_execution r plans p initial
    have hl : FP.Structural.run (model r plans) [.forRangeDyn "_" (.constNat 0) (.ref .nat [] "num_iters")
        (.constNat 1) (body p)] start=some middle := by
      have hstart:=prelude_invariant r plans p initial
      simpa [FP.Structural.run,FP.Structural.step,evalOp_unfold,hstart.iterations] using hm
    rw [FP.Structural.run_append,FP.Structural.run_append,hp,Option.bind_some,hl,Option.bind_some]
    exact epilogue_rounded_execution r plans p initial middle hi
  · apply scatterRounded_rounded_memory
    cases dm : p.divM <;> cases dn : p.divN <;>
      simp [storeMaskResult,dm,dn,hi.memory]

#axiomsClean loop_rounded_execution
#axiomsClean epilogue_rounded_execution
#axiomsClean rounded_correctness
end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
