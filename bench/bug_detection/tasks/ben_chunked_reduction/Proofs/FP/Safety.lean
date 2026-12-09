import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Graph
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (matrix_bound)
noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false

theorem prefix_safe (M : Algebra α) (rows : Nat) (bounds : RegionName → Nat)
    (hx : rows*2048 ≤ bounds "x") (hw : 2048 ≤ bounds "weight") (s : State α) :
    Safety.traceSafeList M bounds (prefixSource rows 2048 256).surfaceBody s := by
  simp [prefixSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,
    Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.dropInsertedIndex]
  simp only [Safety.safeOp.eq_def,true_and,and_true]
  exact ⟨fun r j _ => (matrix_bound r j).trans_le hx,fun j => j.isLt.trans_le hw⟩

theorem chunk_address {rows chunk : Nat} (h : chunk<8) (r : Fin rows) (j : Fin 256) :
    r.val*2048 + (8-1-chunk)*256 + j.val < rows*2048 := by
  have bound : (8-1-chunk)*256 + j.val < 2048 := by omega
  let col : Fin 2048 := ⟨_,bound⟩
  have whole := matrix_bound r col
  dsimp [col] at whole
  omega

theorem body_safe (M : Algebra α) (rows chunk : Nat) (active : chunk<8)
    (bounds : RegionName → Nat) (hx : rows*2048 ≤ bounds "x") (initial s : State α)
    (acc : RowTotalsOn α rows) (h : Ready M rows 2048 256 initial s acc) :
    Safety.traceSafeList M bounds (loopBody rows 2048 256 8)
      (s.setReg "chunk" .nat [] (fun _ => chunk)) := by
  simp [loopBody,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,
    Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    TileShape.dropInsertedIndex,h.r,h.k,h.ss,h.mem]
  simp only [Safety.safeOp.eq_def,true_and,and_true]
  exact fun r j _ => (chunk_address active r j).trans_le hx

theorem suffix_safe (M : Algebra α) (rows : Nat) (bounds : RegionName → Nat)
    (ho : rows*2048 ≤ bounds "out") (initial s : State α)
    (acc : RowTotalsOn α rows) (h : Ready M rows 2048 256 initial s acc) :
    Safety.traceSafeList M bounds (suffixBody rows 2048 256 8) s := by
  simp [suffixBody,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,
    Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    TileShape.dropInsertedIndex,h.r,h.j,h.w,h.f,h.ss,numeric,bop,store,State.scatter_regs]
  simp only [Safety.safeOp.eq_def,true_and,and_true]
  exact fun r j => (matrix_bound r j).trans_le ho

theorem loop_safe (M : Algebra α) (rows : Nat) (bounds : RegionName → Nat)
    (hx : rows*2048 ≤ bounds "x") (initial s : State α) (acc : RowTotalsOn α rows)
    (ready : Ready M rows 2048 256 initial s acc) :
    Safety.rangeSafe M bounds "chunk" 0 8 1 (loopBody rows 2048 256 8) s := by
  inline_lets =>
    apply Safety.rangeSafe_of_invariant M bounds "chunk" 8 1 (loopBody rows 2048 256 8)
      (fun _ s => ∃ values, Ready M rows 2048 256 initial s values)
    · intro index active prior h
      obtain ⟨values,priorReady⟩ := h
      exact body_safe M rows index active bounds hx initial prior values priorReady
    · intro index active prior h t ran
      obtain ⟨values,priorReady⟩ := h
      let next := bodyState M rows 2048 256 8 index initial prior values priorReady
      have same : next.val=t := Option.some.inj (next.property.symm.trans ran)
      rw [←same]
      exact ⟨_,body_ready M rows 2048 256 8 index initial prior values priorReady⟩
    · exact ⟨acc,ready⟩

theorem candidate_safe (M : Algebra α) (rows : Nat) (bounds : RegionName → Nat)
    (hx : rows*2048 ≤ bounds "x") (hw : 2048 ≤ bounds "weight")
    (ho : rows*2048 ≤ bounds "out") (s : State α) :
    Safety.traceSafeList M bounds (candidateSource rows 2048 256 8).surfaceBody s := by
  inline_lets =>
    rw [candidate_split,List.append_assoc,Safety.traceSafeList_append]
    refine ⟨prefix_safe M rows bounds hx hw s,?_⟩
    intro afterPrefix ran
    let started := setup M rows 2048 256 s
    have same : started.val=afterPrefix := Option.some.inj (started.property.symm.trans ran)
    rw [←same]
    simp only [List.cons_append,List.nil_append,Safety.traceSafeList_cons]
    have holds := loop_safe M rows bounds hx s started.val (seedTotals M rows) (setup_ready M rows 2048 256 s)
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,Safety.safeOp.eq_def,evalExpr,evalOp_unfold] using holds
    · intro afterLoop ranLoop
      let loop := loopFromSetup M rows 2048 256 8 s
      have equation : step M (.forRangeDyn "chunk" (.constNat 0) (.constNat 8) (.constNat 1)
          (loopBody rows 2048 256 8)) started.val = some loop.val := by
        simpa [step,evalExpr,evalOp_unfold] using loop.property.1
      have eq : loop.val=afterLoop := Option.some.inj (equation.symm.trans ranLoop)
      rw [←eq]
      exact suffix_safe M rows bounds ho s loop.val (candidateTotals M rows 2048 256 8 s) loop.property.2

#axiomsClean prefix_safe
#axiomsClean body_safe
#axiomsClean suffix_safe
#axiomsClean loop_safe
#axiomsClean candidate_safe
end
end VeriTile.Triton.FP.ChunkedReduction
