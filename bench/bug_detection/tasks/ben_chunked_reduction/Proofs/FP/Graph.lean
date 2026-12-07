import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Stages
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset matrix_bound)
noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false

def foldTotals (M : Algebra α) (rows width piece pieces : Nat) (initial : State α)
    (start count : Nat) (acc : RowTotalsOn α rows) : RowTotalsOn α rows :=
  match count with
  | 0 => acc
  | n+1 => foldTotals M rows width piece pieces initial (start+1) n
      (nextTotals M rows width piece pieces start initial acc)

def runLoop (M : Algebra α) (rows width piece pieces : Nat) (initial : State α)
    (start count : Nat) (s : State α) (acc : RowTotalsOn α rows)
    (h : Ready M rows width piece initial s acc) :
    {t : State α // range M "chunk" start (start+count) 1 (loopBody rows width piece pieces) s=some t ∧
      Ready M rows width piece initial t (foldTotals M rows width piece pieces initial start count acc)} := by
  induction count generalizing start s acc with
  | zero => exact ⟨s,by simp [range],h⟩
  | succ n ih =>
    let body := bodyState M rows width piece pieces start initial s acc h
    let total := nextTotals M rows width piece pieces start initial acc
    have ready := body_ready M rows width piece pieces start initial s acc h
    let tail := ih (start+1) body.val total ready
    refine ⟨tail.val,?_,tail.property.2⟩
    have active : start<start+(n+1) := by omega
    have sameStop : start+(n+1)=(start+1)+n := by omega
    rw [range.eq_1]
    simp only [show (1 : Nat)≠0 by decide,active,↓reduceIte,body.property,Option.bind_some]
    simpa only [sameStop] using tail.property.1

def candidateTotals (M : Algebra α) (rows width piece pieces : Nat) (initial : State α) :
    RowTotalsOn α rows :=
  foldTotals M rows width piece pieces initial 0 pieces (seedTotals M rows)

def loopFromSetup (M : Algebra α) (rows width piece pieces : Nat) (initial : State α) :=
  runLoop M rows width piece pieces initial 0 pieces (setup M rows width piece initial).val
    (seedTotals M rows) (setup_ready M rows width piece initial)

def candidateExecution (M : Algebra α) (rows width piece pieces : Nat) (initial : State α) :
    {t : State α // run M (candidateSource rows width piece pieces).surfaceBody initial = some t} := by
  let started := setup M rows width piece initial
  let loop := loopFromSetup M rows width piece pieces initial
  let suffix := finish M rows width piece pieces initial loop.val
    (candidateTotals M rows width piece pieces initial) loop.property.2
  refine ⟨suffix.val,?_⟩
  rw [candidate_split,List.append_assoc,run_append]
  simp only [started.property,Option.bind_some]
  rw [run_append]
  have loopRun : run M [.forRangeDyn "chunk" (.constNat 0) (.constNat pieces) (.constNat 1)
      (loopBody rows width piece pieces)] started.val = some loop.val := by
    simpa [run,step,evalExpr,evalOp_unfold] using loop.property.1
  rw [loopRun]
  exact suffix.property

theorem candidate_read (M : Algebra α) (rows width piece pieces : Nat) (initial : State α)
    (i : TileIndex [rows,width]) :
    (candidateExecution M rows width piece pieces initial).val.mem "out" (offset i) =
      Cell.mk .bf16 (result M rows width width initial (candidateTotals M rows width piece pieces initial) i) := by
  inline_lets =>
    let loop := loopFromSetup M rows width piece pieces initial
    change (finish M rows width piece pieces initial loop.val
      (candidateTotals M rows width piece pieces initial) loop.property.2).val.mem "out" (offset i) = _
    rw [finish_mem]
    apply State.scatter_readback
    have equal : @offset rows width = TileShape.linearIndex [rows,width] := by
      funext j
      simp [offset,TileShape.linearIndex,TileShape.product]
    rw [equal]
    exact FP.DenseTile.linearIndex_injective [rows,width]

#axiomsClean runLoop
#axiomsClean candidateExecution
#axiomsClean candidate_read
end
end VeriTile.Triton.FP.ChunkedReduction
