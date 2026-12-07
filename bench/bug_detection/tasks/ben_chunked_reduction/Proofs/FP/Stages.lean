import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Source
import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Words

namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (widenedInput)
noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 14000
set_option maxHeartbeats 7000000
set_option linter.unusedSimpArgs false

abbrev RowTotalsOn (α : Type) (rows : Nat) := Values α .real [rows,1]

abbrev RowTotals (rows : Nat) := RowTotalsOn Carrier rows

def weights (M : Algebra α) (width : Nat) (s : State α) :
    Values α .real [width] :=
  fun i => M.fp32Load ((s.mem "weight" i.1.val).read .real)

def seedTotals (M : Algebra α) (rows : Nat) : RowTotalsOn α rows :=
  fun _ => M.literal (some .fp32) .real 0

structure Ready (M : Algebra α) (rows width piece : Nat) (initial s : State α)
    (acc : RowTotalsOn α rows) : Prop where
  r : s.regs .nat [rows] "r" = some (fun i => i.1.val)
  j : s.regs .nat [width] "j" = some (fun i => i.1.val)
  k : s.regs .nat [piece] "k" = some (fun i => i.1.val)
  w : s.regs .real [width] "w" = some (weights M width initial)
  f : s.regs .real [rows,width] "f" = some (widenedInput M rows width initial)
  ss : s.regs .real [rows,1] "ss" = some acc
  mem : s.mem = initial.mem

def setup (M : Algebra α) (rows width piece : Nat) (initial : State α) :
    {s : State α // run M (prefixSource rows width piece).surfaceBody initial = some s} := by
  refine ⟨?_,?_⟩
  swap
  simp [prefixSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,Region.cast,Option.bind,ComputeDType.eraseDType]
  rfl

theorem setup_ready (M : Algebra α) (rows width piece : Nat) (initial : State α) :
    Ready M rows width piece initial (setup M rows width piece initial).val (seedTotals M rows) := by
  constructor <;> simp [setup,State.setReg,weights,widenedInput,offset,seedTotals,toFloat,ofFloat,
    bop,Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType,TileShape.dropInsertedIndex, Function.comp_apply]
  all_goals rfl

def pieceInput (M : Algebra α) (rows width piece q : Nat) (initial : State α) :
    Values α .real [rows,piece] :=
  fun i => M.cast (some .fp32) .bf16 .real
    ((initial.mem "x" (i.1.val*width + q*piece + i.2.1.val)).read .bf16)

def pieceSum (M : Algebra α) (rows width piece q : Nat) (initial : State α) :
    RowTotalsOn α rows :=
  M.reduceSum (some .fp32) (shape:=[rows,piece]) 1 Bool.true (fun i =>
    let x := pieceInput M rows width piece q initial i
    M.binary (some .fp32) .real .mul x x)

def nextTotals (M : Algebra α) (rows width piece pieces step : Nat)
    (initial : State α) (acc : RowTotalsOn α rows) : RowTotalsOn α rows :=
  fun i => M.binary (some .fp32) .real .add (acc i)
    (pieceSum M rows width piece (pieces-1-step) initial i)

def bodyState (M : Algebra α) (rows width piece pieces chunk : Nat)
    (initial s : State α) (acc : RowTotalsOn α rows)
    (h : Ready M rows width piece initial s acc) :
    {t : State α // run M (loopBody rows width piece pieces)
      (s.setReg "chunk" .nat [] (fun _ => chunk)) = some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [loopBody,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,Region.cast,ComputeDType.eraseDType,Option.bind,h.r,h.k,h.ss,h.mem]
  rfl

theorem body_ready (M : Algebra α) (rows width piece pieces chunk : Nat)
    (initial s : State α) (acc : RowTotalsOn α rows) (h : Ready M rows width piece initial s acc) :
    Ready M rows width piece initial (bodyState M rows width piece pieces chunk initial s acc h).val
      (nextTotals M rows width piece pieces chunk initial acc) := by
  constructor <;> simp [bodyState,State.setReg,h.r,h.j,h.k,h.w,h.f,h.mem,nextTotals,pieceSum,
    pieceInput,bop,Broadcast.leftIndex,Broadcast.rightIndex,toFloat,ofFloat,Function.comp_apply]
  all_goals rfl

def result (M : Algebra α) (rows width : Nat) (divisor : ℝ)
    (initial : State α) (acc : RowTotalsOn α rows) : Values α .bf16 [rows,width] :=
  fun i =>
    let mean := M.binary (some .fp32) .real .div (acc (i.1,(0 : Fin 1),PUnit.unit))
      (M.literal (some .fp32) .real divisor)
    let variance := M.binary (some .fp32) .real .add mean (M.literal (some .fp32) .real 0.000001)
    let scaled := M.binary (some .fp32) .real .mul (widenedInput M rows width initial i)
      (M.unary (some .fp32) .rsqrt variance)
    M.cast none .real .bf16 (M.binary (some .fp32) .real .mul
      (weights M width initial (i.2.1,PUnit.unit)) scaled)

def finish (M : Algebra α) (rows width piece pieces : Nat)
    (initial s : State α) (acc : RowTotalsOn α rows) (h : Ready M rows width piece initial s acc) :
    {t : State α // run M (suffixBody rows width piece pieces) s = some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [suffixBody,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,
    Option.bind,State.scatter_regs,h.r,h.j,h.w,h.f,h.ss]
  rfl

theorem finish_mem (M : Algebra α) (rows width piece pieces : Nat)
    (initial s : State α) (acc : RowTotalsOn α rows) (h : Ready M rows width piece initial s acc) :
    (finish M rows width piece pieces initial s acc h).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M rows width width initial acc i))) s).mem := by
  simp only [finish]
  rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  simp only [offset,result,bop,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,Function.comp_apply]
  rfl

#axiomsClean setup_ready
#axiomsClean body_ready
#axiomsClean finish_mem
end
end VeriTile.Triton.FP.ChunkedReduction
