import bench.bug_detection.tasks.ben_ce_vocab_parallel.Proofs.FP.Source
import bench.support.FP.DenseTile
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.SiluExpansion

namespace VeriTile.Triton.FP.VocabParallel.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.VocabParallel (source originalSource candidateSource)
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1400

def execution (M : Algebra Ext) (candidate : Bool) (rows half : Nat)
    (s : State Ext) (positive : 0<half) :
    {t : State Ext // run M (source candidate rows half).surfaceBody s = some t} := by
  have fullPositive : 0<half+half := by omega
  cases candidate
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [source,originalSource,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
      Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,positive,fullPositive]
    rfl

def target (s : State Ext) (r : Nat) : Nat := (s.mem "target" r).read .nat

def load32 (M : Algebra Ext) (s : State Ext) (off : Nat) : Ext :=
  M.cast (some .fp32) .bf16 .real ((s.mem "x" off).read .bf16)

def matrix (M : Algebra Ext) (rows width part start : Nat) (s : State Ext) :
    Values Ext .real [rows,part] :=
  fun i => load32 M s (i.1.val*width+start+i.2.1.val)

def maxAt (M : Algebra Ext) (rows width part start : Nat) (s : State Ext) :
    Values Ext .real [rows] :=
  M.reduceMax (some .fp32) (shape:=[rows,part]) 1 Bool.false (matrix M rows width part start s)

def expAt (M : Algebra Ext) (rows width part start : Nat) (s : State Ext) :
    Values Ext .real [rows,part] :=
  fun i => M.unary (some .fp32) .exp (M.binary (some .fp32) .real .sub
    (matrix M rows width part start s i) (maxAt M rows width part start s (i.1,PUnit.unit)))

def sumAt (M : Algebra Ext) (rows width part start : Nat) (s : State Ext) :
    Values Ext .real [rows] :=
  M.reduceSum (some .fp32) (shape:=[rows,part]) 1 Bool.false (expAt M rows width part start s)

def lse (M : Algebra Ext) (rows width part start : Nat) (s : State Ext) :
    Values Ext .real [rows] :=
  fun i => M.binary (some .fp32) .real .add (maxAt M rows width part start s i)
    (M.unary (some .fp32) .log (sumAt M rows width part start s i))

def join (M : Algebra Ext) (a b : Ext) : Ext :=
  let m := M.binary (some .fp32) .real .max a b
  let e := fun x => M.unary (some .fp32) .exp (M.binary (some .fp32) .real .sub x m)
  M.binary (some .fp32) .real .add m
    (M.unary (some .fp32) .log (M.binary (some .fp32) .real .add (e a) (e b)))

def result (M : Algebra Ext) (candidate : Bool) (rows half : Nat) (s : State Ext) :
    Values Ext .bf16 [rows] :=
  fun i =>
    let width := half+half
    let t := load32 M s (i.1.val*width+target s i.1.val)
    let normalizer := if candidate then join M (lse M rows width half 0 s i) (lse M rows width half half s i)
      else lse M rows width width 0 s i
    M.cast none .real .bf16 (M.binary (some .fp32) .real .sub normalizer t)

theorem execution_mem (M : Algebra Ext) (candidate : Bool) (rows half : Nat)
    (s : State Ext) (positive : 0<half) :
    (execution M candidate rows half s positive).val.mem =
      ((TileShape.allIndices [rows]).foldl
        (fun t i => t.write "out" i.1.val (Cell.mk .bf16 (result M candidate rows half s i))) s).mem := by
  cases candidate <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  all_goals simp only [result,join,lse,sumAt,expAt,maxAt,matrix,load32,target,bop,ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,Function.comp_apply,Bool.false_eq_true,↓reduceIte,id_eq,Nat.add_zero]
  all_goals rfl

theorem output_cell (M : Algebra Ext) (candidate : Bool) (rows half : Nat)
    (s : State Ext) (positive : 0<half) (r : Fin rows) :
    (execution M candidate rows half s positive).val.mem "out" r.val =
      Cell.mk .bf16 (result M candidate rows half s (r,PUnit.unit)) := by
  rw [execution_mem]
  apply State.scatter_readback (shape:=[rows]) "out" (fun i => i.1.val)
    (fun i => Cell.mk .bf16 (result M candidate rows half s i)) s (r,PUnit.unit)
  have equal : (fun i : TileIndex [rows] => i.1.val)=TileShape.linearIndex [rows] := by
    funext i
    simp [TileShape.linearIndex,TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows]

theorem address_bound {rows width : Nat} (r : Fin rows) (col : Nat) (h : col<width) :
    r.val*width+col < rows*width := by
  have next := Nat.mul_le_mul_right width (Nat.succ_le_of_lt r.isLt)
  rw [Nat.succ_mul] at next
  exact (Nat.add_lt_add_left h _).trans_le next

theorem safe (M : Algebra Ext) (candidate : Bool) (rows half : Nat)
    (s : State Ext) (positive : 0<half) (bounds : RegionName → Nat)
    (x : rows*(half+half)≤bounds "x") (t : rows≤bounds "target") (y : rows≤bounds "out")
    (valid : ∀ r : Fin rows, target s r.val<half+half) :
    Safety.traceSafeList M bounds (source candidate rows half).surfaceBody s := by
  have fullPositive : 0<half+half := by omega
  cases candidate <;> simp [source,originalSource,candidateSource,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.dropInsertedIndex,
    TileShape.axisDim,positive,fullPositive]
  all_goals simp only [Safety.safeOp.eq_def,true_and,and_true]
  · exact ⟨fun r j => (address_bound r j.val j.isLt).trans_le x,
      fun r => r.isLt.trans_le t, fun r => (address_bound r _ (valid r)).trans_le x,
      fun r => r.isLt.trans_le y⟩
  · refine ⟨fun r j => (address_bound r j.val j.isLt).trans_le x,
      fun r => r.isLt.trans_le t, fun r => (address_bound r _ (valid r)).trans_le x,?_,?_,
      fun r => r.isLt.trans_le y⟩
    · intro r j
      exact (address_bound r j.val (j.isLt.trans_le (Nat.le_add_right half half))).trans_le x
    · intro r j
      have last := address_bound r (half+j.val) (Nat.add_lt_add_left j.isLt half)
      exact (by simpa only [Nat.add_assoc] using last : r.val*(half+half)+half+j.val<rows*(half+half)).trans_le x

#axiomsClean execution
#axiomsClean execution_mem
#axiomsClean output_cell
#axiomsClean safe
end
end VeriTile.Triton.FP.VocabParallel.Rounded
