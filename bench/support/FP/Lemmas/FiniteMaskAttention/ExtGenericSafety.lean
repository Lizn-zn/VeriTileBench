import bench.support.FP.DenseTile
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.FiniteMaskAttention.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
theorem block_bound {heads seq : Nat} (head : Nat) (h : head<heads)
    (i : Fin seq) (j : Fin 128) : (head*seq+i.val)*128+j.val<heads*seq*128 := by
  have next := Nat.mul_le_mul_right seq (Nat.succ_le_of_lt h)
  rw [Nat.succ_mul] at next
  have inside : head*seq+i.val<heads*seq := (Nat.add_lt_add_left i.isLt _).trans_le next
  have after := Nat.mul_le_mul_right 128 (Nat.succ_le_of_lt inside)
  rw [Nat.succ_mul] at after
  exact (Nat.add_lt_add_left j.isLt _).trans_le after

theorem out_bound {seq : Nat} (head : Nat) (h : head<16) (i : Fin seq) (j : Fin 128) :
    (i.val*16+head)*128+j.val<seq*16*128 :=
  block_bound i.val i.isLt (⟨head,h⟩ : Fin 16) j

theorem original_body_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (seq head : Nat) (positive : 0<seq) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k") (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported seq 128 initial) :
    Safety.traceSafeList rest bounds (body Bool.false 16 seq 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  unfold DotSupport at supported
  simp [body,originalBody,originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,
    ready.r,ready.j,ready.h,ready.scale,TileShape.axisDim,positive,integralFloorDiv,integralMod,Nat.div_one]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j
    exact (block_bound head headBound i j).trans_le hq
  · intro i j
    exact (block_bound (head/2) (by omega : head/2<8) j i).trans_le hk
  · intro i j
    exact (block_bound (head/2) (by omega : head/2<8) i j).trans_le hv
  · intro i j
    exact (out_bound head headBound i j).trans_le ho
#axiomsClean original_body_safe
theorem candidate_body_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (seq head : Nat) (positive : 0<seq) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k") (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported seq 128 initial) :
    Safety.traceSafeList rest bounds (body Bool.true 16 seq 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  unfold DotSupport at supported
  simp [body,candidateBody,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,
    ready.r,ready.j,ready.h,ready.scale,TileShape.axisDim,positive,integralFloorDiv,integralMod,Nat.div_one]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j
    exact (block_bound head headBound i j).trans_le hq
  · intro i j
    exact (block_bound (head/2) (by omega : head/2<8) j i).trans_le hk
  · intro i j
    exact (block_bound (head/2) (by omega : head/2<8) i j).trans_le hv
  · intro i j
    exact (out_bound head headBound i j).trans_le ho
#axiomsClean candidate_body_safe
end
end VeriTile.Triton.FP.FiniteMaskAttention.OnExt

