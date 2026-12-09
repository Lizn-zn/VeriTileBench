import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.Rounded.Single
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
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.BF16AttentionSoftmax.Ported
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.BF16AttentionSoftmax
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.FiniteMaskAttention
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 3000000

def observationRow (n : Nat) : Fin (n+2) := ⟨1,by omega⟩
def firstLane : Fin 128 := 0

theorem first_head_lane (rest : Bundle) (candidate : Bool) (n : Nat)
    (positive : 0<n+2) (initial : State Ext) (ready : Ready rest (n+2) 128 initial) :
    (runBody rest candidate 16 (n+2) 128 0 positive initial ready).val.mem "out" 2048 =
      Cell.mk .bf16 (resultValues rest candidate initial.mem (n+2) 128 0
        (observationRow n,firstLane,PUnit.unit)) := by
  rw [body_memory]
  have read := State.scatter_readback "out" (OnExt.headOffset 16 128 0)
    (fun i=>Cell.mk .bf16 (resultValues rest candidate initial.mem (n+2) 128 0 i)) initial
    (observationRow n,firstLane,PUnit.unit)
    (OnExt.headOffset_injective 16 (n+2) 128 0 (by decide) (by decide))
  exact read

theorem avoid_observation (n head : Nat) (active : 0<head) (bound : head<16) (i : TileIndex [n+2,128]) :
    OnExt.headOffset 16 128 head i≠2048 := by
  intro equal
  simp only [OnExt.headOffset] at equal
  have column := i.2.1.isLt
  omega

theorem later_preserve (rest : Bundle) (candidate : Bool) (n start count : Nat)
    (positive : 0<n+2) (later : 0<start) (limit : start+count≤16)
    (initial : State Ext) (ready : Ready rest (n+2) 128 initial) :
    (loop rest candidate 16 (n+2) 128 start count positive initial ready).val.mem "out" 2048 =
      initial.mem "out" 2048 := by
  inline_lets =>
    induction count generalizing start initial with
    | zero => rfl
    | succ count ih =>
      let next := runBody rest candidate 16 (n+2) 128 start positive initial ready
      let nextReady := body_ready rest candidate 16 (n+2) 128 start positive initial ready
      change (loop rest candidate 16 (n+2) 128 (start+1) count positive next.val nextReady).val.mem "out" 2048 = _
      refine (ih (start+1) (by omega) (by omega) next.val nextReady).trans ?_
      have frame : next.val.mem "out" 2048=initial.mem "out" 2048 := by
        dsimp only [next]
        rw [body_memory]
        apply State.scatter_frame
        right
        intro i member
        exact Ne.symm (avoid_observation n start later (by omega) i)
      exact frame

theorem read_lane (rest : Bundle) (candidate : Bool) (n : Nat)
    (positive : 0<n+2) (initial : State Ext) :
    (execution rest candidate 16 (n+2) 128 positive initial).val.mem "out" 2048 =
      Cell.mk .bf16 (resultValues rest candidate initial.mem (n+2) 128 0 (observationRow n,firstLane,PUnit.unit)) := by
  inline_lets =>
    let started := setup rest (n+2) 128 initial
    let ready := setup_ready rest (n+2) 128 initial
    let next := runBody rest candidate 16 (n+2) 128 0 positive started.val ready
    let nextReady := body_ready rest candidate 16 (n+2) 128 0 positive started.val ready
    change (loop rest candidate 16 (n+2) 128 1 15 positive next.val nextReady).val.mem "out" 2048 = _
    exact (later_preserve rest candidate n 1 15 positive (by decide) (by decide) next.val nextReady).trans
      (first_head_lane rest candidate n positive started.val ready)

#axiomsClean first_head_lane
#axiomsClean later_preserve
#axiomsClean read_lane
end
end VeriTile.Triton.FP.BF16AttentionSoftmax.Ported

