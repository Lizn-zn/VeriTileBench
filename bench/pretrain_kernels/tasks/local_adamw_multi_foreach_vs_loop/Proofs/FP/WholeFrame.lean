import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalTraceFrames
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateTraceFrames
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Config
import bench.support.FP.KernelReplay
import bench.support.FP.PortTable
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 7500000

private def oldSlot (i : Fin 289) : Fin IO.core.nScr := ⟨i.val, by
  change i.val < 578
  have := i.isLt
  omega⟩

private def newSlot (i : Fin 289) : Fin IO.core.nScr := ⟨289 + i.val, by
  change 289 + i.val < 578
  have := i.isLt
  omega⟩

private theorem original_layout :
    ∀ i : Fin 289, (IO.core.sbuf (oldSlot i), IO.core.sarity (oldSlot i)) =
      (originalDest (Fin.castSucc i), originalSize (Fin.castSucc i)) := by
  kernel_decide

private theorem candidate_layout :
    ∀ i : Fin 289, (IO.core.sbuf (newSlot i), IO.core.sarity (newSlot i)) =
      (candidateDest (Fin.castSucc i), candidateSize (Fin.castSucc i)) := by
  kernel_decide

private theorem outside_channel {shape : TileShape} {size off : Nat} (q r : RegionName)
    (shapeEq : shape = [size])
    (avoid : ∀ j : TileIndex shape, q ≠ r ∨ off ≠ TileShape.linearIndex shape j) :
    q ≠ r ∨ size ≤ off := by
  subst shape
  apply outside_of_lanes (n := size) q r off
  intro i
  simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using
    avoid (i,PUnit.unit)

private theorem scratch_outside {α : Type} (vals : (io α).Inputs) (q : RegionName) (off : Nat)
    (outside : (io α).Outside vals q off) (slot : Fin IO.core.nScr) :
    q ≠ IO.core.sbuf slot ∨ IO.core.sarity slot ≤ off := by
  inline_lets =>
    let entry := fun k : Fin IO.core.nScr =>
      (⟨IO.FP.scratchStorage k, [IO.core.sarity k], IO.core.sbuf k⟩ : IOChannel)
    let i : Fin (io α).scratch.length :=
      ⟨slot.val, by
        change slot.val < (List.ofFn entry).length
        simpa only [List.length_ofFn] using slot.isLt⟩
    have description : (io α).scratch[i] = entry slot := by
      change (List.ofFn entry)[i.val]'i.isLt = entry slot
      exact List.getElem_ofFn i.isLt
    have buffer : (io α).scratch[i].buf = IO.core.sbuf slot := congrArg IOChannel.buf description
    have shape : (io α).scratch[i].shape = [IO.core.sarity slot] := congrArg IOChannel.shape description
    apply outside_channel q (IO.core.sbuf slot) shape
    intro j
    have raw := outside.2 i j trivial
    change q ≠ (io α).scratch[i].buf ∨ off ≠ TileShape.linearIndex ((io α).scratch[i]).shape j at raw
    simpa only [buffer] using raw

private theorem output_outside {α : Type} (vals : (io α).Inputs) (q : RegionName) (off : Nat)
    (outside : (io α).Outside vals q off) : q ≠ "out" ∨ 16384 ≤ off := by
  apply outside_of_lanes (n := 16384) q "out" off
  intro i
  have raw : q ≠ "out" ∨ off ≠ TileShape.linearIndex [16384] (i,PUnit.unit) :=
    outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
  simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using raw

theorem original_io_outside {α : Type} (vals : (io α).Inputs) (q : RegionName) (offset : Nat)
    (outside : (io α).Outside vals q offset) (j : Fin 290) :
    q ≠ originalDest j ∨ originalSize j ≤ offset := by
  by_cases inside : j.val < 289
  · let i : Fin 289 := ⟨j.val,inside⟩
    have same : Fin.castSucc i = j := Fin.ext rfl
    have layout := original_layout i
    rw [same] at layout
    have region : IO.core.sbuf (oldSlot i) = originalDest j := congrArg Prod.fst layout
    have size : IO.core.sarity (oldSlot i) = originalSize j := congrArg Prod.snd layout
    rw [← region, ← size]
    exact scratch_outside vals q offset outside (oldSlot i)
  · have last : j = (289 : Fin 290) := Fin.ext (by have := j.isLt; omega)
    subst j
    exact output_outside vals q offset outside

theorem candidate_io_outside {α : Type} (vals : (io α).Inputs) (q : RegionName) (offset : Nat)
    (outside : (io α).Outside vals q offset) (j : Fin 290) :
    q ≠ candidateDest j ∨ candidateSize j ≤ offset := by
  by_cases inside : j.val < 289
  · let i : Fin 289 := ⟨j.val,inside⟩
    have same : Fin.castSucc i = j := Fin.ext rfl
    have layout := candidate_layout i
    rw [same] at layout
    have region : IO.core.sbuf (newSlot i) = candidateDest j := congrArg Prod.fst layout
    have size : IO.core.sarity (newSlot i) = candidateSize j := congrArg Prod.snd layout
    rw [← region, ← size]
    exact scratch_outside vals q offset outside (newSlot i)
  · have last : j = (289 : Fin 290) := Fin.ext (by have := j.isLt; omega)
    subst j
    exact output_outside vals q offset outside

theorem original_trace_frame {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : OriginalTrace M initial) (vals : (io α).Inputs) (q : RegionName) (offset : Nat)
    (outside : (io α).Outside vals q offset) :
    (t.states 290).mem q offset = initial.mem q offset := by
  rw [Intervals.exterior_before t.states originalDest originalSize (original_step_frame M initial t)
    q offset (original_io_outside vals q offset outside) 290 (Nat.le_refl _),t.zero]

theorem candidate_trace_frame {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : CandidateTrace M initial) (vals : (io α).Inputs) (q : RegionName) (offset : Nat)
    (outside : (io α).Outside vals q offset) :
    (t.states 290).mem q offset = initial.mem q offset := by
  rw [Intervals.exterior_before t.states candidateDest candidateSize (candidate_step_frame M initial t)
    q offset (candidate_io_outside vals q offset outside) 290 (Nat.le_refl _),t.zero]

#axiomsClean original_layout
#axiomsClean candidate_layout
#axiomsClean scratch_outside
#axiomsClean original_io_outside
#axiomsClean candidate_io_outside
#axiomsClean original_trace_frame
#axiomsClean candidate_trace_frame

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
