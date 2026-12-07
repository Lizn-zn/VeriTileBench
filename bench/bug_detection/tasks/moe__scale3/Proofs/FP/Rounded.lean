import bench.support.FP.Lemmas.MoEPacked.NExecution
import bench.bug_detection.tasks.moe__scale3.Proofs.FP.SourceBinding
import bench.bug_detection.tasks.moe__scale3.FPEquiv
import bench.support.FP.Lemmas.BaddbmmMask.ScheduleBinding
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.support.FP.Lemmas.MoETopKRenorm.RoundedWords

/-! `moe__scale3` is inequivalent under the rule table. The counterexample runs in
the backend that keeps fp32 arithmetic exact and rounds every other value to
nearest, so the difference is one of precision alone.

The router is zero, so every score is `1/2` and each token selects experts 0 to
5 with the same weight; stored in fp32 and reloaded it is `w = 15804137/2^25`.
Only expert 0 has nonzero weights: gate and up are `1` on the first hidden
unit, so its bf16 activation in column 0 is `187/256`, and its down weight is
`179/128`.
* The original projects first and scales the bf16 result:
  `round16(187/256 · 179/128) = 131/128`, then `round16(131/128 · w) = 247/512`.
* The candidate scales the activation first and then projects:
  `round16(187/256 · w) = 11/32`, then `round16(11/32 · 179/128) = 123/256`.
The two kernels store different values in `out[0]`. -/
namespace VeriTile.Bench.BugDetection.moe__scale3.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoEPacked
open VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 zero16 one16 xWord singleWord)
open VeriTile.Triton.FP.BaddbmmMask (bind_source_trace)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 21000000

abbrev interface := IO.FP.io Ext

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : interface.Inputs :=
  Fin.cases (fun j=>value16 (xWord j.1.val)) (Fin.cases (fun _=>value16 zero16)
    (Fin.cases (fun j=>value16 (singleWord tiny16 j.1.val)) (Fin.cases (fun j=>value16 (singleWord big16 j.1.val))
    (Fin.cases (fun j=>value16 (singleWord downWord j.1.val)) (Fin.cases (fun _=>value16 zero16)
    (Fin.cases (fun _=>value16 zero16) (Fin.cases (fun _=>value16 zero16) (fun i=>Fin.elim0 i))))))))

def witnessState : State Ext where
  mem := fun r i=>
    if r="x" then Cell.mk .bf16 (value16 (xWord i))
    else if r="gate" then Cell.mk .bf16 (value16 (singleWord tiny16 i))
    else if r="up" then Cell.mk .bf16 (value16 (singleWord big16 i))
    else if r="down" then Cell.mk .bf16 (value16 (singleWord downWord i))
    else Cell.mk .bf16 (value16 zero16)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem witness_sample : SampleMemory witnessState.mem := by
  constructor <;> intro i <;> rfl

def capacity (r : RegionName) : Nat :=
  if r="x" ∨ r="out" then 32768
  else if r="router" then 262144
  else if r="gate" ∨ r="up" ∨ r="down" then 167772160
  else if r="shared_gate" ∨ r="shared_up" ∨ r="shared_down" then 1048576
  else if r="route_index" ∨ r="route_score" ∨ r="route_prob" then 96
  else if r="packed_token" ∨ r="packed_weight" then 16
  else 0

def bounds (r : RegionName) : Nat := if r ∈ interface.buffers then capacity r else 0

theorem fit : Fits 16 bounds := by
  constructor <;> decide +kernel

private theorem inputFits (port : Fin interface.inputs.length) :
    TileShape.product interface.inputs[port].shape ≤ bounds interface.inputs[port].buf := by
  fin_cases port <;> decide +kernel
private theorem outputFits (port : Fin interface.outputs.length) :
    TileShape.product interface.outputs[port].shape ≤ bounds interface.outputs[port].buf := by
  fin_cases port <;> decide +kernel
private theorem scratchFits (port : Fin interface.scratch.length) :
    TileShape.product interface.scratch[port].shape ≤ bounds interface.scratch[port].buf := by
  fin_cases port <;> decide +kernel

theorem bounded : interface.InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds,if_neg outside]
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (inputFits i)
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (outputFits i)
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (scratchFits i)

theorem witness_typed : interface.InputCells vals witnessState := by
  intro port j _
  fin_cases port
  · change witnessState.mem "x" (TileShape.linearIndex [16*2048] j) = Cell.mk .bf16 (value16 (xWord j.1.val))
    rw [show TileShape.linearIndex [16*2048] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]; rfl
  · change witnessState.mem "router" (TileShape.linearIndex [128*2048] j) = Cell.mk .bf16 (value16 zero16)
    rfl
  · change witnessState.mem "gate" (TileShape.linearIndex [128*640*2048] j) =
      Cell.mk .bf16 (value16 (singleWord tiny16 j.1.val))
    rw [show TileShape.linearIndex [128*640*2048] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]; rfl
  · change witnessState.mem "up" (TileShape.linearIndex [128*640*2048] j) =
      Cell.mk .bf16 (value16 (singleWord big16 j.1.val))
    rw [show TileShape.linearIndex [128*640*2048] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]; rfl
  · change witnessState.mem "down" (TileShape.linearIndex [128*2048*640] j) =
      Cell.mk .bf16 (value16 (singleWord downWord j.1.val))
    rw [show TileShape.linearIndex [128*2048*640] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]; rfl
  · change witnessState.mem "shared_gate" (TileShape.linearIndex [512*2048] j) = Cell.mk .bf16 (value16 zero16)
    rfl
  · change witnessState.mem "shared_up" (TileShape.linearIndex [512*2048] j) = Cell.mk .bf16 (value16 zero16)
    rfl
  · change witnessState.mem "shared_down" (TileShape.linearIndex [2048*512] j) = Cell.mk .bf16 (value16 zero16)
    rfl

alias bounded_zero := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_zero
alias bounded_one := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_one
alias bounded_down := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_down

alias bounded_x := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_x_onN

alias bounded_single := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_single_onN

theorem standard_inputs : StandardInputs interface vals := by
  intro i j _
  fin_cases i
  · exact bounded_x _
  · exact bounded_zero
  · exact bounded_single _ bounded_one _
  · exact bounded_single _ bounded_one _
  · exact bounded_single _ bounded_down _
  · exact bounded_zero
  · exact bounded_zero
  · exact bounded_zero

theorem runs (packed : Bool) (kernel : ComputeKernel) (source : kernel.surfaceBody = splitCode packed 16) :
    ∃ t, ScheduleSafe bounds [{kernel:=kernel,backend:=back,pids:=fun _=>0}] witnessState ∧
      runSchedule [{kernel:=kernel,backend:=back,pids:=fun _=>0}] witnessState=some t ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (resultWord packed)) := by
  obtain ⟨t,ran,value⟩ := full_trace back packed 16 (by decide) bounds fit witnessState witness_sample
  have h := bind_source_trace kernel back bounds witnessState t _ source rfl ran
  exact ⟨t,h.1,h.2,value⟩

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (value16 (resultWord Bool.false)))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (value16 (resultWord Bool.true))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read, resultWord, Bool.false_eq_true, if_false, if_true] at values
  exact results_differ values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨left, safeLeft, runLeft, cellLeft⟩ := runs Bool.false Kernels.original FPSource.original_source
  obtain ⟨right, safeRight, runRight, cellRight⟩ := runs Bool.true Kernels.candidate FPSource.candidate_source
  exact ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, witnessState, left, right,
    bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft cellRight⟩

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.moe__scale3.Rounded
