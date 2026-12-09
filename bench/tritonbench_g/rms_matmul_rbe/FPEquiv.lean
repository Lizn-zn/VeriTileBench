import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Array
import bench.tritonbench_g.rms_matmul_rbe.Proofs.PastedCalls

/-! Public rounded-real FP equivalence for the fused RMSNorm-matmul-rotary Q/K/V program
(and the verbatim three-call Python parent) and the index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RmsMatmulRbeScalarDomain.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The earlier IO's finite read footprint of each source array. -/
def reads (p : Fin 3 → Arguments) (order : List (Nat → Nat)) (fp8 : Bool) :
    Fin (IO.inputs fp8 p).length → List Nat := by
  intro i
  change Fin 9 at i
  exact if h : i.val<3 then IO.xReads (p ⟨i.val,h⟩) order
    else if h : i.val<6 then IO.wReads (p ⟨i.val-3,by omega⟩) order
    else IO.rmsReads (p ⟨i.val-6,by omega⟩) order

/-- Output lane `(launch, lane)` of a phase is written at that launch's output offset. -/
def write (fp8 : Bool) (p : Fin 3 → Arguments) (order : List (Nat → Nat)) :
    (o : Fin (IO.outputs fp8 p order).length) → TileIndex ((IO.outputs fp8 p order)[o]).shape → Nat := by
  intro o j
  change Fin 3 at o
  let lane := IO.outputIndex fp8 p order o j
  exact IO.eventOffset p ⟨lane.1,o,lane.2⟩

/-- Outputs may alias, so a lane is compared only where it is the last writer of its cell. -/
def winner (fp8 : Bool) (p : Fin 3 → Arguments) (order : List (Nat → Nat)) :
    (o : Fin (IO.outputs fp8 p order).length) → TileIndex ((IO.outputs fp8 p order)[o]).shape → Prop := by
  intro o j
  change Fin 3 at o
  let lane := IO.outputIndex fp8 p order o j
  exact IO.Winner p ⟨lane.1,o,lane.2⟩

/-- The selected INT8 weight and RMS arrays hold signed bytes wherever they are read. -/
def byteDomain (p : Fin 3 → Arguments) (order : List (Nat → Nat)) : (fp8 : Bool) →
    ChannelValues Ext (List.ofFn (ArrayIO.input (IO.inputs fp8 p) (reads p order fp8))) → Prop
  | Bool.false, _ => True
  | Bool.true, xs => ∀ phase : Fin 3,
      (∀ j, Float8E5Bits.isInt8 (cast (congrArg (Value Ext)
        (congrArg ArrayIOChannel.dtype (IO.channel_w Bool.true p phase)))
        (ArrayIO.get (IO.inputs Bool.true p) (reads p order Bool.true) xs (IO.wSlot phase) j)) = Bool.true) ∧
      (∀ j, Float8E5Bits.isInt8 (cast (congrArg (Value Ext)
        (congrArg ArrayIOChannel.dtype (IO.channel_rms Bool.true p phase)))
        (ArrayIO.get (IO.inputs Bool.true p) (reads p order Bool.true) xs (IO.rmsSlot phase) j)) = Bool.true)

/-- Each program of `order` as its own launch, in order, with the runtime EPS and THETA. -/
def launches (k : ComputeKernel) (epsilon theta : Ext) (order : List (Nat → Nat)) :
    List KernelLaunch :=
  order.map fun pid => ⟨k, [{
    arguments := [⟨"EPS",.real,[],fun _=>epsilon⟩,⟨"THETA",.real,[],fun _=>theta⟩],
    clearRegisters := Bool.true, pids := pid }]⟩

/-- The fused Q/K/V kernel over its three phases' arrays. -/
def fused (p : Fin 3 → Arguments) (code : List ComputeStmt) : ComputeKernel :=
  .mk ((List.finRange 3).flatMap fun phase=>[(p phase).X,(p phase).W,(p phase).RMS])
    ((List.finRange 3).map fun phase=>(p phase).OUT) code

namespace IO.FP
/-- The nine source arrays (X, weight and RMS weight of each phase) restricted to the earlier
IO's finite read footprints, and the three FP16/E5 outputs, where only the last writer
of each (possibly aliased) cell is compared. -/
def io (fp8 : Bool) (p : Fin 3 → Arguments) (order : List (Nat → Nat)) : ProgramIO Ext Ext :=
  ofArray (IO.inputs fp8 p) (reads p order fp8) (IO.outputs fp8 p order)
    ((List.finRange 3).flatMap fun phase=>[(p phase).X,(p phase).W,(p phase).RMS,(p phase).OUT])
    (write fp8 p order) (winner fp8 p order)

/-- The earlier conditions: signed bytes in the selected INT8 arrays, even widths, and
inputs that no output overwrites. -/
def admissible (fp8 : Bool) (p : Fin 3 → Arguments) (order : List (Nat → Nat)) (xs : (io fp8 p order).Inputs) : Prop :=
  byteDomain p order fp8 xs ∧ (∀ phase, (p phase).N%2=0) ∧
    ∀ writer reader, (p reader).X≠(p writer).OUT ∧ (p reader).W≠(p writer).OUT ∧
      (p reader).RMS≠(p writer).OUT
end IO.FP

section
variable (fp8 : Bool) (p : Fin 3 → Arguments) (c : Pasted.ParentArguments) (epsilon theta : Ext)
  (order : List (Nat → Nat))

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io fp8 p order) (IO.FP.admissible fp8 p order) where
  launches := fun _ => launches (fused p (qkvCode Bool.false fp8 p)) epsilon theta order
  outputPrecision := ((IO.FP.io fp8 p order).outputs.map (·.dtype))

/-- The candidate commutes the output row-index multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io fp8 p order) (IO.FP.admissible fp8 p order) where
  launches := fun _ => launches (fused p (Pair.code fp8 p)) epsilon theta order
  outputPrecision := ((IO.FP.io fp8 p order).outputs.map (·.dtype))

/-- The verbatim three-call Python parent. -/
def originalPasted : RoundedKernelPair.Program (IO.FP.io fp8 c.phase order) (IO.FP.admissible fp8 c.phase order) where
  launches := fun _ => launches (Pasted.pastedQKV Bool.false fp8 c) epsilon theta order
  outputPrecision := ((IO.FP.io fp8 c.phase order).outputs.map (·.dtype))

/-- The parent calling the index-commuted kernel. -/
def candidatePasted : RoundedKernelPair.Program (IO.FP.io fp8 c.phase order) (IO.FP.admissible fp8 c.phase order) where
  launches := fun _ => launches (Pasted.pastedQKV Bool.true fp8 c) epsilon theta order
  outputPrecision := ((IO.FP.io fp8 c.phase order).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original fp8 p epsilon theta order ≡[R] candidate fp8 p epsilon theta order

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem fp8 p epsilon theta order R

def equivalenceProblemPasted (R : Rules) : Prop :=
  originalPasted fp8 c epsilon theta order ≡[R] candidatePasted fp8 c epsilon theta order

abbrev inequivalenceProblemPasted (R : Rules) : Prop := ¬ equivalenceProblemPasted fp8 c epsilon theta order R

end

end
end VeriTile.Bench.Repairs.RmsMatmulRbeScalarDomain.RoundedFP
