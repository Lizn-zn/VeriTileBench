import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.index_select_cat.Proofs.Rewrite
import bench.tritonbench_g.index_select_cat.IO

/-! Public rounded-real FP equivalence for one program of the index-select gather and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.IndexSelectCat.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The signed row indices of program `(rowPid, colPid)` and the source cells they
select, and the destination window, as in the source call. -/
def gatherIO (p : Layout) (rowPid colPid : Nat) : ProgramIO Ext Ext where
  inputs := [⟨.int, [p.BI], p.index⟩, ⟨.real, [p.BI, p.BC], p.source⟩]
  outputs := [⟨.real, [p.BI, p.BC], p.output⟩]
  buffers := [p.index, p.source, p.output]
  read := by
    intro port vals
    refine Fin.cases (fun i => LogicalIO.index p rowPid i.1) (fun tail => ?_) port
    have eq : tail = (0 : Fin 1) := Fin.eq_zero tail
    subst tail
    exact LogicalIO.read p colPid (fun i => vals (0 : Fin 2) (i, ()))
  inputMask := by
    intro port vals
    refine Fin.cases (fun i => LogicalIO.index p rowPid i.1 < p.rows) (fun tail => ?_) port
    have eq : tail = (0 : Fin 1) := Fin.eq_zero tail
    subst tail
    exact LogicalIO.Active p rowPid colPid
  write := by
    intro port _
    have eq : port = (0 : Fin 1) := Fin.eq_zero port
    subst port
    exact LogicalIO.write p rowPid colPid
  outputMask := by
    intro port _
    have eq : port = (0 : Fin 1) := Fin.eq_zero port
    subst port
    exact LogicalIO.Active p rowPid colPid
  scratchWrite := by intro port; exact Fin.elim0 port
  scratchMask := by intro port; exact Fin.elim0 port
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- Program `(rowPid, colPid)`. -/
def launch (kernel : ComputeKernel) (rowPid colPid : Nat) : KernelLaunch :=
  ⟨kernel, [{ pids := fun ax => if ax = 0 then rowPid else if ax = 1 then colPid else 0 }]⟩

namespace IO.FP
/-- The row indices and the source cells they select, and the output window. -/
def io (p : Layout) (rowPid colPid : Nat) : ProgramIO Ext Ext :=
  gatherIO p rowPid colPid

/-- The existing distinct-destination condition. -/
def admissible (p : Layout) (rowPid colPid : Nat) (_xs : (io p rowPid colPid).Inputs) : Prop :=
  LogicalIO.Unique p rowPid colPid
end IO.FP

section
variable (p : Layout) (rowPid colPid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p rowPid colPid) (IO.FP.admissible p rowPid colPid) where
  launches := fun _ => [launch (index_select_cat_fwd_kernel_repairedKernel p) rowPid colPid]
  outputPrecision := ((IO.FP.io p rowPid colPid).outputs.map (·.dtype))

/-- The candidate commutes the integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p rowPid colPid) (IO.FP.admissible p rowPid colPid) where
  launches := fun _ => [launch (index_select_cat_fwd_kernel_index_commutedKernel p) rowPid colPid]
  outputPrecision := ((IO.FP.io p rowPid colPid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p rowPid colPid ≡[R] candidate p rowPid colPid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p rowPid colPid R

end

end
end VeriTile.Bench.Repairs.IndexSelectCat.RoundedFP
