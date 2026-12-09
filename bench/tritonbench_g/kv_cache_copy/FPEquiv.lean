import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.kv_cache_copy.Proofs.KernelNativeResults
import bench.tritonbench_g.kv_cache_copy.IO

/-! Public rounded-real FP equivalence for one program of the paged KV-cache copy and
its address-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.KvCacheCopy.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open CopyIO
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The length and block-table cells read by program `(seqPid, headPid)`, its key
and value rows, and the cache blocks it writes, as in the source call. -/
@[reducible] def copyIO (p : Source.Parameters) (seqPid headPid : Nat) : ProgramIO Ext Ext where
  inputs := [⟨.int, [], "lengths"⟩, ⟨.int, [], "table"⟩,
    ⟨.real, [p.dims/p.width, p.width], "key"⟩,
    ⟨.real, [p.dims/p.width, p.width], "value"⟩]
  outputs := [⟨.real, [p.dims/p.width, p.width], "keyCache"⟩,
    ⟨.real, [p.dims/p.width, p.width], "valueCache"⟩]
  buffers := ["lengths", "table", "key", "value", "keyCache", "valueCache"]
  read := by
    intro port vals
    refine Fin.cases (fun _ => seqPid) (fun p1 => ?_) port
    refine Fin.cases (fun _ => tableAddress p seqPid (vals (0 : Fin 4) ())) (fun p2 => ?_) p1
    refine Fin.cases (fun i => inputAddress p seqPid headPid Bool.true i.1.val i.2) (fun p3 => ?_) p2
    have eq : p3 = (0 : Fin 1) := Fin.eq_zero p3
    subst p3
    exact fun i => inputAddress p seqPid headPid Bool.false i.1.val i.2
  inputMask := fun _ _ _ => True
  write := by
    intro port vals
    refine Fin.cases
      (fun i => outputAddress p headPid (vals (0 : Fin 4) ()) (vals (1 : Fin 4) ()) Bool.true i.1.val i.2)
      (fun p1 => ?_) port
    have eq : p1 = (0 : Fin 1) := Fin.eq_zero p1
    subst p1
    exact fun i => outputAddress p headPid (vals (0 : Fin 4) ()) (vals (1 : Fin 4) ()) Bool.false i.1.val i.2
  outputMask := fun _ _ _ => True
  scratchWrite := by intro port; exact Fin.elim0 port
  scratchMask := by intro port; exact Fin.elim0 port
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The cache blocks the program writes are distinct. -/
def Unique (p : Source.Parameters) (seqPid headPid : Nat) (xs : (copyIO p seqPid headPid).Inputs) :
    Prop :=
  CopyIO.OutputUnique p headPid (xs 0 ()) (xs 1 ())

/-- Program `(seqPid, headPid)`. -/
def launch (kernel : ComputeKernel) (seqPid headPid : Nat) : KernelLaunch :=
  ⟨kernel, [{ pids := CopyIO.ids seqPid headPid }]⟩

namespace IO.FP
/-- The sequence length and block-table cells, the key and value rows, and the key
and value cache blocks. -/
def io (p : Source.Parameters) (seqPid headPid : Nat) : ProgramIO Ext Ext :=
  copyIO p seqPid headPid

/-- The existing distinct-destination condition. -/
def admissible (p : Source.Parameters) (seqPid headPid : Nat) (xs : (io p seqPid headPid).Inputs) : Prop :=
  Unique p seqPid headPid xs
end IO.FP

section
variable (p : Source.Parameters) (seqPid headPid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p seqPid headPid) (IO.FP.admissible p seqPid headPid) where
  launches := fun _ => [launch (Source.originalKernel p) seqPid headPid]
  outputPrecision := ((IO.FP.io p seqPid headPid).outputs.map (·.dtype))

/-- The candidate commutes the address summands. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p seqPid headPid) (IO.FP.admissible p seqPid headPid) where
  launches := fun _ => [launch (Source.commutedKernel p) seqPid headPid]
  outputPrecision := ((IO.FP.io p seqPid headPid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p seqPid headPid ≡[R] candidate p seqPid headPid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p seqPid headPid R

end

end
end VeriTile.Bench.Repairs.KvCacheCopy.RoundedFP
