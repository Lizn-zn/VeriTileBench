import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.chunk_cumsum_kernel.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for one program of the chunked global cumsum
kernel and its sum-left candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkCumsumKernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The FP32 input row of program `pid` and its output row. -/
def io (input output : RegionName) (T : Nat) (pid : Nat) : ProgramIO Ext Ext :=
  { inputs := [⟨.fp32, [T], input⟩]
    outputs := [⟨.fp32, [T], output⟩]
    scratch := []
    buffers := [input, output]
    read := fun i => Fin.cases (fun _ j => pid * T + j.1.val) (fun z => Fin.elim0 z) i
    inputMask := fun _ _ _ => True
    write := fun o => Fin.cases (fun _ j => pid * T + j.1.val) (fun z => Fin.elim0 z) o
    outputMask := fun _ _ _ => True
    scratchWrite := fun z => Fin.elim0 z
    scratchMask := fun z => Fin.elim0 z
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- No condition on the inputs. -/
def admissible (input output : RegionName) (T : Nat) (pid : Nat) (_xs : (io input output T pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (input output : RegionName) (T : Nat) (cfg : Config) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io input output T pid) (IO.FP.admissible input output T pid) where
  launches := fun _ => [.at (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T cfg.block) pid]
  outputPrecision := ((IO.FP.io input output T pid).outputs.map (·.dtype))

/-- The candidate adds the chunk sum on the left of the carry. -/
def candidate : RoundedKernelPair.Program (IO.FP.io input output T pid) (IO.FP.admissible input output T pid) where
  launches := fun _ => [.at (chunk_global_cumsum_scalar_kernel_sum_leftKernel .fp32 .fp32 input output T cfg.block) pid]
  outputPrecision := ((IO.FP.io input output T pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original input output T cfg pid ≡[R] candidate input output T cfg pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem input output T cfg pid R

end

end
end VeriTile.Bench.Repairs.ChunkCumsumKernel.RoundedFP
