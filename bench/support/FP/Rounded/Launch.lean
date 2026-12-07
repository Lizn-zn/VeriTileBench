import bench.support.FP.Rounded.Pair

/-! Building blocks for stating a rounded-real kernel pair from an existing
task IO: the public windows of a `ProgramIO`, and the launches of one program
or of a one-dimensional grid. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

/-- The memory windows of `io` as the public IO of a rounded-real pair. The
schedule of `io` is dropped: each side of the pair supplies its own launches. -/
def windows {β : Type} (io : ProgramIO Ext β) : ProgramIO Ext Ext :=
  { io.toMemoryIO with
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- Memory windows as the public IO of a rounded-real pair. -/
def ofMemory (m : MemoryIO Ext) : ProgramIO Ext Ext :=
  { m with
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The launch program of an existing invocation; its backend is dropped, since
the backend is fixed by the rounding and plans of each statement. -/
def programOf {β : Type} (job : Invocation β) (arguments : List (RegisterBinding Ext) := []) :
    LaunchProgram :=
  { arguments := arguments, clearRegisters := job.clearRegisters, pids := job.pids,
    setPids := job.setPids, numPids := job.numPids }

/-- The program ids of the program with index `pid` on axis 0. -/
def axis0 (pid : Nat) : Nat → Nat := fun ax => if ax = 0 then pid else 0

/-- A launch of one program with program id `pid` on axis 0. -/
def KernelLaunch.at (kernel : ComputeKernel) (pid : Nat)
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, [{ arguments := arguments, pids := axis0 pid }]⟩

/-- A launch of `count` programs with program ids `0, …, count - 1` on axis 0. -/
def KernelLaunch.grid (kernel : ComputeKernel) (count : Nat)
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, (List.range count).map fun pid => { arguments := arguments, pids := axis0 pid }⟩

/-- One launch of `kernel` whose programs are the jobs of an existing
schedule, with the given scalar arguments; the jobs' own kernels, backends
and arguments are not used. -/
def KernelLaunch.ofJobs {β : Type} (kernel : ComputeKernel) (jobs : List (Invocation β))
    (arguments : List (RegisterBinding Ext) := []) : KernelLaunch :=
  ⟨kernel, jobs.map fun job => programOf job arguments⟩

end
end VeriTile.Bench.RoundedExt
