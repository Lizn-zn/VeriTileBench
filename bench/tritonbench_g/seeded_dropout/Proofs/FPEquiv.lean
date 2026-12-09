import bench.tritonbench_g.seeded_dropout.FPEquiv
import bench.tritonbench_g.seeded_dropout.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.SeededDropout.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

specification equivalence (k : SeedKind) (X O : RegionName) (n : Nat) (p : ℝ)
    (seed : SeedCarrier k) (pid : Nat) (R : Rules) :
    original k X O n p seed pid ≡[R] candidate k X O n p seed pid := by
  apply RoundedKernelPair.of_one_program_on R.assumptions (original k X O n p seed pid) (candidate k X O n p seed pid) rfl rfl rfl
    (fun M => ∃ lt, M.compareLt none .real = some lt)
  · intro r plans
    exact ⟨Ext.lt, rfl⟩
  · intro A good allowed vals dom bounds hb initial cells
    obtain ⟨lt,comparison⟩ := good
    have inputs : (KernelPublic.io A k X O n p seed pid).InputBinding vals initial :=
      ProgramIO.InputCells.toInputBinding cells
    obtain ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩ :=
      KernelPublic.equivalent A lt comparison k X O n p seed pid dom.1.1 dom.1.2.1 dom.1.2.2
        vals trivial bounds hb initial inputs
    exact ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩

theorem legal_inputs (k : SeedKind) (X O : RegionName) (n : Nat) (p : ℝ)
    (seed : SeedCarrier k) (pid : Nat) (hn : n < 2^31) (hp : pid < gridCount n)
    (hs : SeedABI k seed) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io k X O n p seed pid).Inputs,
      IO.FP.admissible k X O n p seed pid vals ∧ StandardInputs (IO.FP.io k X O n p seed pid) vals ∧
      ∃ bounds s, (IO.FP.io k X O n p seed pid).InBounds bounds vals ∧
        (IO.FP.io k X O n p seed pid).InputCells vals s := by
  classical
  let vals : (IO.FP.io k X O n p seed pid).Inputs :=
    fun i _ => defaultValue (IO.FP.io k X O n p seed pid).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io k X O n p seed pid).buffers then n else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, ⟨hn,hp,hs⟩, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j active
      change Fin 1 at i
      fin_cases i
      change pid*1024+j.1.val<n at active
      change pid*1024+j.1.val < bounds X
      simpa [bounds, IO.FP.io, windows, KernelPublic.io] using active
    · intro o j active
      change Fin 1 at o
      fin_cases o
      change pid*1024+j.1.val<n at active
      change pid*1024+j.1.val < bounds O
      simpa [bounds, IO.FP.io, windows, KernelPublic.io] using active
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.SeededDropout.RoundedFP
