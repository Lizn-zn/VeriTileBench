import bench.tritonbench_g.uniform_sampling.FPEquiv
import bench.tritonbench_g.uniform_sampling.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.UniformSampling.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.UniformSampling
open scoped VeriTile.Spec
noncomputable section

specification equivalence (y : RegionName) (N : Nat) (seed offset : Int) (lower upper : Float32Bits)
    (B : Nat) (hB : Random.ArangeSizeDomain B) (pid : Nat) (R : Rules) :
    original y N seed offset lower upper B hB pid ≡[R] candidate y N seed offset lower upper B hB pid := by
  apply RoundedKernelPair.of_one_program_on R.assumptions (original y N seed offset lower upper B hB pid) (candidate y N seed offset lower upper B hB pid) rfl rfl rfl
    (fun M => ∃ fused, M.fma .fp32 = some fused)
  · intro r plans
    exact ⟨_, rfl⟩
  · intro A good allowed vals dom bounds hb initial cells
    obtain ⟨fused, primitive⟩ := good
    have inputs : (KernelPublic.io A y N seed offset lower upper B hB pid).InputBinding vals initial :=
      ProgramIO.InputCells.toInputBinding cells
    obtain ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩ :=
      KernelPublic.equivalent A fused primitive y N seed offset lower upper B hB pid dom.1.2.2.2.1
        vals trivial bounds hb initial inputs
    exact ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩

theorem legal_inputs (y : RegionName) (N : Nat) (seed offset : Int) (lower upper : Float32Bits)
    (B : Nat) (hB : Random.ArangeSizeDomain B) (pid : Nat)
    (hn : 0 < N) (hb : B = 512 ∨ B = 1024) (hp : pid < SourceDomain.grid N B)
    (hs : Random.IntegerType.i64.inRange seed = Bool.true)
    (ho : Random.IntegerType.i64.inRange offset = Bool.true) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io y N seed offset lower upper B hB pid).Inputs,
      IO.FP.admissible y N seed offset lower upper B hB pid vals ∧
        StandardInputs (IO.FP.io y N seed offset lower upper B hB pid) vals ∧
      ∃ bounds s, (IO.FP.io y N seed offset lower upper B hB pid).InBounds bounds vals ∧
        (IO.FP.io y N seed offset lower upper B hB pid).InputCells vals s := by
  classical
  let vals : (IO.FP.io y N seed offset lower upper B hB pid).Inputs := fun i => i.elim0
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r = y then N else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, ⟨hn,hb,hp,hs,ho⟩, ?_, bounds, s, ?_, ?_⟩
  · intro i; exact i.elim0
  · refine ⟨?_, fun i => i.elim0, ?_, fun k => k.elim0⟩
    · intro r hr
      have hne : r ≠ y := by intro e; apply hr; simpa [IO.FP.io, windows, KernelPublic.io, e]
      exact if_neg hne
    · intro o j active
      change Fin 1 at o
      fin_cases o
      change KernelOffsets.output pid B j.1.val j.2.1.val < N at active
      change KernelOffsets.output pid B j.1.val j.2.1.val < bounds y
      simpa [bounds] using active
  · intro i; exact i.elim0

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.UniformSampling.RoundedFP
