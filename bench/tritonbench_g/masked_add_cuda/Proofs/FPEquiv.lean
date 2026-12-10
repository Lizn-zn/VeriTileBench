import bench.tritonbench_g.masked_add_cuda.Proofs.RoundedExecution
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.MaskedAddCuda.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.MaskedAddCuda
open VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs (offset)
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def prog (pid : Nat) : LaunchProgram := {pids:=axis0 pid}
def Good (M : Algebra Ext) : Prop := ∀ p d x y,M.binary p d .add x y=M.binary p d .add y x

theorem rounded_good (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) := by
  intro p d x y
  change r.apply _ p d (x.add y)=r.apply _ p d (y.add x)
  congr 1
  cases x <;> cases y <;> simp [Ext.add,add_comm]

theorem agree (M : Algebra Ext) (good : Good M) (storage : MaskStorage) (n : Nat) (alpha : ℝ) (pid : Nat)
    (allowed : (IO.FP.io storage n alpha pid).Inputs→Prop) :
    ProgramIO.Implementation.Equivalent
      ({schedule:=fun _=>[(prog pid).on (masked_add_kernel storage "grad" "data" "mask" n alpha) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io storage n alpha pid) (fun v=>IO.FP.admissible storage n alpha pid v∧allowed v) .exactCells)
      ({schedule:=fun _=>[(prog pid).on (commuted_masked_addKernel storage "grad" "data" "mask" n alpha) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io storage n alpha pid) (fun v=>IO.FP.admissible storage n alpha pid v∧allowed v) .exactCells) := by
  intro vals dom b hb s cells
  have hg (j : Fin blockSize) (act : pid*blockSize+j.val<n) : pid*blockSize+j.val<b "grad" :=
    hb.2.1 (0:Fin 3) (0,j,()) act
  have hd (j : Fin blockSize) (act : pid*blockSize+j.val<n) : pid*blockSize+j.val<b "data" :=
    hb.2.1 (1:Fin 3) (0,j,()) act
  have hm (j : Fin blockSize) (act : pid*blockSize+j.val<n) : pid*blockSize+j.val<b "mask" :=
    hb.2.1 (2:Fin 3) (0,j,()) act
  let i := ((prog pid).on (masked_add_kernel storage "grad" "data" "mask" n alpha) M).initial s
  have hp : i.pids 0=pid := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters,axis0]
  let a := MaskedAddCuda.execution M storage (fields n) alpha i
  let z := Variant.execution M storage (fields n) alpha i
  have ma := MaskedAddCuda.execution_memory M storage (fields n) alpha i
  have mz := candidate_memory M good storage n alpha i
  have ran : FP.Structural.exec M (masked_add_kernel storage "grad" "data" "mask" n alpha) i=some a.val := by
    cases storage <;> exact a.property
  have rz : FP.Structural.exec M (commuted_masked_addKernel storage "grad" "data" "mask" n alpha) i=some z.val := z.property
  have safe (cand : Bool) := local_safe M cand storage n alpha i b
    (fun j hj => by rw [hp] at hj ⊢; exact ⟨by simpa [Nat.add_comm] using hm j (by omega),by simpa [Nat.add_comm] using hg j (by omega),by simpa [Nat.add_comm] using hd j (by omega)⟩)
    (fun j hj _ =>by rw [hp] at hj ⊢;exact hg j hj)
  refine ⟨⟨safe Bool.false,fun _ _=>trivial⟩,⟨safe Bool.true,fun _ _=>trivial⟩,a.val,z.val,?_,?_,?_,?_,?_⟩
  · change ((FP.Structural.exec M (masked_add_kernel storage "grad" "data" "mask" n alpha) i).bind fun t=>some t)=some a.val
    rw [ran];rfl
  · change ((FP.Structural.exec M (commuted_masked_addKernel storage "grad" "data" "mask" n alpha) i).bind fun t=>some t)=some z.val
    rw [rz];rfl
  · intro o j act
    have e : a.val.mem=z.val.mem := ma.trans mz.symm
    simp only [e];rfl
  all_goals
    intro rg off outside
    have h : rg≠"grad" ∨ ∀ j : TileIndex [blockSize],active (fields n) i j → off≠offset (fields n) i j := by
      by_cases nr : rg="grad"
      · right
        intro j hj
        change offset (fields n) i j < n ∧ (i.mem "mask" (offset (fields n) i j)).read .int=0 at hj
        have addr : offset (fields n) i j=pid*blockSize+j.1.val := by simp [offset,fields,parameters,hp]
        rw [addr] at hj ⊢
        have hc := cells (2:Fin 3) (0,j.1,()) hj.1
        change s.mem "mask" (pid*blockSize+j.1.val)=Cell.mk .int (vals (2:Fin 3) (0,j.1,())) at hc
        have hz : vals (2:Fin 3) (0,j.1,())=(0 : Int) := by
          have hh : (s.mem "mask" (pid*blockSize+j.1.val)).read .int=0 := hj.2
          rw [hc] at hh
          exact hh
        have ho : rg≠"grad" ∨ off≠pid*blockSize+j.1.val := outside.1 (0:Fin 1) (0,j.1,()) ⟨hj.1,hz⟩
        exact ho.resolve_left (fun ne=>ne nr)
      · exact Or.inl nr
    change _ = s.mem rg off
    first | rw [show a.val.mem=_ from ma] | rw [show z.val.mem=_ from mz]
    exact (expected_frame M (fields n) alpha i rg off h).trans rfl

specification equivalence (storage : MaskStorage) (n : Nat) (alpha : ℝ) (pid : Nat) (R : Rules) :
    original storage n alpha pid ≡[R] candidate storage n alpha pid := by
  exact RoundedKernelPair.of_one_program_on R.assumptions _ _ rfl (gp:=prog pid) (gq:=prog pid) rfl rfl Good rounded_good
    (fun M good allowed=>agree M good storage n alpha pid allowed)

theorem legal_inputs (storage : MaskStorage) (n : Nat) (alpha : ℝ) (pid : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io storage n alpha pid).Inputs,
      IO.FP.admissible storage n alpha pid vals ∧ StandardInputs (IO.FP.io storage n alpha pid) vals ∧
      ∃ b s,(IO.FP.io storage n alpha pid).InBounds b vals ∧ (IO.FP.io storage n alpha pid).InputCells vals s := by
  let io := IO.FP.io storage n alpha pid
  let vals : io.Inputs := fun k _=>defaultValue io.inputs[k].dtype
  let s : State Ext :=
    { mem:=fun r _=>if r="mask" then Cell.mk .int 0 else Cell.mk .fp32 (.fin 0)
      regs:=fun _ _ _=>none
      pids:=fun _=>0
      numPids:=fun _=>1
      undef:=fun d _ _=>defaultValue d }
  let b (r : RegionName) := if r∈io.buffers then n else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 3 at k;fin_cases k
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k
      all_goals change Fin 1 × Fin blockSize × PUnit at j
      all_goals change pid*blockSize+j.2.1.val < _
      all_goals change pid*blockSize+j.2.1.val<n at act
      all_goals exact act
    · intro o j act;change Fin 1 at o;fin_cases o
      change Fin 1 × Fin blockSize × PUnit at j
      exact act.1
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MaskedAddCuda.RoundedFP
