import bench.tritonbench_g.f8_conversion_utils.Proofs.RoundedExecution
namespace VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def prog (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

theorem agree (M : Algebra Ext) (p : Source.Profile) (Y X : RegionName) (N B pid : Nat)
    (allowed : (IO.FP.io p Y X N B pid).Inputs→Prop) :
    ProgramIO.Implementation.Equivalent
      ({schedule:=fun _=>[(prog pid).on (Source.kernel p Y X N B) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io p Y X N B pid) (fun v=>IO.FP.admissible p Y X N B pid v∧allowed v) .exactCells)
      ({schedule:=fun _=>[(prog pid).on (Source.indexCommuted p Y X N B) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io p Y X N B pid) (fun v=>IO.FP.admissible p Y X N B pid v∧allowed v) .exactCells) := by
  intro vals dom b hb s cells
  have hx (j : Fin B) (active : pid*B+j.val<N) : pid*B+j.val<b X := hb.2.1 (0:Fin 1) (j,()) active
  have hy (j : Fin B) (active : pid*B+j.val<N) : pid*B+j.val<b Y := hb.2.2.1 (0:Fin 1) (j,()) active
  let i := ((prog pid).on (Source.kernel p Y X N B) M).initial s
  have initEq : ((prog pid).on (Source.indexCommuted p Y X N B) M).initial s=i := rfl
  have hp : i.pids 0=pid := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters,axis0]
  obtain ⟨a,ra,ma⟩ := Source.executes M p Y X N B i
  obtain ⟨z,rz,mz⟩ := candidate_executes M p Y X N B i
  have safe (cand : Bool) := local_safe M cand p Y X N B i b (by simpa [hp] using hx) (by simpa [hp] using hy)
  refine ⟨?_,?_,a,z,?_,?_,?_,?_,?_⟩
  · exact ⟨safe Bool.false,fun _ _=>trivial⟩
  · exact ⟨safe Bool.true,fun _ _=>trivial⟩
  · change ((FP.Structural.exec M (Source.kernel p Y X N B) i).bind fun t=>some t)=some a
    rw [ra];rfl
  · change ((FP.Structural.exec M (Source.indexCommuted p Y X N B) i).bind fun t=>some t)=some z
    rw [rz];rfl
  · intro o j active
    simp only [ma,mz]; rfl
  all_goals
    intro rg off outside
    have no : rg≠Y ∨ ∀ j : Fin B,pid*B+j.val<N → off ≠pid*B+j.val := by
      by_cases eq : rg=Y
      · right;intro j active
        have h : rg≠Y ∨ off≠pid*B+j.val := outside.1 (0:Fin 1) (j,()) active
        exact h.resolve_left (fun ne=>ne eq)
      · exact Or.inl eq
    first | rw [ma] | rw [mz]
    exact (Source.memory_frame M p Y X N B i rg off (by simpa [hp] using no)).trans rfl

specification equivalence (p : Source.Profile) (Y X : RegionName) (N B pid : Nat) (R : Rules) :
    original p Y X N B pid ≡[R] candidate p Y X N B pid := by
  exact RoundedKernelPair.of_one_program R.assumptions _ _ rfl (gp:=prog pid) (gq:=prog pid) rfl rfl
    (fun M allowed=>agree M p Y X N B pid allowed)

theorem legal_inputs (p : Source.Profile) (Y X : RegionName) (N B pid : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io p Y X N B pid).Inputs,
      IO.FP.admissible p Y X N B pid vals ∧ StandardInputs (IO.FP.io p Y X N B pid) vals ∧
      ∃ b s,(IO.FP.io p Y X N B pid).InBounds b vals ∧ (IO.FP.io p Y X N B pid).InputCells vals s := by
  let io := IO.FP.io p Y X N B pid
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem:=fun _ _=>Cell.mk p.input.toTileDType (defaultValue p.input.toTileDType)
      regs:=fun _ _ _=>none
      pids:=fun _=>0
      numPids:=fun _=>1
      undef:=fun d _ _=>defaultValue d }
  let b (r : RegionName) := if r∈io.buffers then N else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro i j active;change Fin 1 at i;fin_cases i
    cases p <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro i j active;change Fin 1 at i;fin_cases i
      change pid*B+j.1.val<b X
      rw [show b X=N from if_pos (by change X∈[X,Y];simp)]
      exact active
    · intro o j active;change Fin 1 at o;fin_cases o
      change pid*B+j.1.val<b Y
      rw [show b Y=N from if_pos (by change Y∈[X,Y];simp)]
      exact active
    · intro k;exact k.elim0
  · intro i j active;change Fin 1 at i;fin_cases i;cases p <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP
