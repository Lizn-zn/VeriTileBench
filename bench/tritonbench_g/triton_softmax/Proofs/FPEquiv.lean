import bench.tritonbench_g.triton_softmax.Proofs.RoundedExecution
namespace VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.SoftmaxTriton1 hiding softmax_kernel numWarps
open RawKernel
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def prog (x : View) (p : Nat) : LaunchProgram :=
  {pids:=axis0 p,numPids:=some (fun ax=>if ax=0 then x.rows else 1)}

theorem agree (M : Algebra Ext) (x y : View) (B p : Nat) (allowed : (IO.FP.io x y B p).Inputs→Prop) :
    ProgramIO.Implementation.Equivalent
      ({schedule:=fun _=>[(prog x p).on (sourceOf Bool.false x y B) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io x y B p) (fun v=>IO.FP.admissible x y B p v∧allowed v) .exactCells)
      ({schedule:=fun _=>[(prog x p).on (sourceOf Bool.true x y B) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io x y B p) (fun v=>IO.FP.admissible x y B p v∧allowed v) .exactCells) := by
  intro vals dom b hb s cells
  obtain ⟨shape,inj,pos,cover,row⟩:=dom.1
  have hx (j : Fin B) (active : j.val<x.cols) : x.index p j.val<b x.region := hb.2.1 (0:Fin 1) (j,()) active
  have hy (j : Fin B) (active : j.val<x.cols) : y.index p j.val<b y.region := hb.2.2.1 (0:Fin 1) (j,()) active
  let i := ((prog x p).on (sourceOf Bool.false x y B) M).initial s
  have initEq : ((prog x p).on (sourceOf Bool.true x y B) M).initial s=i := rfl
  have hp : i.pids 0=p := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters,axis0]
  have safe := StructuralAccess.source_safe M y.region x.region x.offset y.offset x.rowStride x.colStride y.rowStride y.colStride x.cols B pos b i
    (by simpa [hp,View.index] using hx) (by simpa [hp,View.index] using hy)
  have safe' := StructuralAccess.candidate_safe M y.region x.region x.offset y.offset x.rowStride x.colStride y.rowStride y.colStride x.cols B pos b i
    (by simpa [hp,View.index] using hx) (by simpa [hp,View.index] using hy)
  obtain ⟨t,rt⟩:=actual_runs M x y B pos i
  have same := actual_same M x y B i
  refine ⟨⟨safe,fun _ _=>trivial⟩,⟨safe',fun _ _=>trivial⟩,t,t,?_,?_,?_,?_,?_⟩
  · change ((FP.Structural.exec M (sourceOf Bool.false x y B) i).bind fun t=>some t)=some t
    rw [rt];rfl
  · change ((FP.Structural.exec M (sourceOf Bool.true x y B) i).bind fun t=>some t)=some t
    rw [←same,rt];rfl
  · intro o j active;rfl
  all_goals
    intro r off outside
    have miss : ∀ j : Fin B,j.val<x.cols → ¬(y.region=r ∧ y.index p j.val=off) := by
      intro j act eq
      have h : r≠y.region ∨ off≠y.index p j.val := outside.1 (0:Fin 1) (j,()) act
      exact h.elim (fun ne=>ne eq.1.symm) (fun ne=>ne eq.2.symm)
    exact (actual_frame M x y B pos i t rt r off (by simpa [hp] using miss)).trans rfl

specification equivalence (x y : View) (B p : Nat) (R : Rules) :
    original x y B p ≡[R] candidate x y B p := by
  exact RoundedKernelPair.of_one_program R.assumptions _ _ rfl (gp:=prog x p) (gq:=prog x p) rfl rfl
    (fun M allowed=>agree M x y B p allowed)

def wx : View := ⟨"x",1,1,0,1,1⟩
def wy : View := ⟨"y",1,1,0,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io wx wy 1 0).Inputs,
      IO.FP.admissible wx wy 1 0 vals ∧ StandardInputs (IO.FP.io wx wy 1 0) vals ∧
      ∃ b s,(IO.FP.io wx wy 1 0).InBounds b vals ∧ (IO.FP.io wx wy 1 0).InputCells vals s := by
  let io := IO.FP.io wx wy 1 0
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem:=fun _ _=>Cell.mk .real (.fin 0)
      regs:=fun _ _ _=>none
      pids:=fun _=>0
      numPids:=fun _=>1
      undef:=fun d _ _=>defaultValue d }
  let b (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,b,s,?_,?_⟩
  · refine ⟨⟨rfl,rfl⟩,?_,by decide,by decide,by decide⟩
    intro r c r' c' hr hc hr' hc' _
    simp [wy] at hr hc hr' hc'
    omega
  · intro i j active;change Fin 1 at i;fin_cases i
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro i j active;change Fin 1 at i;fin_cases i
      change Fin 1 × PUnit at j
      have ej : j=(0,()) := Subsingleton.elim _ _
      subst j;decide
    · intro o j active;change Fin 1 at o;fin_cases o
      change Fin 1 × PUnit at j
      have ej : j=(0,()) := Subsingleton.elim _ _
      subst j;decide
    · intro k;exact k.elim0
  · intro i j active;change Fin 1 at i;fin_cases i;rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP
