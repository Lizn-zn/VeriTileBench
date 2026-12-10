import bench.tritonbench_g.dequantize_rowwise.Proofs.RoundedExecution
namespace VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def prog (pid : Nat) : LaunchProgram := { pids := axis0 pid }

theorem agree (M : Algebra Ext) (p : Parameters) (pid : Nat) (allowed : (IO.FP.io p pid).Inputs→Prop) :
    ProgramIO.Implementation.Equivalent
      ({schedule:=fun _=>[(prog pid).on (kernel p) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io p pid) (fun v=>IO.FP.admissible p pid v∧allowed v) .exactCells)
      ({schedule:=fun _=>[(prog pid).on (indexCommutedKernel p) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io p pid) (fun v=>IO.FP.admissible p pid v∧allowed v) .exactCells) := by
  intro vals dom b hb s cells
  have hx (j : Fin p.width) (active : j.val<p.cols) : pid*p.cols+j.val<b xRegion :=
    hb.2.1 (0:Fin 2) (0,j,()) active
  have hs : pid<b scaleRegion := hb.2.1 (1:Fin 2) (0,⟨0,by change 0 < 1; decide⟩,()) trivial
  have hy (j : Fin p.width) (active : j.val<p.cols) : pid*p.cols+j.val<b outRegion :=
    hb.2.2.1 (0:Fin 1) (0,j,()) active
  let i := ((prog pid).on (kernel p) M).initial s
  have initEq : ((prog pid).on (indexCommutedKernel p) M).initial s=i := rfl
  have hp : i.pids 0=pid := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters,axis0]
  let v := FPExecution.execution M xRegion scaleRegion outRegion (1/127) (p.rows*p.cols) p.cols p.width i
  have ran : FP.Structural.exec M (kernel p) i=some v.val := v.property
  have same : FP.Structural.exec M (kernel p) i=FP.Structural.exec M (indexCommutedKernel p) i :=
    FPExecution.same_run M i _ _ _ _ _ _ _
  refine ⟨?_,?_,v.val,v.val,?_,?_,?_,?_,?_⟩
  · exact ⟨local_safe M p pid i b hp hx hs hy,fun _ _=>trivial⟩
  · exact ⟨by simpa only [initEq] using candidate_safe M p pid i b hp hx hs hy,fun _ _=>trivial⟩
  · change ((FP.Structural.exec M (kernel p) i).bind fun t=>some t)=some v.val
    rw [ran];rfl
  · change ((FP.Structural.exec M (indexCommutedKernel p) i).bind fun t=>some t)=some v.val
    rw [←same,ran];rfl
  · intro o j active;rfl
  all_goals
    intro r off outside
    change v.val.mem r off=s.mem r off
    have outside' : r≠outRegion ∨ ∀ j : Fin p.width,j.val<p.cols → off ≠ pid*p.cols+j.val := by
      by_cases h : r=outRegion
      · right
        intro j active
        have hh : r≠outRegion ∨ off≠pid*p.cols+j.val := outside.1 (0:Fin 1) (0,j,()) active
        exact hh.resolve_left (fun ne=>ne h)
      · exact Or.inl h
    exact (local_frame M p pid i v.val hp ran r off outside').trans rfl

specification equivalence (p : Parameters) (pid : Nat) (R : Rules) :
    original p pid ≡[R] candidate p pid := by
  exact RoundedKernelPair.of_one_program R.assumptions (original p pid) (candidate p pid) rfl
    (gp:=prog pid) (gq:=prog pid) rfl rfl (fun M allowed=>agree M p pid allowed)

theorem legal_inputs (p : Parameters) (pid : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io p pid).Inputs,
      IO.FP.admissible p pid vals ∧ StandardInputs (IO.FP.io p pid) vals ∧
      ∃ b s,(IO.FP.io p pid).InBounds b vals ∧ (IO.FP.io p pid).InputCells vals s := by
  let io := IO.FP.io p pid
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem:=fun r _=>if r=xRegion then Cell.mk .int 0 else Cell.mk .fp32 (.fin 0)
      regs:=fun _ _ _=>none
      pids:=fun _=>0
      numPids:=fun _=>1
      undef:=fun d _ _=>defaultValue d }
  let b (r : RegionName) := if r∈io.buffers then pid*p.cols+p.width+pid+1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro i j active;change Fin 2 at i;fin_cases i
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active;change Fin 2 at i;fin_cases i
      · change Fin 1 × Fin p.width × PUnit at j
        have Hj:=j.2.1.isLt
        change pid*p.cols+j.2.1.val<b xRegion
        rw [show b xRegion = pid*p.cols+p.width+pid+1 from if_pos (by change _ ∈ [xRegion,scaleRegion,outRegion,xRegion,scaleRegion]; decide)]
        omega
      · change pid<b scaleRegion
        rw [show b scaleRegion = pid*p.cols+p.width+pid+1 from if_pos (by change _ ∈ [xRegion,scaleRegion,outRegion,xRegion,scaleRegion]; decide)]
        omega
    · intro o j active;change Fin 1 at o;fin_cases o
      change Fin 1 × Fin p.width × PUnit at j
      have Hj:=j.2.1.isLt
      change pid*p.cols+j.2.1.val<b outRegion
      rw [show b outRegion = pid*p.cols+p.width+pid+1 from if_pos (by change _ ∈ [xRegion,scaleRegion,outRegion,xRegion,scaleRegion]; decide)]
      omega
    · intro k;exact k.elim0
  · intro i j active;change Fin 2 at i;fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP
