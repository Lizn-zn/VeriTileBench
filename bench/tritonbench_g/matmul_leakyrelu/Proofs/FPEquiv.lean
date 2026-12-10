import bench.tritonbench_g.matmul_leakyrelu.Proofs.RoundedCounterexampleValues
import bench.tritonbench_g.matmul_leakyrelu.Proofs.RoundedOriginalBridge
import bench.tritonbench_g.matmul_leakyrelu.Proofs.RoundedCandidateBridge
import bench.support.FP.Rounded.StrictLaunches
import VeriTile.Meta.Disprove
namespace VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.MatmulLeakyrelu
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 32000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false
private abbrev D:=OriginalBridge.roundedDot witnessR witnessPlans
private abbrev F:=CandidateBridge.roundedDot witnessR witnessPlans
private theorem zero_load : back.cast none .real .fp32 (back.literal none .real 0.0)=Ext.fin 0 := by
  rw [show (0.0:ℝ)=0 by norm_num]
  simp [back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,Single.nearestIn_zero]
private theorem original_laws : Whole.PrimitiveLaws back D numbers := by
  constructor
  · simp [back,FP.ScalarReduction.algebra,algebraOf,numbers,nearestExactSingle,exactSingle,arith]
  · exact zero_load
  · intro x y; rfl
  · intro aa bb i; rcases i with ⟨i,j,⟨⟩⟩; rfl
  · intro x; rw [show (0.0:ℝ)=0 by norm_num]; rfl
  · intro x; rfl
  · intro x; rfl
private theorem fused_laws : Whole.Contracted.PrimitiveLaws back F fusedNumbers := by
  constructor
  · simp [back,FP.ScalarReduction.algebra,algebraOf,fusedNumbers,nearestExactSingle,exactSingle,arith]
  · exact zero_load
  · intro aa bb cc i; rcases i with ⟨i,j,⟨⟩⟩; rfl
  · intro x; rw [show (0.0:ℝ)=0 by norm_num]; rfl
  · intro x; rfl
  · intro x; rfl

private def order : Schedule parameters.request := ⟨[0],by decide⟩
private def vals : (IO.FP.io parameters).Inputs :=
  Fin.cases (fun j=>a j.2.1.val) (Fin.cases (fun j=>b j.1.val) (fun i=>i.elim0))
private def bounds (r : RegionName) : Nat := if r="a"∨r="b" then 96 else if r="c" then 1 else 0
private theorem input_standard : StandardInputs (IO.FP.io parameters) vals := by
  intro i j _
  change Fin 2 at i
  fin_cases i
  · change ∃ x, a j.2.1.val=.fin x ∧ |x| ≤ standardBound
    unfold a
    split_ifs <;> (refine ⟨_,rfl,?_⟩; norm_num [standardBound])
  · change ∃ x, b j.1.val=.fin x ∧ |x| ≤ standardBound
    unfold b
    split_ifs <;> (refine ⟨_,rfl,?_⟩; norm_num [standardBound])
private theorem input_bounds : (IO.FP.io parameters).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    change r∉(["a","b","c"]:List RegionName) at outside
    have ha : r≠"a" := fun e=>outside (by rw [e]; decide)
    have hb : r≠"b" := fun e=>outside (by rw [e]; decide)
    have hc : r≠"c" := fun e=>outside (by rw [e]; decide)
    simp [bounds,ha,hb,hc]
  · intro i j _
    change Fin 2 at i
    fin_cases i
    · have hr : j.1.val<1:=j.1.isLt
      have hk : j.2.1.val<96:=j.2.1.isLt
      change j.1.val*96+j.2.1.val*1<96
      omega
    · have hk : j.1.val<96:=j.1.isLt
      have hc : j.2.1.val<1:=j.2.1.isLt
      change j.1.val*1+j.2.1.val*1<96
      omega
  · intro i j _
    have eq : i=(0:Fin 1):=Fin.eq_zero i
    subst i
    have hr : j.1.val<1:=j.1.isLt
    have hc : j.2.1.val<1:=j.2.1.isLt
    change 1*j.1.val+j.2.1.val<1
    omega
  · intro i; exact i.elim0
private theorem input_cells : (IO.FP.io parameters).InputCells vals initial := by
  intro i j _
  change Fin 2 at i
  fin_cases i
  · have hz : j.1.val=0 := by have h : j.1.val<1:=j.1.isLt; omega
    change initial.mem "a" (j.1.val*96+j.2.1.val*1) = Cell.mk .fp32 (a j.2.1.val)
    simp [hz,initial]
  · have hz : j.2.1.val=0 := by have h : j.2.1.val<1:=j.2.1.isLt; omega
    change initial.mem "b" (j.1.val*1+j.2.1.val*1) = Cell.mk .fp32 (b j.1.val)
    simp [hz,initial]

private def program : LaunchProgram :=
  {pids:=axis0 0,numPids:=some (fun ax=>if ax=0 then Whole.programs parameters.request else 1)}
private theorem source_launches : ∀ vals, (original parameters).launches vals=[⟨Whole.kernel parameters.request,[program]⟩] := by
  intro vals
  rfl
private theorem candidate_launches : ∀ vals, (candidate parameters).launches vals=[⟨Whole.contractedKernel parameters.request,[program]⟩] := by
  intro vals
  rfl
private theorem job_init (k : ComputeKernel) : (program.invocation k witnessR witnessPlans).initial initial=Whole.instanceState parameters.request 0 initial := rfl

private theorem actual_left : ∃ final,
    (program.invocation (Whole.kernel parameters.request) witnessR witnessPlans).run initial=some final ∧
      final.mem "c" 0=Cell.mk .fp16 (.fin (1/256)) := by
  obtain ⟨final,ran,value,frame⟩:=OriginalReal.scheduled_grid back D numbers original_laws parameters.request order initial (by decide) (by decide)
  have ran' : exec (OriginalBridge.adapted witnessR witnessPlans) (Whole.kernel parameters.request) (Whole.instanceState parameters.request 0 initial)=some final := by
    change ((exec (OriginalBridge.adapted witnessR witnessPlans) (Whole.kernel parameters.request) (Whole.instanceState parameters.request 0 initial)).bind some)=some final at ran
    simpa using ran
  have vv := value 0 (by decide) 0 (by decide)
  change final.mem "c" 0=Cell.mk .fp16 (Whole.reference numbers parameters.request initial 0 0) at vv
  rw [original_value] at vv
  exact ⟨final,(OriginalBridge.source_agree witnessR witnessPlans parameters.request.parameters _).1.symm.trans ran',vv⟩
private theorem actual_right : ∃ final,
    (program.invocation (Whole.contractedKernel parameters.request) witnessR witnessPlans).run initial=some final ∧
      final.mem "c" 0=Cell.mk .fp16 (.fin 0) := by
  obtain ⟨final,ran,value,frame⟩:=scheduled_grid back F fusedNumbers fused_laws parameters.request order initial (by decide) (by decide)
  have ran' : exec (CandidateBridge.adapted witnessR witnessPlans) (Whole.contractedKernel parameters.request) (Whole.instanceState parameters.request 0 initial)=some final := by
    change ((exec (CandidateBridge.adapted witnessR witnessPlans) (Whole.contractedKernel parameters.request) (Whole.instanceState parameters.request 0 initial)).bind some)=some final at ran
    simpa using ran
  have vv := value 0 (by decide) 0 (by decide)
  change final.mem "c" 0=Cell.mk .fp16 (Whole.Contracted.reference fusedNumbers parameters.request initial 0 0) at vv
  rw [candidate_value] at vv
  exact ⟨final,(CandidateBridge.source_agree witnessR witnessPlans parameters.request.contractedParameters _).1.symm.trans ran',vv⟩
private theorem safe_left : (program.invocation (Whole.kernel parameters.request) witnessR witnessPlans).Safe bounds initial := by
  have h:=OriginalIOSafety.program_safe back D parameters order vals bounds input_bounds 0 (by decide) initial
  exact (OriginalBridge.source_agree witnessR witnessPlans parameters.request.parameters _).2 bounds |>.mp h
private theorem safe_right : (program.invocation (Whole.contractedKernel parameters.request) witnessR witnessPlans).Safe bounds initial := by
  have h:=IOSafety.program_safe back F parameters order vals bounds input_bounds 0 (by decide) initial
  exact (CandidateBridge.source_agree witnessR witnessPlans parameters.request.contractedParameters _).2 bounds |>.mp h

/-- Entire public grid has exactly one legal program at this legal shape;
    the actual typed FP16 output differs under a rounding admitting all rules. -/
theorem strong_counterexample : ((original parameters).pair (candidate parameters)).Inequivalent := by
  obtain ⟨a,ar,ac⟩:=actual_left
  obtain ⟨b,br,bc⟩:=actual_right
  let xs := [(Whole.kernel parameters.request,program)]
  have xs_serial : Serialization ((original parameters).launches vals) xs := by
    rw [source_launches,RoundedKernelPair.serialization_one_program]
  refine ⟨witnessR,nearestExactSingle_admitsTable,witnessPlans,vals,⟨by decide,by decide⟩,input_standard,bounds,initial,input_bounds,input_cells,xs,xs_serial,?_,a,?_,?_⟩
  · exact ⟨safe_left,by intros; trivial⟩
  · change runSchedule [program.invocation (Whole.kernel parameters.request) witnessR witnessPlans] initial=some a
    simp [runSchedule,ar]
  · intro ys serial
    have same : ys=[(Whole.contractedKernel parameters.request,program)] := by
      apply (RoundedKernelPair.serialization_one_program _ _ _).mp
      simpa only [candidate_launches] using serial
    subst ys
    refine ⟨⟨safe_right,by intros; trivial⟩,b,?_,(0:Fin 1),(⟨0,by decide⟩,⟨0,by decide⟩,()),trivial,?_⟩
    · change runSchedule [program.invocation (Whole.contractedKernel parameters.request) witnessR witnessPlans] initial=some b
      simp [runSchedule,br]
    · change mapCell id (a.mem "c" 0)≠mapCell id (b.mem "c" 0)
      rw [ac,bc]
      intro h
      have e:=congrArg (fun c : Cell Ext=>c.read .fp16) h
      change Ext.fin (1/256)=Ext.fin 0 at e
      exact (by norm_num : (1:ℝ)/256≠0) (Ext.fin.inj e)

refutation inequivalence (R : Rules) : original parameters ≡[R] candidate parameters := by
  intro claim
  exact RoundedKernelPair.refutes R strong_counterexample claim

theorem not_universal (R : Rules) : ¬ ∀ p : KernelInterface.Parameters, equivalenceProblem p R := by
  intro claim
  exact inequivalence R (claim parameters)

#axiomsClean original_laws
#axiomsClean fused_laws
#axiomsClean input_standard
#axiomsClean input_bounds
#axiomsClean input_cells
#axiomsClean actual_left
#axiomsClean actual_right
#axiomsClean safe_left
#axiomsClean safe_right
#axiomsClean strong_counterexample
#axiomsClean inequivalence
#axiomsClean not_universal
end
end VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP
