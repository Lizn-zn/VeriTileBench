import bench.tritonbench_g.token_softmax_llama.FPEquiv
import bench.tritonbench_g.token_softmax_bloom.FPEquiv
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.StrictLaunches

/-! A zero-width permitted work-list has actual source and candidate failure at reduceMax. This does not provide the successful unequal executions required for strong refutation. -/

namespace VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedEmptyAxis
open VeriTile Triton FP.Structural RoundedExt Strided
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

theorem source_empty {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters)
    (empty : p.width=0) (s : State α) :
    FP.Structural.exec M (kernel .fp32 p) s=none ∧
    FP.Structural.exec M (KernelSource.candidateKernel p) s=none := by
  rcases p with ⟨x,o,st,len,ss,ls,xh,xt,oh,ot,w⟩
  change w=0 at empty
  subst w
  constructor <;> simp [kernel,_fwd_kernel_token_softmaxKernel,KernelSource.candidateKernel,
    KernelSource._fwd_kernel_token_softmax_candidateKernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,numeric,bop,numericLt,
    natLt,ofFloat,toFloat,Region.cast,Option.bind,FloatDType.toTileDType,
    FloatDType.numericDType,ComputeDType.eraseDType,TileShape.axisDim]

def emptyParameters : Parameters := ⟨"X","Y",⟨"Starts"⟩,⟨"Lengths"⟩,1,1,1,1,1,1,0⟩
def oneWork : List Grid.PID := [(0,0)]

theorem legal_empty :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (RoundedFP.IO.FP.io emptyParameters oneWork).Inputs,
      RoundedFP.IO.FP.admissible emptyParameters oneWork vals ∧ StandardInputs (RoundedFP.IO.FP.io emptyParameters oneWork) vals ∧
      ∃ bounds s,(RoundedFP.IO.FP.io emptyParameters oneWork).InBounds bounds vals ∧
        (RoundedFP.IO.FP.io emptyParameters oneWork).InputCells vals s := by
  let io := RoundedFP.IO.FP.io emptyParameters oneWork
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>(0:Int)
    | ⟨1,_⟩ => fun _=>(0:Int)
    | ⟨2,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun r _=>if r="Starts" ∨ r="Lengths" then Cell.mk .int 0 else Cell.mk .fp32 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · constructor
    · intro j; exact ⟨le_refl 0,le_refl 0⟩
    · intro r q i j; exact i.elim0
  · intro i j active; change Fin 3 at i; fin_cases i
    · trivial
    · trivial
    · change Fin 1 × Fin 0 × PUnit at j; exact j.2.1.elim0
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 3 at i; fin_cases i
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 0 × PUnit at j; exact j.2.1.elim0
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 0 × PUnit at j; exact j.2.1.elim0
    · intro i; exact i.elim0
  · intro i j active; change Fin 3 at i; fin_cases i
    · rfl
    · rfl
    · change Fin 1 × Fin 0 × PUnit at j; exact j.2.1.elim0

theorem legal_empty_bloom :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (TokenSoftmaxBloom.RoundedFP.IO.FP.io emptyParameters oneWork).Inputs,
      TokenSoftmaxBloom.RoundedFP.IO.FP.admissible emptyParameters oneWork vals ∧ StandardInputs (TokenSoftmaxBloom.RoundedFP.IO.FP.io emptyParameters oneWork) vals ∧
      ∃ bounds s,(TokenSoftmaxBloom.RoundedFP.IO.FP.io emptyParameters oneWork).InBounds bounds vals ∧
        (TokenSoftmaxBloom.RoundedFP.IO.FP.io emptyParameters oneWork).InputCells vals s :=
  legal_empty

private def program : LaunchProgram :=
  programOf (TokenSoftmaxBloom.SoftmaxIO.invocation Exact.back emptyParameters (0,0))

theorem public_empty_run (M : Algebra Ext)
    (vals : (RoundedFP.IO.FP.io emptyParameters oneWork).Inputs)
    (s : State Ext) (xs ys : List (ComputeKernel × LaunchProgram))
    (hx : Serialization ((RoundedFP.original emptyParameters oneWork).launches vals) xs)
    (hy : Serialization ((RoundedFP.candidate emptyParameters oneWork).launches vals) ys) :
    runSchedule (runsOn xs M) s=none ∧ runSchedule (runsOn ys M) s=none := by
  have hl : xs=[(kernel .fp32 emptyParameters,program)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have hr : ys=[(KernelSource.candidateKernel emptyParameters,program)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  subst xs ys
  constructor
  · change runSchedule [program.on (kernel .fp32 emptyParameters) M] s=none
    rw [runSchedule_singleton]
    exact (source_empty M emptyParameters rfl _).1
  · change runSchedule [program.on (KernelSource.candidateKernel emptyParameters) M] s=none
    rw [runSchedule_singleton]
    exact (source_empty M emptyParameters rfl _).2

theorem public_empty_run_bloom (M : Algebra Ext)
    (vals : (TokenSoftmaxBloom.RoundedFP.IO.FP.io emptyParameters oneWork).Inputs)
    (s : State Ext) (xs ys : List (ComputeKernel × LaunchProgram))
    (hx : Serialization ((TokenSoftmaxBloom.RoundedFP.original emptyParameters oneWork).launches vals) xs)
    (hy : Serialization ((TokenSoftmaxBloom.RoundedFP.candidate emptyParameters oneWork).launches vals) ys) :
    runSchedule (runsOn xs M) s=none ∧ runSchedule (runsOn ys M) s=none :=
  public_empty_run M vals s xs ys hx hy

#axiomsClean public_empty_run
#axiomsClean public_empty_run_bloom
#axiomsClean source_empty
#axiomsClean legal_empty
#axiomsClean legal_empty_bloom
end
end VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedEmptyAxis
