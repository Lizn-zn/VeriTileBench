import bench.tritonbench_g.int_scaled_matmul.FPEquiv
import bench.tritonbench_g.int_scaled_matmul.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.SingleRows


/-! Actual legal full-source conversion failure of the scaled pair. Both
schedules fail; this is evidence for the declared OPEN status, not a strong
refutation. -/
namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def p : ScaledWord.Parameters :=
  ⟨"A","B","C","S",1,1,4,4,1,1,1,1,1,1,1,1,1,4,1,1,Bool.true⟩
private abbrev back := Single.back
private def initial : State Ext where
  mem := fun r _=>if r="S" then Cell.mk .real (.fin 32768) else
    if r="C" then Cell.mk .int 0 else Cell.mk .int (-128)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

private theorem load_scale : back.fp32Load (.fin 32768)=.fin 32768 := by
  rw [Single.back_load]
  exact Single.near24 1 15 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
private theorem round_scale : nearestIn Single.f24 32768=.fin 32768 :=
  Single.near24 1 15 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

private theorem intDot : back.integerDot (batch:=[]) (m:=1) (k:=4) (n:=1) {}
    (fun _=>-128) (fun _=>-128) = some (fun _=>65536) := by
  have hs : FP.IntegerDot.supported {} := by simp [FP.IntegerDot.supported]
  have ha : FP.IntegerDot.valid (α:=Ext) (shape:=[1,4]) (fun _=>-128) := by
    intro i; norm_num [FP.IntegerDot.signed8]
  have hb : FP.IntegerDot.valid (α:=Ext) (shape:=[4,1]) (fun _=>-128) := by
    intro i; norm_num [FP.IntegerDot.signed8]
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,hs,ha,hb]
  funext j
  change (FP.IntegerDot.wordDot [] (m:=1) (k:=4) (n:=1) (fun _=>-128) (fun _=>-128) j).toInt=65536
  rcases j with ⟨i,j,u⟩
  have hi:i=0:=Fin.eq_zero i
  have hj:j=0:=Fin.eq_zero j
  subst i j
  cases u
  decide

private theorem intToReal : back.fromInt (some .fp32) 65536=.fin 65536 := by
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Single.N,nearestExactSingle,exactSingle,arith]

private theorem zero_literal : back.literal (some .fp32) .real 0=.fin 0 := Single.back_literal 0

private theorem conversion : back.floatToInt (some .fp32) .real 32 =
    some (fun a => match a with
      | .fin x => if (-2^(32-1):Int) ≤ (if 0≤x then ⌊x⌋ else ⌈x⌉) ∧ (if 0≤x then ⌊x⌋ else ⌈x⌉)<2^(32-1)
        then some (if 0≤x then ⌊x⌋ else ⌈x⌉) else none
      | _ => none) := rfl


-- Keep the dependent source stages separate to avoid recursively unfolding
-- the source loop during arithmetic simplification.
private def start : {t : State Ext // run back (ScaledWord.prelude p) initial=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [ScaledWord.prelude,ScaledWord.source,ScaledWord.typedScaled,p,initial,Kernels.scaled,Kernels.scaledSource,
    Body.scaled_matmul_kernel_with_block_pointersKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,bop,natLt,numericEq,
    ComputeDType.eraseDType,ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,
    Option.bind,integralFloorDiv,integralMod,State.setReg,Broadcast.leftIndex,Broadcast.rightIndex]
  try rfl


private def bodyPrefix := (ScaledWord.body p).take 2
private def dotCode := ((ScaledWord.body p).drop 2).take 1
private def bodyTail := (ScaledWord.body p).drop 3
private theorem split_body : ScaledWord.body p = bodyPrefix++dotCode++bodyTail := by rfl

private def atLoop := start.val.setReg "__rev_k" .int [] (fun _=>-4)

private def beforeDot : {t : State Ext // run back bodyPrefix atLoop=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [bodyPrefix,atLoop,start,ScaledWord.body,ScaledWord.originalBody,ScaledWord.statement,
    ScaledWord.source,ScaledWord.typedScaled,p,initial,Kernels.scaled,Kernels.scaledSource,
    Body.scaled_matmul_kernel_with_block_pointersKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,FP.Structural.eval_intToSigned,
    evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,
    integralMod,State.setReg,defaultValue,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape]
  try rfl

private theorem before_A : beforeDot.val.regs .int [1,4] "a"=some (fun _=>-128) := by rfl
private theorem before_B : beforeDot.val.regs .int [4,1] "b"=some (fun _=>-128) := by rfl
private theorem before_acc : beforeDot.val.regs .int [1,1] "acc"=some (fun _=>0) := by rfl

private theorem actual_dot_step (t : State Ext)
    (ha : t.regs .int [1,4] "a"=some (fun _=>-128))
    (hb : t.regs .int [4,1] "b"=some (fun _=>-128))
    (hc : t.regs .int [1,1] "acc"=some (fun _=>0)) :
    run back dotCode t=some (t.setReg "acc" .int [1,1] (fun _=>65536)) := by
  simp [dotCode,ScaledWord.body,ScaledWord.originalBody,ScaledWord.statement,ScaledWord.source,
    ScaledWord.typedScaled,p,Kernels.scaled,Kernels.scaledSource,Body.scaled_matmul_kernel_with_block_pointersKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,FP.Structural.eval_intToSigned,
    numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,ha,hb,hc]
  erw [intDot]
  simp [bop,Broadcast.leftIndex,Broadcast.rightIndex]
  try rfl

private def afterDot := beforeDot.val.setReg "acc" .int [1,1] (fun _=>65536)
private def finish : {t : State Ext // run back bodyTail afterDot=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [bodyTail,afterDot,beforeDot,bodyPrefix,atLoop,start,ScaledWord.body,ScaledWord.originalBody,
    ScaledWord.statement,ScaledWord.source,ScaledWord.typedScaled,p,initial,Kernels.scaled,Kernels.scaledSource,
    Body.scaled_matmul_kernel_with_block_pointersKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,FP.Structural.eval_intToSigned,
    evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,
    integralMod,State.setReg,defaultValue,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape]
  try rfl

private theorem actual_loop : rangeInt back "__rev_k" (-4) 0 4 (ScaledWord.body p) start.val=some finish.val := by
  have ran : run back (ScaledWord.body p) atLoop=some finish.val := by
    rw [split_body]
    simp only [run_append,beforeDot.property,Option.bind_some,actual_dot_step _ before_A before_B before_acc]
    exact finish.property
  rw [rangeInt.eq_1]
  simp only [show (4:Nat)≠0 by decide,if_false,show (-4:Int)<0 by decide,if_true]
  change (run back (ScaledWord.body p) atLoop).bind _ = _
  rw [ran]
  change rangeInt back "__rev_k" 0 0 4 (ScaledWord.body p) finish.val=some finish.val
  rw [rangeInt.eq_1]
  simp

theorem epilogue_failure (t : State Ext)
    (hm : t.regs .nat [] "pid_m"=some (fun _=>0))
    (hn : t.regs .nat [] "pid_n"=some (fun _=>0))
    (ha : t.regs .int [1,1] "acc"=some (fun _=>65536))
    (hscale : t.mem "S" 0=Cell.mk .real (.fin 32768)) :
    run back (ScaledWord.epilogue p) t=none := by
  simp (maxSteps:=150000) [ScaledWord.epilogue,ScaledWord.source,ScaledWord.typedScaled,p,
    Kernels.scaled,Kernels.scaledSource,Body.scaled_matmul_kernel_with_block_pointersKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,FP.Structural.eval_intToSigned,
    evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,
    integralMod,State.setReg,defaultValue,Broadcast.leftIndex,Broadcast.rightIndex,
    IntegerExpr.sameShape,hm,hn,ha,hscale,intToReal,Single.back_mul,load_scale,round_scale,conversion]
  norm_num [collectValues?]

theorem candidate_epilogue_failure (t : State Ext)
    (hm : t.regs .nat [1] "rm"=some (fun _=>0))
    (hn : t.regs .nat [1] "rn"=some (fun _=>0))
    (ha : t.regs .int [1,1] "acc"=some (fun _=>65536))
    (hscale : t.mem "S" 0=Cell.mk .real (.fin 32768)) :
    run back (SharedIndices.epilogue p) t=none := by
  simp (maxSteps:=150000) [SharedIndices.epilogue,ScaledWord.epilogue,ScaledWord.source,ScaledWord.typedScaled,p,
    Kernels.scaled,Kernels.scaledSource,Body.scaled_matmul_kernel_with_block_pointersKernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,FP.Structural.eval_intToSigned,
    evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,
    integralMod,State.setReg,defaultValue,Broadcast.leftIndex,Broadcast.rightIndex,
    IntegerExpr.sameShape,hm,hn,ha,hscale,intToReal,Single.back_mul,load_scale,round_scale,conversion]
  norm_num [collectValues?]


private theorem ready : finish.val.regs .nat [] "pid_m"=some (fun _=>0) ∧
    finish.val.regs .nat [] "pid_n"=some (fun _=>0) ∧
    finish.val.regs .int [1,1] "acc"=some (fun _=>65536) ∧
    finish.val.mem "S" 0=Cell.mk .real (.fin 32768) := by
  simp [finish,afterDot,beforeDot,atLoop,start,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,initial]
  constructor <;> funext i <;> simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]

private theorem ready_indices : finish.val.regs .nat [1] "rm"=some (fun _=>0) ∧
    finish.val.regs .nat [1] "rn"=some (fun _=>0) := by
  constructor
  all_goals
    simp [finish,afterDot,beforeDot,atLoop,start,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]
    all_goals funext i
    all_goals simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]

theorem original_failure : FP.Structural.exec back (Kernels.scaled p) initial=none := by
  change run back (ScaledWord.original p).surfaceBody initial=none
  rw [ScaledWord.original_decomposition,run_append,run_append,start.property]
  simp only [Option.bind_some,run,ScaledWord.statement_step,show ScaledWord.mirror p 0=-4 by rfl,
    show p.blockInner=4 by rfl,actual_loop]
  exact epilogue_failure finish.val ready.1 ready.2.1 ready.2.2.1 ready.2.2.2

theorem candidate_failure : FP.Structural.exec back (Kernels.scaledSharedIndices p) initial=none := by
  change run back (Kernels.scaledSharedIndices p).surfaceBody initial=none
  rw [SharedIndices.decomposition,run_append,run_append,start.property]
  simp only [Option.bind_some,run,ScaledWord.statement_step,show ScaledWord.mirror p 0=-4 by rfl,
    show p.blockInner=4 by rfl,actual_loop]
  exact candidate_epilogue_failure finish.val ready_indices.1 ready_indices.2 ready.2.2.1 ready.2.2.2

private def vals : (IO.FP.io (.scaled p)).Inputs :=
  Fin.cases (fun _=>by change Int; exact -128)
    (Fin.cases (fun _=>by change Int; exact -128) (Fin.cases (fun _=>by change Ext; exact .fin 32768) (fun i=>i.elim0)))
private def bound (r : RegionName) := if r="A" ∨ r="B" then 4
  else if r="C" ∨ r="S" then 1 else 0

private theorem admissible : IO.FP.admissible (.scaled p) vals := by
  refine ⟨⟨by decide,by decide,by decide,?_⟩,by decide,by decide,by decide,by decide,by decide⟩
  intro a b _
  change Fin 1 × Fin 1 at a b
  exact Subsingleton.elim a b

private theorem standard : StandardInputs (IO.FP.io (.scaled p)) vals := by
  intro i j active
  change Fin 3 at i
  fin_cases i
  · trivial
  · trivial
  · exact ⟨32768,rfl,by norm_num [standardBound]⟩

private theorem bounded : (IO.FP.io (.scaled p)).InBounds bound vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r hr
    change r∉(["A","B","S","C"]:List RegionName) at hr
    by_cases a:r="A" <;> by_cases b:r="B" <;> by_cases c:r="C" <;> by_cases d:r="S" <;> simp_all [bound]
  · intro i j active
    change Fin 3 at i
    fin_cases i
    · change j.1.val*4+j.2.1.val*1<4
      have h : j.1.val=0 := Fin.eq_zero j.1 ▸ rfl
      simp only [h,Nat.zero_mul,Nat.zero_add,Nat.mul_one]
      exact j.2.1.isLt
    · change j.1.val*1+j.2.1.val*1<4
      have h : j.2.1.val=0 := Fin.eq_zero j.2.1 ▸ rfl
      simp only [h,Nat.mul_one,Nat.add_zero]
      exact j.1.isLt
    · change j.1.val*1<1
      simpa using j.1.isLt
  · intro i j active
    change Fin 1 at i
    fin_cases i
    change j.1.val*1+j.2.1.val*1<1
    have h : j.1.val=0 := Fin.eq_zero j.1 ▸ rfl
    have h' : j.2.1.val=0 := Fin.eq_zero j.2.1 ▸ rfl
    simp [h,h']
  · intro i
    exact i.elim0

private theorem cells : (IO.FP.io (.scaled p)).InputCells vals initial := by
  intro i j active
  change Fin 3 at i
  fin_cases i <;> rfl

private def order (k : ComputeKernel) : List (ComputeKernel×LaunchProgram) :=
  [(k,{pids:=axis0 0})]
private theorem actual_schedule (k : ComputeKernel) (failed : FP.Structural.exec back k initial=none) :
    runSchedule (runs (order k) nearestExactSingle Single.plans) initial=none := by
  have start : (({pids:=axis0 0}:LaunchProgram).invocation k nearestExactSingle Single.plans).initial initial=initial := by
    simp [LaunchProgram.invocation,Invocation.initial,bindRegisters,axis0,initial]
  simp only [order,runs,List.map_cons,List.map_nil,runSchedule,Invocation.run,start]
  change (FP.Structural.exec back k initial).bind (fun a=>some a)=none
  rw [failed]
  rfl

/-- The public domain admits an actual one-program grid whose real source
conversion is undefined in both source versions. This rules out unconditional
successful numerical equivalence for this instance, not a strong refutation. -/
theorem legal_conversion_failure :
    ∃ (r : Rounding),AdmitsTable r ∧ ∃ plans vals,
      IO.FP.admissible (.scaled p) vals ∧ StandardInputs (IO.FP.io (.scaled p)) vals ∧
      ∃ bounds s,(IO.FP.io (.scaled p)).InBounds bounds vals ∧ (IO.FP.io (.scaled p)).InputCells vals s ∧
      ∃ xs ys,Serialization ((originalScaled p).launches vals) xs ∧
        Serialization ((candidateScaled p).launches vals) ys ∧
        runSchedule (runs xs r plans) s=none ∧ runSchedule (runs ys r plans) s=none := by
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,Single.plans,vals,admissible,standard,
    bound,initial,bounded,cells,order (Kernels.scaled p),order (Kernels.scaledSharedIndices p),?_,?_,?_,?_⟩
  · exact .cons (List.Perm.refl _) .nil
  · exact .cons (List.Perm.refl _) .nil
  · exact actual_schedule _ original_failure
  · exact actual_schedule _ candidate_failure

#axiomsClean legal_conversion_failure

#axiomsClean original_failure
#axiomsClean candidate_failure
#axiomsClean actual_loop
end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
