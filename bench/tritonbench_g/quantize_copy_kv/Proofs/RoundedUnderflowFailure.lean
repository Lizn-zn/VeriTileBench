import bench.tritonbench_g.quantize_copy_kv.FPEquiv
import bench.tritonbench_g.quantize_copy_kv.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Rounded.RoundUnderflow


/-! A legal nonzero FP32 input whose stored half scale rounds to zero.
Both actual source programs fail the partial signed8 conversion. -/
namespace VeriTile.Bench.Repairs.QuantizeCopyKv.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def p : Parameters := ⟨1,1,1⟩
private abbrev back := Single.back
private def tiny : ℝ := (2:ℝ)^(-30:ℤ)
private def initial : State Ext where
  mem := fun r _=>if r="input" then Cell.mk .real (.fin tiny) else
    if r="destination" then Cell.mk .int 0 else if r="scale" then Cell.mk .fp16 (.fin 0) else Cell.mk .int 0
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

private theorem tiny_pos : 0<tiny := by unfold tiny; positivity
private theorem tiny_ne : tiny≠0 := tiny_pos.ne'
private theorem tiny_load : back.fp32Load (.fin tiny)=.fin tiny := by
  rw [Single.back_load]
  exact Single.near24 1 (-30) (by norm_num) (by norm_num) (by norm_num) _ (by simp [tiny])
private theorem half_zero :
    nearestIn Single.f11 (tiny/127)=.fin 0 := by
  apply nearestIn_eq_zero_of_half_spacing
  norm_num [tiny,Format.jmin,Single.f11]
private theorem half_cast_none :
    back.cast none .real .fp16 (.fin (tiny/127))=.fin 0 := by
  rw [Single.back_half_none,half_zero]
private theorem half_cast_some :
    back.cast (some .fp32) .real .fp16 (.fin (tiny/127))=.fin 0 := by
  rw [Single.back_half,half_zero]
private theorem zero_cast (q : Option ComputeDType) (src : FloatDType) :
    back.cast q src .fp32 (.fin 0)=.fin 0 := by
  cases q with
  | none => simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,
      exactSingle,arith,format,nearest,kindFormat,Single.nearestIn_zero]
  | some q => cases q <;> simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,
      nearestExactSingle,exactSingle,arith,format,nearest,kindFormat,Single.nearestIn_zero]
private theorem div_zero :
    back.binary (some .fp32) .real .div (.fin tiny) (.fin 0)=.posInf := by
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,nearestExactSingle,
    exactSingle,arith,format,nearest,kindFormat,binaryExact,Ext.div,Ext.isZero,Ext.positive,tiny_pos,tiny_ne]
private theorem literal_none (x : ℝ) (rep : nearestIn Single.f24 x=.fin x) :
    back.literal none .real x=.fin x := by
  simpa [Single.back,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith,format,nearest,kindFormat] using rep
private theorem lit127 : back.literal none .real 127=.fin 127 :=
  literal_none 127 (Single.near24 127 0 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num))
private theorem lit0 : back.literal none .real 0=.fin 0 := literal_none 0 (Single.nearestIn_zero _)
private theorem lit1 : back.literal none .real 1=.fin 1 := literal_none 1 Single.one24

private theorem abs_tiny :
    back.unary (some .fp32) (.abs .real) (.fin tiny)=.fin tiny := by
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Ext.abs,abs_of_pos tiny_pos]
private theorem max_tiny :
    back.reduceMax (some .fp32) (shape:=[1,1]) (1:Fin 2) Bool.false
      (fun _=>.fin tiny)=(fun _=>.fin tiny) := by
  funext i
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,reduceWith,axisLanes,pickFold,Ext.maxNum,TileShape.axisDim]
private theorem eq_actual : back.compareEq (some .fp32) .real=some Ext.eq := rfl
private theorem tiny_eq_zero : Ext.eq (.fin tiny) (.fin 0)=Bool.false := by
  simp [Ext.eq,tiny_ne]
private theorem div127 :
    back.binary (some .fp32) .real .div (.fin tiny) (.fin 127)=.fin (tiny/127) :=
  Single.back_div _ _ (by norm_num)
private theorem convert_bad :
    back.floatToInt (some .fp32) .real 8 =
    some (fun a => match a with
      | .fin x => if (-2^(8-1):Int) ≤ (if 0≤x then ⌊x⌋ else ⌈x⌉) ∧ (if 0≤x then ⌊x⌋ else ⌈x⌉)<2^(8-1)
        then some (if 0≤x then ⌊x⌋ else ⌈x⌉) else none
      | _ => none) := rfl

theorem source_failure (version : Bool) : FP.Structural.exec back (kernel version p) initial=none := by
  cases version
  all_goals
    simp (maxSteps:=150000) [kernel,p,initial,_fwd_kernel_destindex_copy_quantize_kvKernel,
      _fwd_kernel_destindex_copy_quantize_kv_commutedKernel,ComputeKernel.surfaceBody,FP.Structural.exec,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,
      ComputeDType.eraseDType,ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,
      Option.bind,integralFloorDiv,integralMod,State.setReg,Broadcast.leftIndex,Broadcast.rightIndex,defaultValue,
      tiny_load,Single.back_literal,Single.back_div,half_cast_none,half_cast_some,zero_cast,div_zero,lit127,lit0,lit1,
      convert_bad,collectValues?,tiny_ne,tiny_pos,TileShape.axisDim,abs_tiny,max_tiny,eq_actual,tiny_eq_zero,div127,Single.back_widen]
    all_goals
      simp only [show (0.0:ℝ)=0 by norm_num,show (1.0:ℝ)=1 by norm_num,show (127.0:ℝ)=127 by norm_num,
        tiny_eq_zero,div127,half_cast_some,half_cast_none,Single.back_widen,div_zero,collectValues?,
        Bool.false_eq_true,if_false,Option.isSome_none,Bool.false_eq_true]
      try simp
    all_goals try rfl

private def dest (_ : Nat) : Nat := 0
private def vals : (IO.FP.io p 1 dest).Inputs := Fin.cases (fun _=>by change Int; exact 0)
  (Fin.cases (fun _=>by change Ext; exact .fin tiny) (fun i=>i.elim0))
private def bounds (r : RegionName) := if r∈(["destination","input","output","scale"]:List RegionName) then 1 else 0

private theorem admissible : IO.FP.admissible p 1 dest vals := by
  refine ⟨by decide,by decide,?_,?_⟩
  · intro a b ha hb eq
    omega
  · intro t
    rfl

private theorem standard : StandardInputs (IO.FP.io p 1 dest) vals := by
  intro i j active
  change Fin 2 at i
  fin_cases i
  · trivial
  · exact ⟨tiny,rfl,by norm_num [tiny,standardBound]⟩

private theorem in_bounds : (IO.FP.io p 1 dest).InBounds bounds vals := by
  refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
  · intro i j active
    change Fin 2 at i
    fin_cases i
    · change Fin 1 × PUnit at j
      have eq : j=(0,()) := Subsingleton.elim _ _
      subst j
      decide
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,0,()) := Subsingleton.elim _ _
      subst j
      decide
  · intro i j active
    change Fin 2 at i
    fin_cases i
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,0,()) := Subsingleton.elim _ _
      subst j
      decide
    · change Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,()) := Subsingleton.elim _ _
      subst j
      decide
  · intro i
    exact i.elim0

private theorem cells : (IO.FP.io p 1 dest).InputCells vals initial := by
  intro i j active
  change Fin 2 at i
  fin_cases i <;> rfl

private def program (version : Bool) :=
  programOf (Interface.invocation Exact.back (fun _=>0) (fun _ _=>Bool.false) p version 0)
private def order (version : Bool) : List (ComputeKernel×LaunchProgram) := [(kernel version p,program version)]

private theorem execution_fails (version : Bool) :
    runSchedule (runs (order version) nearestExactSingle Single.plans) initial=none := by
  have start : ((program version).invocation (kernel version p) nearestExactSingle Single.plans).initial initial=initial := by
    simp [program,programOf,Interface.invocation,LaunchProgram.invocation,Invocation.initial,bindRegisters,initial]
  simp only [order,runs,List.map_cons,List.map_nil,runSchedule,Invocation.run,start]
  change (FP.Structural.exec back (kernel version p) initial).bind (fun a=>some a)=none
  rw [source_failure]
  rfl

/-- One legal token/head/column, nonzero FP32 input but zero rounded half
scale: both actual public serializations fail before storing the int8 codes. -/
theorem legal_underflow_failure :
    ∃ (r : Rounding),AdmitsTable r ∧ ∃ plans vals,
      IO.FP.admissible p 1 dest vals ∧ StandardInputs (IO.FP.io p 1 dest) vals ∧
      ∃ bounds s,(IO.FP.io p 1 dest).InBounds bounds vals ∧ (IO.FP.io p 1 dest).InputCells vals s ∧
      ∃ xs ys,Serialization ((original p 1 dest).launches vals) xs ∧
        Serialization ((candidate p 1 dest).launches vals) ys ∧
        runSchedule (runs xs r plans) s=none ∧ runSchedule (runs ys r plans) s=none := by
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,Single.plans,vals,admissible,standard,bounds,initial,in_bounds,cells,
    order Bool.false,order Bool.true,?_,?_,execution_fails Bool.false,execution_fails Bool.true⟩
  · exact .cons (List.Perm.refl _) .nil
  · exact .cons (List.Perm.refl _) .nil

#axiomsClean legal_underflow_failure

#axiomsClean source_failure
end
end VeriTile.Bench.Repairs.QuantizeCopyKv.RoundedFP
