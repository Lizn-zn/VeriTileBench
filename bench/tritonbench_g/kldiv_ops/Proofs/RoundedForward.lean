import bench.tritonbench_g.kldiv_ops.FPEquiv
import bench.tritonbench_g.kldiv_ops.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.KldivOps.ActualTile
open VeriTile.Triton FP.Structural FP.ProfiledRewrite
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

@[simp] theorem active_int (start lane count : Nat) :
    ((start : Int)+(lane : Int)<(count : Int)) ↔ start+lane<count := by omega

def zero (M : Algebra α) := M.literal (some .fp32) .real 0

/-- The source initializes loss_sum with an untagged literal; masked loads and reductions use FP32 zero. -/
def initZero (M : Algebra α) := M.literal none .real 0

def scalar (M : Algebra α) (flag : Bool) (eps y t : α) : α :=
  let a := M.fp32Load y
  let b := M.fp32Load t
  if flag then M.binary (some .fp32) .real .mul
    (M.unary (some .fp32) .exp b) (M.binary (some .fp32) .real .sub b a)
  else M.binary (some .fp32) .real .mul b (M.binary (some .fp32) .real .sub
    (M.unary (some .fp32) .log (M.binary (some .fp32) .real .max b
      eps)) a)

structure Registers {α : Type} (p : Parameters) (red row : Nat) (eps carry : α) (s : State α) : Prop where
  y : s.regs .ptr [] "y_ptr"=some (fun _ => (p.Y,row*p.cols))
  t : s.regs .ptr [] "gt_ptr"=some (fun _ => (p.T,row*p.cols))
  o : s.regs .ptr [] "loss_ptr"=some (fun _ => (p.O,row*(if red=0 then p.cols else 1)))
  base : s.regs .int [p.block] "base_offsets"=some (fun j => (j.1.val : Int))
  epsilon : s.regs .real [] "eps"=some (fun _ => eps)
  sum : s.regs .real [] "loss_sum"=some (fun _ => carry)

def bindEpsilon {α : Type} (eps : α) (s : State α) := s.setReg "eps" .real [] (fun _ => eps)

def prefixRun {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (s : State α) :
    {t : State α // run M (forwardPrefix p flag red) (bindEpsilon eps s)=some t} := by
  refine ⟨?_,?_⟩
  swap
  cases flag <;>
    simp [forwardPrefix,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,ComputeKernel.surfaceBody,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,Option.bind,Algebra.withDefaultPrecision,resolvePrecision,
      ComputeDType.eraseDType,State.setReg,numeric,numericLt,natLt,FP.Structural.bop,Region.cast,bindEpsilon]
  all_goals rfl

theorem prefix_registers {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters)
    (flag : Bool) (red : Nat) (eps : α) (s : State α) :
    Registers p red (s.pids 0) eps (initZero M) (prefixRun M p flag red eps s).val := by
  cases flag <;> constructor <;> simp [prefixRun,State.setReg,initZero,Region.cast,FP.Structural.bop,Int.toNat_mul,engine,Algebra.withDefaultPrecision,resolvePrecision]
  all_goals
    funext i
    try dsimp [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex]
    try split_ifs
    all_goals norm_num [Int.toNat_mul]

theorem prefix_memory {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters)
    (flag : Bool) (red : Nat) (eps : α) (s : State α) :
    (prefixRun M p flag red eps s).val.mem=s.mem := by cases flag <;> rfl

def lane {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (eps : α) (row start : Nat) (s : State α) (j : TileIndex [p.block]) : α :=
  let i := start+j.1.val
  let y := if i<p.cols then (s.mem p.Y (row*p.cols+i)).read .real else zero M
  let t := if i<p.cols then (s.mem p.T (row*p.cols+i)).read .real else zero M
  scalar M flag eps y t

def chunkSum {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (eps : α) (row start : Nat) (s : State α) : α :=
  M.reduceSum (some .fp32) ⟨0,by simp⟩ Bool.false
    (fun j : TileIndex [p.block] => if start+j.1.val<p.cols then
      lane M p flag eps row start s j else zero M) PUnit.unit

def nextCarry {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps carry : α) (row start : Nat) (s : State α) : α :=
  if red=0 then carry else M.binary (some .fp32) .real .add carry (chunkSum M p flag eps row start s)

def chunkRun {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row start : Nat) (eps carry : α) (s : State α) (h : Registers p red row eps carry s) :
    {t : State α // run M (forwardBody p flag red)
      (s.setReg "i" .int [] (fun _ => (start : Int)))=some t} := by
  cases flag <;> by_cases hr : red=0
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [forwardBody,forwardTemplateBody,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,epsilonLoss,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,numericEq,natLt,FP.Structural.bop,store,Region.cast,hr,
    h.y,h.t,h.o,h.base,h.epsilon,h.sum]
    rfl


open VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs (masked_scatter_memory)

def chunkMemory {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row start : Nat) (eps : α) (s : State α) : RegionName→Nat→Cell α :=
  if red=0 then
    (TileShape.allIndices [p.block]).foldl (fun mem j =>
      if start+j.1.val<p.cols then fun r i =>
        if r=p.O ∧ i=row*p.cols+(start+j.1.val) then
          .mk .real (lane M p flag eps row start s j) else mem r i
      else mem) s.mem
  else s.mem

theorem chunk_memory {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row start : Nat) (eps carry : α) (s : State α) (h : Registers p red row eps carry s) :
    (chunkRun M p flag red row start eps carry s h).val.mem=chunkMemory M p flag red row start eps s := by
  cases flag <;> by_cases hr : red=0
  all_goals
    simp [chunkRun,chunkMemory,lane,scalar,zero,hr,masked_scatter_memory,
      State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
      TileShape.dropInsertedIndex,Int.toNat_add,active_int,ofFloat,toFloat,engine,
      Algebra.withDefaultPrecision,resolvePrecision]
  all_goals norm_num

end
end VeriTile.Bench.Repairs.KldivOps.ActualTile

namespace VeriTile.Bench.Repairs.KldivOps.ActualTile
open VeriTile.Triton FP.Structural FP.ProfiledRewrite
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

@[simp] theorem masked_regs {α ι : Type} (items : List ι) (active : ι→Prop)
    [DecidablePred active] (r : RegionName) (address : ι→Nat) (value : ι→Cell α) (s : State α) :
    (items.foldl (fun t i => if active i then t.write r (address i) (value i) else t) s).regs=s.regs := by
  induction items generalizing s with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.foldl_cons]
    rw [ih]
    split <;> rfl

theorem chunk_registers {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row start : Nat) (eps carry : α) (s : State α) (h : Registers p red row eps carry s) :
    Registers p red row eps (nextCarry M p flag red eps carry row start s)
      (chunkRun M p flag red row start eps carry s h).val := by
  cases flag <;> by_cases hr : red=0
  all_goals constructor
  all_goals
    simp [chunkRun,nextCarry,chunkSum,lane,scalar,zero,hr,masked_regs,
      State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
      TileShape.dropInsertedIndex,Int.toNat_add,active_int,ofFloat,toFloat,engine,
      Algebra.withDefaultPrecision,resolvePrecision,h.y,h.t,h.o,h.base,h.epsilon,h.sum]
  all_goals norm_num
  all_goals funext i; cases i; rfl

theorem chunk_frame {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row start : Nat) (eps : α) (s : State α) (r : RegionName) (i : Nat)
    (outside : r≠p.O ∨ ∀ j : TileIndex [p.block], start+j.1.val<p.cols → i≠row*p.cols+(start+j.1.val)) :
    chunkMemory M p flag red row start eps s r i=s.mem r i := by
  unfold chunkMemory
  split
  · rw [←VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory]
    apply State.masked_scatter_frame
    exact outside.imp id (fun h j _ hj => h j hj)
  · rfl

end
end VeriTile.Bench.Repairs.KldivOps.ActualTile

namespace VeriTile.Bench.Repairs.KldivOps.ActualProgram
open VeriTile.Triton FP.Structural FP.ProfiledRewrite ActualTile
noncomputable section
attribute [local irreducible] ActualTile.chunkRun ActualTile.prefixRun
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

abbrev Memory (α : Type) := RegionName→Nat→Cell α

def memoryState {α : Type} [Inhabited α] (mem : Memory α) : State α where
  mem := mem
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 0
  undef := fun d _ _ => defaultValue d

/-- Independent scalar/chunk recurrence, without invoking the source evaluator.
The FP reduction remains the original ordered vector operation. -/
def advance {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row start : Nat) (eps : α) (data : Memory α×α) : Memory α×α :=
  (chunkMemory M p flag red row start eps (memoryState data.1),
   nextCarry M p flag red eps data.2 row start (memoryState data.1))

def loopModel {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps : α) (start : Nat) (data : Memory α×α) : Memory α×α :=
  if h : 0<p.block ∧ start<p.cols then
    loopModel M p flag red row eps (start+p.block) (advance M p flag red row start eps data)
  else data
termination_by p.cols-start
decreasing_by omega

theorem chunk_as_advance {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row start : Nat) (eps carry : α) (s : State α) (h : Registers p red row eps carry s) :
    (chunkRun M p flag red row start eps carry s h).val.mem=
      (advance M p flag red row start eps (s.mem,carry)).1 ∧
    Registers p red row eps (advance M p flag red row start eps (s.mem,carry)).2
      (chunkRun M p flag red row start eps carry s h).val := by
  constructor
  · exact chunk_memory M p flag red row start eps carry s h
  · exact chunk_registers M p flag red row start eps carry s h

/-- Symbolic all-iteration execution, including no iterations at N=0. No
successful-execution or whole-output premise is supplied. -/
theorem loop_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps : α) (start : Nat) (carry : α) (s : State α)
    (h : Registers p red row eps carry s) (hb : 0<p.block) :
    ∃ final, rangeInt M "i" (start : Int) (p.cols : Int) p.block (forwardBody p flag red) s=some final ∧
      final.mem=(loopModel M p flag red row eps start (s.mem,carry)).1 ∧
      Registers p red row eps (loopModel M p flag red row eps start (s.mem,carry)).2 final := by
  by_cases active : start<p.cols
  · let next := (chunkRun M p flag red row start eps carry s h).val
    have he := (chunkRun M p flag red row start eps carry s h).property
    obtain ⟨hm,hr⟩ := chunk_as_advance M p flag red row start eps carry s h
    obtain ⟨final,runFinal,memFinal,regsFinal⟩ := loop_complete M p flag red row eps
      (start+p.block) (advance M p flag red row start eps (s.mem,carry)).2 next hr hb
    have hn : next.mem=(advance M p flag red row start eps (s.mem,carry)).1 := hm
    have statePair : (next.mem,(advance M p flag red row start eps (s.mem,carry)).2)=
        advance M p flag red row start eps (s.mem,carry) := by rw [hn]
    refine ⟨final,?_,?_,?_⟩
    · rw [rangeInt,if_neg (by omega),if_pos (by exact_mod_cast active),he]
      simpa only [Option.bind_some,←Int.natCast_add] using runFinal
    · rw [loopModel,dif_pos ⟨hb,active⟩]
      simpa only [statePair] using memFinal
    · rw [loopModel,dif_pos ⟨hb,active⟩]
      simpa only [statePair] using regsFinal
  · refine ⟨s,?_,?_,?_⟩
    · rw [rangeInt,if_neg (by omega),if_neg (by exact_mod_cast active)]
    · rw [loopModel,dif_neg (by tauto)]
    · rw [loopModel,dif_neg (by tauto)]
      exact h
termination_by p.cols-start
decreasing_by omega

end
end VeriTile.Bench.Repairs.KldivOps.ActualProgram

namespace VeriTile.Bench.Repairs.KldivOps.ActualProgram
open VeriTile.Triton FP.Structural FP.ProfiledRewrite ActualTile
noncomputable section
attribute [local irreducible] ActualTile.chunkRun ActualTile.prefixRun
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def writeMemory {α : Type} (mem : Memory α) (region : RegionName) (offset : Nat) (cell : Cell α) : Memory α :=
  fun r i => if r=region ∧ i=offset then cell else mem r i

def rowModel {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps : α) (mem : Memory α) : Memory α :=
  let result := loopModel M p flag red row eps 0 (mem,initZero M)
  if red=0 then result.1 else writeMemory result.1 p.O row (.mk .real (M.cast (some .fp32) .real .real result.2))

def finishRun {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps carry : α) (s : State α) (h : Registers p red row eps carry s) :
    {final : State α // run M (forwardFinish p flag red) s=some final} := by
  cases flag <;> by_cases hr : red=0
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [forwardFinish,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,ComputeKernel.surfaceBody,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,Option.bind,Algebra.withDefaultPrecision,resolvePrecision,
      ComputeDType.eraseDType,State.setReg,numeric,numericEq,numericLt,natLt,
      FP.Structural.bop,store,Region.cast,hr,h.o,h.sum]
    rfl

theorem finish_memory {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps carry : α) (s : State α) (h : Registers p red row eps carry s) :
    (finishRun M p flag red row eps carry s h).val.mem=
      if red=0 then s.mem else writeMemory s.mem p.O row (.mk .real (M.cast (some .fp32) .real .real carry)) := by
  cases flag <;> by_cases hr : red=0
  all_goals simp [finishRun,hr,TileShape.allIndices,List.finRange_succ,State.write,writeMemory,engine,ofFloat,toFloat]
  all_goals rfl

attribute [irreducible] finishRun

/-- Actual whole row, including prefix, every chunk, masked final tile and
final scalar store. Exact FP values remain symbolic through the whole proof. -/
theorem row_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (s : State α) (hb : 0<p.block) :
    ∃ final, run M (forward p flag red).surfaceBody (bindEpsilon eps s)=some final ∧
      final.mem=rowModel M p flag red (s.pids 0) eps s.mem := by
  let prepared := (prefixRun M p flag red eps s).val
  have hp := (prefixRun M p flag red eps s).property
  have hi := prefix_registers M p flag red eps s
  obtain ⟨looped,hl,hm,hr⟩ := loop_complete M p flag red (s.pids 0) eps 0 (initZero M) prepared hi hb
  let carry := (loopModel M p flag red (s.pids 0) eps 0 (prepared.mem,initZero M)).2
  let final := (finishRun M p flag red (s.pids 0) eps carry looped hr).val
  have hf := (finishRun M p flag red (s.pids 0) eps carry looped hr).property
  have hs : step M (.forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat p.cols))
      (.constNat p.block) (forwardBody p flag red)) prepared=some looped := by
    simpa [step,evalOp_unfold] using hl
  have hloop : run M [.forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat p.cols))
      (.constNat p.block) (forwardBody p flag red)] prepared=some looped := by
    simp [run,hs]
  refine ⟨final,?_,?_⟩
  · simpa [forward_decomposition,run_append,hp,run,hs,prepared] using hf
  · rw [finish_memory]
    simp only [hm,prefix_memory,carry,rowModel,prepared]

open VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms (runSchedule)

def gridModel {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (jobs : List Nat) (mem : Memory α) : Memory α :=
  jobs.foldl (fun m row => rowModel M p flag red row eps m) mem

def atRow {α : Type} (s : State α) (row : Nat) :=
  {s with pids:=fun ax => if ax=0 then row else 0}

def grid {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (s : State α) : Option (State α) :=
  runSchedule (fun row current => run M (forward p flag red).surfaceBody
    (bindEpsilon eps (atRow current row))) (List.range p.rows) s

theorem schedule_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (jobs : List Nat) (s : State α) (hb : 0<p.block) :
    ∃ final, runSchedule (fun row current => run M (forward p flag red).surfaceBody
      (bindEpsilon eps (atRow current row))) jobs s=some final ∧
      final.mem=gridModel M p flag red eps jobs s.mem := by
  induction jobs generalizing s with
  | nil => exact ⟨s,rfl,rfl⟩
  | cons row rest ih =>
    obtain ⟨next,he,hm⟩ := row_complete M p flag red eps (atRow s row) hb
    obtain ⟨final,hf,hmem⟩ := ih next
    refine ⟨final,?_,?_⟩
    · simp only [VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms.runSchedule,he,Option.bind_some]; exact hf
    · simpa only [gridModel,List.foldl_cons,hm,atRow,if_pos rfl] using hmem

theorem grid_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (s : State α) (hb : 0<p.block) :
    ∃ final, grid M p flag red eps s=some final ∧
      final.mem=gridModel M p flag red eps (List.range p.rows) s.mem :=
  schedule_complete M p flag red eps _ s hb

end
end VeriTile.Bench.Repairs.KldivOps.ActualProgram

namespace VeriTile.Bench.Repairs.KldivOps.ActualProgram
open VeriTile.Triton FP.Structural ActualTile
noncomputable section
set_option maxHeartbeats 6000000

theorem loop_frame {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps : α) (start : Nat) (data : Memory α×α) (r : RegionName) (i : Nat)
    (outside : r ≠ p.O ∨ i < row*p.cols ∨ row*p.cols+p.cols ≤ i) :
    (loopModel M p flag red row eps start data).1 r i=data.1 r i := by
  rw [loopModel]
  split
  next active =>
    rw [loop_frame M p flag red row eps (start+p.block) (advance M p flag red row start eps data) r i outside]
    apply chunk_frame M p flag red row start eps (memoryState data.1) r i
    rcases outside with hr | hr
    · exact Or.inl hr
    · right
      intro j hj
      rcases hr with hlo | hhi <;> omega
  next inactive => rfl
termination_by p.cols-start
decreasing_by omega

def Writes (p : Parameters) (red row : Nat) (r : RegionName) (i : Nat) : Prop :=
  r=p.O ∧ if red=0 then row*p.cols ≤ i ∧ i < row*p.cols+p.cols else i=row

theorem row_frame {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps : α) (mem : Memory α) (r : RegionName) (i : Nat)
    (outside : ¬Writes p red row r i) :
    rowModel M p flag red row eps mem r i=mem r i := by
  unfold rowModel
  by_cases hz : red=0
  · rw [if_pos hz]
    apply loop_frame
    by_cases hr : r=p.O
    · right
      simp [Writes,hz,hr] at outside
      omega
    · exact Or.inl hr
  · rw [if_neg hz]
    have hstore : ¬(r=p.O ∧ i=row) := by simpa [Writes,hz] using outside
    simp only [ActualProgram.writeMemory,if_neg hstore]
    have invariant : ∀ start data,
        (loopModel M p flag red row eps start data).1=data.1 := by
      intro start data
      induction h : p.cols-start using Nat.strong_induction_on generalizing start data with
      | _ n ih =>
        rw [loopModel]
        split
        next active =>
          have hn : p.cols-(start+p.block)<n := by omega
          rw [ih _ hn _ _ rfl]
          simp [advance,chunkMemory,hz,memoryState]
        next => rfl
    rw [invariant]

theorem grid_frame {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (jobs : List Nat) (mem : Memory α) (r : RegionName) (i : Nat)
    (outside : ∀ row∈jobs,¬Writes p red row r i) :
    gridModel M p flag red eps jobs mem r i=mem r i := by
  induction jobs generalizing mem with
  | nil => rfl
  | cons row rest ih =>
    change gridModel M p flag red eps rest (rowModel M p flag red row eps mem) r i=mem r i
    rw [ih _ (by intro x hx; exact outside x (by simp [hx]))]
    exact row_frame M p flag red row eps mem r i (outside row (by simp))

end
end VeriTile.Bench.Repairs.KldivOps.ActualProgram

namespace VeriTile.Bench.Repairs.KldivOps.ActualProgram
open VeriTile.Triton FP.Structural ActualTile
noncomputable section
set_option maxHeartbeats 8000000

 theorem lane_injective (p : Parameters) (row start : Nat) :
    Function.Injective (fun j : TileIndex [p.block] => row*p.cols+(start+j.1.val)) := by
  intro i j h
  dsimp only at h
  exact Prod.ext (Fin.ext (by omega)) (Subsingleton.elim _ _)

theorem chunk_value {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (eps : α) (row start col : Nat) (s : State α)
    (lo : start≤col) (hi : col<start+p.block) (active : col<p.cols) :
    chunkMemory M p flag 0 row start eps s p.O (row*p.cols+col)=
      .mk .real (scalar M flag eps ((s.mem p.Y (row*p.cols+col)).read .real)
        ((s.mem p.T (row*p.cols+col)).read .real)) := by
  inline_lets =>
    let j : TileIndex [p.block] := (⟨col-start,by omega⟩,PUnit.unit)
    have hj : start+j.1.val=col := by dsimp [j]; omega
    unfold chunkMemory
    rw [if_pos rfl,←VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory]
    have h := State.masked_scatter_readback p.O
      (fun j : TileIndex [p.block] => row*p.cols+(start+j.1.val))
      (fun j => .mk .real (lane M p flag eps row start s j))
      (fun j => start+j.1.val<p.cols) s j (by simpa only [hj] using active) (lane_injective p row start)
    simpa only [hj,lane,active,if_true] using h

theorem loop_before {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps : α) (start : Nat) (data : Memory α×α) (i : Nat)
    (before : i<row*p.cols+start) :
    (loopModel M p flag red row eps start data).1 p.O i=data.1 p.O i := by
  rw [loopModel]
  split
  next active =>
    rw [loop_before M p flag red row eps (start+p.block) (advance M p flag red row start eps data) i (by omega)]
    apply chunk_frame
    right
    intro j hj
    omega
  next => rfl
termination_by p.cols-start
decreasing_by omega

theorem loop_value {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (eps : α) (row start col : Nat) (data : Memory α×α)
    (hb : 0<p.block) (lo : start≤col) (active : col<p.cols)
    (hy : p.Y≠p.O) (ht : p.T≠p.O) :
    (loopModel M p flag 0 row eps start data).1 p.O (row*p.cols+col)=
      .mk .real (scalar M flag eps ((data.1 p.Y (row*p.cols+col)).read .real)
        ((data.1 p.T (row*p.cols+col)).read .real)) := by
  rw [loopModel,dif_pos ⟨hb,by omega⟩]
  by_cases hit : col<start+p.block
  · rw [loop_before M p flag 0 row eps (start+p.block)
      (advance M p flag 0 row start eps data) (row*p.cols+col) (by omega)]
    exact chunk_value M p flag eps row start col (memoryState data.1) lo hit active
  · rw [loop_value M p flag eps row (start+p.block) col
      (advance M p flag 0 row start eps data) hb (by omega) active hy ht]
    have fy := chunk_frame M p flag 0 row start eps (memoryState data.1) p.Y (row*p.cols+col) (Or.inl hy)
    have ft := chunk_frame M p flag 0 row start eps (memoryState data.1) p.T (row*p.cols+col) (Or.inl ht)
    change Cell.mk .real (scalar M flag eps
      ((chunkMemory M p flag 0 row start eps (memoryState data.1) p.Y (row*p.cols+col)).read .real)
      ((chunkMemory M p flag 0 row start eps (memoryState data.1) p.T (row*p.cols+col)).read .real))=_
    rw [fy,ft]
    rfl
termination_by p.cols-start
decreasing_by omega

theorem row_value {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (eps : α) (row col : Nat) (mem : Memory α) (hb : 0<p.block) (hc : col<p.cols)
    (hy : p.Y≠p.O) (ht : p.T≠p.O) :
    rowModel M p flag 0 row eps mem p.O (row*p.cols+col)=
      .mk .real (scalar M flag eps ((mem p.Y (row*p.cols+col)).read .real)
        ((mem p.T (row*p.cols+col)).read .real)) := by
  exact loop_value M p flag eps row 0 col (mem,initZero M) hb (by omega) hc hy ht

theorem coordinate_row (cols row col other : Nat) (hc : col<cols)
    (lo : other*cols≤row*cols+col) (hi : row*cols+col<other*cols+cols) : other=row := by
  by_contra neq
  rcases lt_or_gt_of_ne neq with lt | gt
  · have hm := Nat.mul_le_mul_right cols (show other+1≤row by omega)
    simp only [Nat.add_mul,Nat.one_mul] at hm
    omega
  · have hm := Nat.mul_le_mul_right cols (show row+1≤other by omega)
    simp only [Nat.add_mul,Nat.one_mul] at hm
    omega

theorem grid_value {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (eps : α) (jobs : List Nat) (mem : Memory α) (row col : Nat)
    (member : row∈jobs) (hb : 0<p.block) (hc : col<p.cols)
    (hy : p.Y≠p.O) (ht : p.T≠p.O) :
    gridModel M p flag 0 eps jobs mem p.O (row*p.cols+col)=
      .mk .real (scalar M flag eps ((mem p.Y (row*p.cols+col)).read .real)
        ((mem p.T (row*p.cols+col)).read .real)) := by
  induction jobs generalizing mem with
  | nil => simp at member
  | cons first rest ih =>
    change gridModel M p flag 0 eps rest (rowModel M p flag 0 first eps mem) p.O (row*p.cols+col)=_
    by_cases later : row∈rest
    · rw [ih _ later]
      have fy := row_frame M p flag 0 first eps mem p.Y (row*p.cols+col) (by simp [Writes,hy])
      have ft := row_frame M p flag 0 first eps mem p.T (row*p.cols+col) (by simp [Writes,ht])
      rw [fy,ft]
    · have eq : row=first := by simpa only [List.mem_cons,later,or_false] using member
      subst first
      rw [grid_frame M p flag 0 eps rest _ p.O (row*p.cols+col) (by
        intro other ho hw
        have hh : other*p.cols≤row*p.cols+col ∧ row*p.cols+col<other*p.cols+p.cols := by simpa [Writes] using hw
        have he := coordinate_row p.cols row col other hc hh.1 hh.2
        exact later (he ▸ ho))]
      exact row_value M p flag eps row col mem hb hc hy ht

end
end VeriTile.Bench.Repairs.KldivOps.ActualProgram

namespace VeriTile.Bench.Repairs.KldivOps.ActualFPGraph
open VeriTile.Triton FP.Structural
open ActualProgram ActualTile
noncomputable section
set_option maxHeartbeats 6000000

/-- Ordered FP32 vector reduction, with an explicit zero in every inactive
lane. This is a local reduction port, not a reassociated scalar sum. -/
def block (M : Algebra α) (cols width : Nat) (flag : Bool) (eps : α)
    (prediction target : Nat→α) (start : Nat) : α :=
  M.reduceSum (some .fp32) ⟨0,by simp⟩ Bool.false
    (fun j : TileIndex [width] => if start+j.1.val<cols then
      scalar M flag eps (prediction (start+j.1.val)) (target (start+j.1.val)) else zero M) PUnit.unit

def accumulate (M : Algebra α) (cols width : Nat) (flag : Bool) (eps : α)
    (prediction target : Nat→α) (start : Nat) (carry : α) : α :=
  if h : 0<width ∧ start<cols then
    accumulate M cols width flag eps prediction target (start+width)
      (M.binary (some .fp32) .real .add carry (block M cols width flag eps prediction target start))
  else carry
termination_by cols-start
decreasing_by omega

def row (M : Algebra α) (cols width : Nat) (flag : Bool) (eps : α)
    (prediction target : Nat→α) : α :=
  M.cast (some .fp32) .real .real (accumulate M cols width flag eps prediction target 0 (initZero M))

theorem block_binding {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (eps : α) (row start : Nat) (mem : Memory α) :
    chunkSum M p flag eps row start (memoryState mem)=block M p.cols p.block flag eps
      (fun i => (mem p.Y (row*p.cols+i)).read .real)
      (fun i => (mem p.T (row*p.cols+i)).read .real) start := by
  unfold chunkSum block
  congr 1
  funext j
  by_cases active : start+j.1.val<p.cols <;> simp [active,lane,memoryState]

theorem loop_binding {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red row : Nat) (eps : α) (start : Nat) (mem : Memory α) (carry : α) (hr : red≠0) :
    loopModel M p flag red row eps start (mem,carry)=
      (mem,accumulate M p.cols p.block flag eps
        (fun i => (mem p.Y (row*p.cols+i)).read .real)
        (fun i => (mem p.T (row*p.cols+i)).read .real) start carry) := by
  rw [loopModel,accumulate]
  split
  next active =>
    simp only [advance,chunkMemory,hr,if_false,nextCarry]
    rw [show chunkSum M p flag eps row start (memoryState mem)=_ from block_binding M p flag eps row start mem]
    exact loop_binding M p flag red row eps (start+p.block) mem _ hr
  next inactive => rfl
termination_by p.cols-start
decreasing_by omega

theorem row_binding {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red rowId : Nat) (eps : α) (mem : Memory α) (hr : red≠0) :
    rowModel M p flag red rowId eps mem p.O rowId=
      .mk .real (row M p.cols p.block flag eps
        (fun i => (mem p.Y (rowId*p.cols+i)).read .real)
        (fun i => (mem p.T (rowId*p.cols+i)).read .real)) := by
  unfold rowModel
  rw [if_neg hr,loop_binding M p flag red rowId eps 0 mem (initZero M) hr]
  simp [writeMemory,row]

theorem grid_binding {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (red : Nat) (eps : α) (jobs : List Nat) (mem : Memory α) (rowId : Nat) (member : rowId∈jobs)
    (hr : red≠0) (hy : p.Y≠p.O) (ht : p.T≠p.O) :
    gridModel M p flag red eps jobs mem p.O rowId=
      .mk .real (row M p.cols p.block flag eps
        (fun i => (mem p.Y (rowId*p.cols+i)).read .real)
        (fun i => (mem p.T (rowId*p.cols+i)).read .real)) := by
  induction jobs generalizing mem with
  | nil => simp at member
  | cons first rest ih =>
    change gridModel M p flag red eps rest (rowModel M p flag red first eps mem) p.O rowId=_
    by_cases later : rowId∈rest
    · rw [ih _ later]
      congr 2
      · funext i
        rw [row_frame M p flag red first eps mem p.Y (rowId*p.cols+i) (by simp [Writes,hy])]
      · funext i
        rw [row_frame M p flag red first eps mem p.T (rowId*p.cols+i) (by simp [Writes,ht])]
    · have eq : rowId=first := by simpa only [List.mem_cons,later,or_false] using member
      subst first
      rw [grid_frame M p flag red eps rest _ p.O rowId (by
        intro other ho hw
        have eq : rowId=other := by simpa [Writes,hr] using hw
        exact later (eq ▸ ho))]
      exact row_binding M p flag red rowId eps mem hr

theorem block_congr (M : Algebra α) (cols width : Nat) (flag : Bool) (eps : α)
    (y₁ t₁ y₂ t₂ : Nat→α) (start : Nat)
    (hy : ∀ i,i<cols → y₁ i=y₂ i) (ht : ∀ i,i<cols → t₁ i=t₂ i) :
    block M cols width flag eps y₁ t₁ start=block M cols width flag eps y₂ t₂ start := by
  unfold block
  congr 1
  funext j
  split
  next active => rw [hy _ active,ht _ active]
  next => rfl

theorem accumulate_congr (M : Algebra α) (cols width : Nat) (flag : Bool) (eps : α)
    (y₁ t₁ y₂ t₂ : Nat→α) (start : Nat) (carry : α)
    (hy : ∀ i,i<cols → y₁ i=y₂ i) (ht : ∀ i,i<cols → t₁ i=t₂ i) :
    accumulate M cols width flag eps y₁ t₁ start carry=accumulate M cols width flag eps y₂ t₂ start carry := by
  conv_lhs => rw [accumulate]
  conv_rhs => rw [accumulate]
  split
  next active =>
    rw [block_congr M cols width flag eps y₁ t₁ y₂ t₂ start hy ht]
    exact accumulate_congr M cols width flag eps y₁ t₁ y₂ t₂ (start+width) _ hy ht
  next inactive => rfl
termination_by cols-start
decreasing_by omega

#specNonCircular row avoiding [ActualProgram.grid,ActualProgram.gridModel,ActualProgram.loopModel]
end
end VeriTile.Bench.Repairs.KldivOps.ActualFPGraph

namespace VeriTile.Bench.Repairs.KldivOps.ActualSafetyForward
open VeriTile Triton FP.Structural FP.ProfiledRewrite Safety
noncomputable section
set_option maxHeartbeats 400000
set_option maxRecDepth 18000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

abbrev f0 := @SafetyBackward.b0
abbrev f1 := @SafetyBackward.b1
abbrev f2 := @SafetyBackward.b2

def command (p : Parameters) (flag : Bool) (red i : Nat) : ComputeStmt :=
  (forwardBody p flag red).getD i (.effectMarker "")
def raw (M : Algebra α) (p : Parameters) (s : State α) (r : RegionName)
    (row start : Nat) (j : TileIndex [p.block]) : α :=
  if start+j.1.val<p.cols then (s.mem r (row*p.cols+(start+j.1.val))).read .real
  else ActualTile.zero M

def f3 (M : Algebra α) (p : Parameters) (s : State α) (row start : Nat) :=
  (f2 p s start).setReg "y" .real [p.block] (fun j => M.fp32Load (raw M p s p.Y row start j))
def f4 (M : Algebra α) (p : Parameters) (s : State α) (row start : Nat) :=
  (f3 M p s row start).setReg "y_true" .real [p.block] (fun j => M.fp32Load (raw M p s p.T row start j))
def f5 (M : Algebra α) (p : Parameters) (flag : Bool) (eps : α)
    (s : State α) (row start : Nat) :=
  (f4 M p s row start).setReg "loss" .real [p.block]
    (fun j => ActualTile.scalar M flag eps (raw M p s p.Y row start j) (raw M p s p.T row start j))

theorem step0 (M : Algebra α) (p : Parameters) (flag : Bool) (red row start : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s) :
    step M (command p flag red 0) (f0 s start)=some (f1 p s start) := by
  cases flag
  all_goals simp only [command,forwardBody,forwardTemplateBody,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,epsilonLoss,
    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    List.take,List.drop,List.nil_append,List.cons_append,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,
    f0,f1,f2,SafetyBackward.b0,SafetyBackward.b1,SafetyBackward.b2,f3,f4,f5,raw,ActualTile.scalar,ActualTile.zero,ofFloat,toFloat,FloatDType.toTileDType,id_eq,Function.comp_apply,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,ActualTile.active_int,h.y,h.t,h.o,h.base,h.epsilon,h.sum,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals rfl

theorem step1 (M : Algebra α) (p : Parameters) (flag : Bool) (red row start : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s) :
    step M (command p flag red 1) (f1 p s start)=some (f2 p s start) := by
  cases flag
  all_goals simp only [command,forwardBody,forwardTemplateBody,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,epsilonLoss,
    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    List.take,List.drop,List.nil_append,List.cons_append,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,
    f0,f1,f2,SafetyBackward.b0,SafetyBackward.b1,SafetyBackward.b2,f3,f4,f5,raw,ActualTile.scalar,ActualTile.zero,ofFloat,toFloat,FloatDType.toTileDType,id_eq,Function.comp_apply,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,ActualTile.active_int,h.y,h.t,h.o,h.base,h.epsilon,h.sum,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals
    change some ((f1 p s start).setReg "mask" .bool [p.block]
      (FP.Structural.bop (fun a b : Int => decide (a<b)) .scalarR
        (fun j => ((start+j.1.val:Nat):Int)) (fun _ => (p.cols:Int)))) =
      some ((f1 p s start).setReg "mask" .bool [p.block]
        (fun j => decide (start+j.1.val<p.cols)))
    congr 2
    funext j
    simp only [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Int.ofNat_lt]

theorem step2 (M : Algebra α) (p : Parameters) (flag : Bool) (red row start : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s) :
    step M (command p flag red 2) (f2 p s start)=some (f3 M p s row start) := by
  cases flag
  all_goals simp only [command,forwardBody,forwardTemplateBody,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,epsilonLoss,
    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    List.take,List.drop,List.nil_append,List.cons_append,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,
    f0,f1,f2,SafetyBackward.b0,SafetyBackward.b1,SafetyBackward.b2,f3,f4,f5,raw,ActualTile.scalar,ActualTile.zero,ofFloat,toFloat,FloatDType.toTileDType,id_eq,Function.comp_apply,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,ActualTile.active_int,h.y,h.t,h.o,h.base,h.epsilon,h.sum,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals rfl

theorem step3 (M : Algebra α) (p : Parameters) (flag : Bool) (red row start : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s) :
    step M (command p flag red 3) (f3 M p s row start)=some (f4 M p s row start) := by
  cases flag
  all_goals simp only [command,forwardBody,forwardTemplateBody,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,epsilonLoss,
    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    List.take,List.drop,List.nil_append,List.cons_append,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,
    f0,f1,f2,SafetyBackward.b0,SafetyBackward.b1,SafetyBackward.b2,f3,f4,f5,raw,ActualTile.scalar,ActualTile.zero,ofFloat,toFloat,FloatDType.toTileDType,id_eq,Function.comp_apply,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,ActualTile.active_int,h.y,h.t,h.o,h.base,h.epsilon,h.sum,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals rfl

theorem step4 (M : Algebra α) (p : Parameters) (flag : Bool) (red row start : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s) :
    step M (command p flag red 4) (f4 M p s row start)=some (f5 M p flag eps s row start) := by
  cases flag
  all_goals simp only [command,forwardBody,forwardTemplateBody,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,epsilonLoss,
    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    List.take,List.drop,List.nil_append,List.cons_append,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,
    f0,f1,f2,SafetyBackward.b0,SafetyBackward.b1,SafetyBackward.b2,f3,f4,f5,raw,ActualTile.scalar,ActualTile.zero,ofFloat,toFloat,FloatDType.toTileDType,id_eq,Function.comp_apply,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,ActualTile.active_int,h.y,h.t,h.o,h.base,h.epsilon,h.sum,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals simp [run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,State.setReg,numeric,ofFloat,toFloat,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,h.epsilon]
  all_goals rfl

end
end VeriTile.Bench.Repairs.KldivOps.ActualSafetyForward

namespace VeriTile.Bench.Repairs.KldivOps.ActualSafetyForward
open VeriTile Triton FP.Structural FP.ProfiledRewrite Safety
noncomputable section
set_option maxHeartbeats 160000
set_option maxRecDepth 18000
set_option linter.unusedSimpArgs false
attribute [local irreducible] ActualTile.chunkRun ActualTile.prefixRun
variable {α : Type} [Inhabited α]

theorem body_commands (p : Parameters) (flag : Bool) (red : Nat) : forwardBody p flag red =
    [command p flag red 0,command p flag red 1,command p flag red 2,
      command p flag red 3,command p flag red 4,command p flag red 5] := by
  cases flag <;> rfl

theorem chunk_safe (M : Algebra α) (p : Parameters) (flag : Bool) (red row start : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s) (bounds : RegionName → Nat)
    (hy : ∀ j : Fin p.block,start+j.val<p.cols → row*p.cols+(start+j.val)<bounds p.Y)
    (ht : ∀ j : Fin p.block,start+j.val<p.cols → row*p.cols+(start+j.val)<bounds p.T)
    (ho : red=0 → ∀ j : Fin p.block,start+j.val<p.cols → row*p.cols+(start+j.val)<bounds p.O) :
    traceSafeList M bounds (forwardBody p flag red) (f0 s start) := by
  rw [body_commands]
  refine traceSafeList_cons_of_step ?_ (step0 M p flag red row start eps carry s h)
    (traceSafeList_cons_of_step ?_ (step1 M p flag red row start eps carry s h)
      (traceSafeList_cons_of_step ?_ (step2 M p flag red row start eps carry s h)
        (traceSafeList_cons_of_step ?_ (step3 M p flag red row start eps carry s h)
          (traceSafeList_cons_of_step ?_ (step4 M p flag red row start eps carry s h)
            (traceSafeList_cons_intro ?_ (by intro t _;exact traceSafeList_nil _ _ _))))))
  all_goals cases flag
  all_goals simp only [command,forwardBody,forwardTemplateBody,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,epsilonLoss,
    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    List.take,List.drop,List.nil_append,List.cons_append,
    stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,safeAddress_unfold,
    safeMask_unfold,addressSafe_unfold,maskActive_unfold,precisionContext,
    evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    f0,f1,f2,SafetyBackward.b0,SafetyBackward.b1,SafetyBackward.b2,f3,f4,f5,State.setReg,
    h.y,h.t,h.o,h.base,h.epsilon,h.sum,
    numeric,numericLt,numericEq,natLt,FP.Structural.bop,Region.cast,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,Bool.false_eq_true,Bool.true_eq,
    Option.some.injEq,forall_eq,forall_eq',exists_eq_left,exists_eq_left',true_and,and_true,
    Broadcast.leftIndex,Broadcast.rightIndex,←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt]
  all_goals try simp only [Bool.not_false,Bool.not_true,ite_true,ite_false]
  all_goals first | exact fun (j : TileIndex [p.block]) hj => hy j.1 hj | exact fun (j : TileIndex [p.block]) hj => ht j.1 hj | skip
  all_goals by_cases hr : red=0
  all_goals try simp only [hr,ite_true,ite_false]
  all_goals solve
    | (apply SafetyBackward.pure_trace
       intro cmd member state
       simp only [List.mem_cons,List.not_mem_nil,or_false] at member
       subst cmd
       simp [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,precisionContext])
    | (apply SafetyBackward.pure_trace
       intro cmd member state
       simp only [List.mem_cons,List.not_mem_nil,or_false] at member
       rcases member with rfl | rfl
       all_goals simp [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
         precisionContext])
    | (apply traceSafeList_cons_intro
       · simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,safeAddress_unfold,
           safeMask_unfold,addressSafe_unfold,maskActive_unfold,precisionContext,
           evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
           State.setReg,h.o,hr,ite_true,ite_false,
           ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
           decide_eq_true_eq,dite_true,dite_false,
           Option.some.injEq,forall_eq,forall_eq',exists_eq_left,exists_eq_left',true_and,and_true,
           FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
           ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt]
         exact fun j hj => ho hr j.1 hj
       · intro t _;exact traceSafeList_nil _ _ _)

 theorem prefix_safe (M : Algebra α) (p : Parameters) (flag : Bool) (red : Nat)
    (bounds : RegionName → Nat) (s : State α) :
    traceSafeList M bounds (forwardPrefix p flag red) s := by
  apply SafetyBackward.pure_trace
  intro cmd member state
  cases flag
  all_goals simp only [forwardPrefix,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,ComputeKernel.surfaceBody,List.take,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    List.mem_cons,List.not_mem_nil,or_false] at member
  all_goals rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    precisionContext,and_true]

theorem range_safe (M : Algebra α) (p : Parameters) (flag : Bool) (red row start : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s) (positive : 0<p.block)
    (bounds : RegionName → Nat)
    (hy : ∀ col,col<p.cols → row*p.cols+col<bounds p.Y)
    (ht : ∀ col,col<p.cols → row*p.cols+col<bounds p.T)
    (ho : red=0 → ∀ col,col<p.cols → row*p.cols+col<bounds p.O) :
    rangeIntSafe M bounds "i" (start:Int) (p.cols:Int) p.block (forwardBody p flag red) s := by
  by_cases active : start<p.cols
  · rw [rangeIntSafe_unfold,if_neg (Nat.ne_of_gt positive),if_pos (by exact_mod_cast active)]
    refine ⟨chunk_safe M p flag red row start eps carry s h bounds
      (fun j hj => hy _ hj) (fun j hj => ht _ hj) (fun hr j hj => ho hr _ hj),?_⟩
    rw [(ActualTile.chunkRun M p flag red row start eps carry s h).property]
    simp only [←Int.natCast_add]
    exact range_safe M p flag red row (start+p.block) eps _ _
      (ActualTile.chunk_registers M p flag red row start eps carry s h) positive bounds hy ht ho
  · rw [rangeIntSafe_unfold,if_neg (Nat.ne_of_gt positive),if_neg (by exact_mod_cast active)]
    trivial
termination_by p.cols-start
decreasing_by omega

/-- The reduced path stores once after all chunks; zero columns still reaches
this scalar store. -/
theorem finish_safe (M : Algebra α) (p : Parameters) (flag : Bool) (red row : Nat)
    (eps carry : α) (s : State α) (h : ActualTile.Registers p red row eps carry s)
    (bounds : RegionName → Nat) (ho : red≠0 → row<bounds p.O) :
    traceSafeList M bounds (forwardFinish p flag red) s := by
  cases flag <;> by_cases hr : red=0
  all_goals simp only [forwardFinish,forwardTemplate,KernelDSL.forward,KernelDSL.forwardDefault,_kldiv_kernel_forwardKernel,_kldiv_kernel_forward_index_commutedKernel,KernelDSL.forwardLog,ComputeKernel.surfaceBody,List.drop,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false]
  all_goals apply traceSafeList_cons_intro
  all_goals try (intro final _;exact traceSafeList_nil _ _ _)
  all_goals simp only [stepSafe_unfold,safeOp_unfold,evalOp_unfold,Option.bind_eq_bind,
    Option.pure_def,Option.bind,numericEq,natLt,FP.Structural.bop,
    engine,Algebra.withDefaultPrecision,resolvePrecision,Broadcast.leftIndex,Broadcast.rightIndex,
    Bool.not_eq_true',decide_eq_false_iff_not,hr,decide_true,decide_false,Bool.not_true,Bool.not_false,Bool.false_eq_true,Bool.true_eq,
    ite_true,ite_false,true_and]
  all_goals apply traceSafeList_cons_intro
  all_goals try (intro final _;exact traceSafeList_nil _ _ _)
  all_goals simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,safeAddress_unfold,
    safeMask_unfold,addressSafe_unfold,maskActive_unfold,precisionContext,
    evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,h.o,
    hr,ite_false,Nat.mul_one,Option.some.injEq,forall_eq,forall_eq',true_and,and_true]
  all_goals exact fun _ _ => ho hr

/-- Safety follows the same prefix, every signed-loop iteration, and the final
row store as the complete source execution theorem. -/
theorem source_safe (M : Algebra α) (p : Parameters) (flag : Bool) (red : Nat)
    (eps : α) (s : State α) (positive : 0<p.block) (bounds : RegionName → Nat)
    (hy : ∀ col,col<p.cols → s.pids 0*p.cols+col<bounds p.Y)
    (ht : ∀ col,col<p.cols → s.pids 0*p.cols+col<bounds p.T)
    (ho : red=0 → ∀ col,col<p.cols → s.pids 0*p.cols+col<bounds p.O)
    (hs : red≠0 → s.pids 0<bounds p.O) :
    FP.Structural.TraceSafe M bounds (KernelDSL.forward p flag red) (ActualTile.bindEpsilon eps s) := by
  rw [KernelDSL.forward_eq]
  unfold FP.Structural.TraceSafe
  rw [forward_decomposition]
  simp only [List.append_assoc,List.singleton_append]
  rw [traceSafeList_append]
  refine ⟨prefix_safe M p flag red bounds _,?_⟩
  intro prepared executed
  have same : prepared=(ActualTile.prefixRun M p flag red eps s).val :=
    Option.some.inj (executed.symm.trans (ActualTile.prefixRun M p flag red eps s).property)
  subst prepared
  have ready := ActualTile.prefix_registers M p flag red eps s
  obtain ⟨looped,ran,_,registers⟩ := ActualProgram.loop_complete M p flag red (s.pids 0) eps 0
    (ActualTile.initZero M) _ ready positive
  have stepRun : step M (.forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat p.cols))
      (.constNat p.block) (forwardBody p flag red)) (ActualTile.prefixRun M p flag red eps s).val=some looped := by
    simpa only [step,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind] using ran
  refine traceSafeList_cons_of_step ?_ stepRun
    (finish_safe M p flag red (s.pids 0) eps _ looped registers bounds hs)
  simp only [stepSafe_unfold,safeOp_unfold,evalOp_unfold,Option.bind_eq_bind,
    Option.pure_def,Option.bind,true_and]
  exact range_safe M p flag red (s.pids 0) 0 eps (ActualTile.initZero M) _ ready positive bounds hy ht ho

#axiomsClean source_safe
end
end VeriTile.Bench.Repairs.KldivOps.ActualSafetyForward


namespace VeriTile.Bench.Repairs.KldivOps.ActualForwardPair
open VeriTile Triton FP.Structural Safety
open VeriTile.Bench.TritonBenchG.KldivOps.FPProof
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 24000
variable {α : Type} [Inhabited α]
private theorem row_step {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (name : RegName) (R : RegionName) (stride : Nat) :
    step M (rowPointer Bool.false name R stride) s =
      step M (rowPointer Bool.true name R stride) s := by
  cases hp : s.regs .int [] "pid"
  all_goals simp [rowPointer,step,evalExpr,evalOp_unfold,Option.bind,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,hp,Int.mul_comm]

theorem forward_prefix_run {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (Y T O : RegionName) (sy st so N : Nat) (after : List ComputeStmt) :
    run M (VeriTile.Bench.TritonBenchG.KldivOps.FPProof.forwardPrefix Bool.false Y T O sy st so N ++ after) s =
      run M (VeriTile.Bench.TritonBenchG.KldivOps.FPProof.forwardPrefix Bool.true Y T O sy st so N ++ after) s := by
  rw [run_append, run_append]
  apply congrArg (fun (result : Option (State α)) => result.bind (run M after))
  simp only [VeriTile.Bench.TritonBenchG.KldivOps.FPProof.forwardPrefix, run, row_step]

theorem forward_run (M : Algebra α) (p : Parameters) (flag : Bool) (red : Nat) (s : State α) :
    run M (KernelDSL.forwardCandidate p flag red).surfaceBody s =
      run M (KernelDSL.forward p flag red).surfaceBody s := by
  conv_lhs => rw [show (KernelDSL.forwardCandidate p flag red).surfaceBody = _ from
    SourcePair.forward_decomposition p flag Bool.true red]
  conv_rhs => rw [show (KernelDSL.forward p flag red).surfaceBody = _ from
    SourcePair.forward_decomposition p flag Bool.false red]
  exact (forward_prefix_run M s _ _ _ _ _ _ _ _).symm

private theorem pure_trace (M : Algebra α) (bounds : RegionName → Nat)
    (code : List ComputeStmt) (safe : ∀ cmd ∈ code, ∀ s, stepSafe M bounds cmd s)
    (s : State α) : traceSafeList M bounds code s := by
  induction code generalizing s with
  | nil => exact traceSafeList_nil _ _ _
  | cons cmd rest ih =>
    apply traceSafeList_cons_intro (safe cmd (by simp) s)
    intro t _
    exact ih (fun next h => safe next (by simp [h])) t

private theorem prefix_safe (M : Algebra α) (bounds : RegionName → Nat)
    (Y T O : RegionName) (sy st so N : Nat) (v : Bool) (s : State α) :
    traceSafeList M bounds (VeriTile.Bench.TritonBenchG.KldivOps.FPProof.forwardPrefix v Y T O sy st so N) s ∧
      traceSafeList M bounds (VeriTile.Bench.TritonBenchG.KldivOps.FPProof.backwardPrefix v T O st so N) s := by
  constructor
  all_goals apply pure_trace <;> intro cmd member before
  all_goals simp only [VeriTile.Bench.TritonBenchG.KldivOps.FPProof.forwardPrefix,
    VeriTile.Bench.TritonBenchG.KldivOps.FPProof.backwardPrefix,
    List.mem_cons,List.not_mem_nil,or_false] at member
  · rcases member with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals cases v <;> simp [VeriTile.Bench.TritonBenchG.KldivOps.FPProof.rowPointer,
      VeriTile.Bench.TritonBenchG.KldivOps.FPProof.integerArgument,
      stepSafe_unfold,safeExpr_unfold,safeOp_unfold]
  · rcases member with rfl|rfl|rfl|rfl|rfl|rfl
    all_goals cases v <;> simp [VeriTile.Bench.TritonBenchG.KldivOps.FPProof.rowPointer,
      VeriTile.Bench.TritonBenchG.KldivOps.FPProof.integerArgument,
      stepSafe_unfold,safeExpr_unfold,safeOp_unfold]

theorem forward_safe (M : Algebra α) (p : Parameters) (flag : Bool) (red : Nat)
    (bounds : RegionName → Nat) (s : State α) :
    TraceSafe M bounds (KernelDSL.forwardCandidate p flag red) s ↔
      TraceSafe M bounds (KernelDSL.forward p flag red) s := by
  unfold TraceSafe
  conv_lhs => rw [show (KernelDSL.forwardCandidate p flag red).surfaceBody = _ from
    SourcePair.forward_decomposition p flag Bool.true red]
  conv_rhs => rw [show (KernelDSL.forward p flag red).surfaceBody = _ from
    SourcePair.forward_decomposition p flag Bool.false red]
  rw [traceSafeList_append,traceSafeList_append]
  have runs := forward_prefix_run M s p.Y p.T p.O p.cols p.cols (if red=0 then p.cols else 1) p.cols []
  simp only [List.append_nil] at runs
  simp only [(prefix_safe M bounds p.Y p.T p.O p.cols p.cols (if red=0 then p.cols else 1) p.cols Bool.true s).1,
    (prefix_safe M bounds p.Y p.T p.O p.cols p.cols (if red=0 then p.cols else 1) p.cols Bool.false s).1,
    true_and,runs]


end
end VeriTile.Bench.Repairs.KldivOps.ActualForwardPair
