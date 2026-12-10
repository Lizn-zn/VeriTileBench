import bench.tritonbench_g.kldiv_ops.FPEquiv
import bench.tritonbench_g.kldiv_ops.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.KldivOps.ActualBackward
open VeriTile.Triton FP.Structural FP.ProfiledRewrite
open Program (Memory memoryState writeMemory atRow)
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def backwardPrefix (p : Parameters) (flag : Bool) := (backward p flag).surfaceBody.take 8

def body (p : Parameters) (flag : Bool) : List ComputeStmt :=
  match ((backward p flag).surfaceBody[8]? : Option ComputeStmt) with
  | some (ComputeStmt.forRangeInt _ _ _ _ statements) => statements
  | _ => []

structure Registers {α : Type} (p : Parameters) (row : Nat) (s : State α) : Prop where
  target : s.regs .ptr [] "target_ptr"=some (fun _ => (p.T,row*p.cols))
  output : s.regs .ptr [] "new_grads_ptr"=some (fun _ => (p.O,row*p.cols))

def scalar (M : Algebra α) (flag : Bool) (target : α) : α :=
  if flag then M.unary (some .fp32) (.neg .real) (M.unary (some .fp32) .exp (M.fp32Load target))
  else M.binary (some .fp32) .real .mul (M.fp32Load target) (M.literal (some .fp32) .real (-1))

def prefixRun {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) :
    {t : State α // run M (backwardPrefix p flag) s=some t} := by
  cases flag
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [backwardPrefix,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
      VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
      VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
      VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
      State.setReg,numeric,numericLt,natLt,FP.Structural.bop,Region.cast]
    rfl

theorem prefix_registers {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) :
    Registers p (s.pids 0) (prefixRun M p flag s).val := by
  cases flag <;> constructor <;> simp [prefixRun,State.setReg,FP.Structural.bop,Region.cast,Int.toNat_mul]
  all_goals funext i; simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]

def chunkRun {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (s : State α) (h : Registers p row s) :
    {t : State α // run M (body p flag)
      (s.setReg "i" .int [] (fun _ => (start : Int)))=some t} := by
  cases flag
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp [body,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
      VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
      VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
      VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
      State.setReg,numeric,numericLt,natLt,FP.Structural.bop,store,Region.cast,h.target,h.output]
    rfl

def chunkMemory {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (mem : Memory α) : Memory α :=
  (TileShape.allIndices [p.block]).foldl (fun current j =>
    if start+j.1.val<p.cols then writeMemory current p.O (row*p.cols+(start+j.1.val))
      (.mk .real (scalar M flag ((mem p.T (row*p.cols+(start+j.1.val))).read .real)))
    else current) mem

theorem chunk_memory {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (s : State α) (h : Registers p row s) :
    (chunkRun M p flag row start s h).val.mem=chunkMemory M p flag row start s.mem := by
  cases flag
  all_goals
    simp [chunkRun,chunkMemory,scalar,writeMemory,Tile.zero,
      VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
      State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
      TileShape.dropInsertedIndex,Int.toNat_add,Tile.active_int,ofFloat,toFloat,engine,
      Algebra.withDefaultPrecision,resolvePrecision]
  all_goals norm_num
  all_goals
    congr 1
    funext current j
    by_cases active : start+j.1.val<p.cols
    all_goals simp [active,Program.writeMemory]
    all_goals rfl

theorem chunk_registers {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (s : State α) (h : Registers p row s) :
    Registers p row (chunkRun M p flag row start s h).val := by
  cases flag <;> constructor
  all_goals simp [chunkRun,Tile.masked_regs,State.setReg,h.target,h.output]

attribute [irreducible] chunkRun prefixRun


def loopModel {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (mem : Memory α) : Memory α :=
  if h : 0<p.block ∧ start<p.cols then
    loopModel M p flag row (start+p.block) (chunkMemory M p flag row start mem)
  else mem
termination_by p.cols-start
decreasing_by omega

theorem loop_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (s : State α) (h : Registers p row s) (hb : 0<p.block) :
    ∃ final, rangeInt M "i" (start : Int) (p.cols : Int) p.block (body p flag) s=some final ∧
      final.mem=loopModel M p flag row start s.mem ∧ Registers p row final := by
  by_cases active : start<p.cols
  · let next := (chunkRun M p flag row start s h).val
    have he := (chunkRun M p flag row start s h).property
    have hm := chunk_memory M p flag row start s h
    have hr := chunk_registers M p flag row start s h
    obtain ⟨final,hf,hmem,hregs⟩ := loop_complete M p flag row (start+p.block) next hr hb
    refine ⟨final,?_,?_,hregs⟩
    · rw [rangeInt,if_neg (by omega),if_pos (by exact_mod_cast active),he]
      simpa only [Option.bind_some,←Int.natCast_add] using hf
    · rw [loopModel,dif_pos ⟨hb,active⟩]
      simpa only [next,hm] using hmem
  · refine ⟨s,?_,?_,h⟩
    · rw [rangeInt,if_neg (by omega),if_neg (by exact_mod_cast active)]
    · rw [loopModel,dif_neg (by tauto)]
termination_by p.cols-start
decreasing_by omega

theorem source_decomposition (p : Parameters) (flag : Bool) :
    (backward p flag).surfaceBody=backwardPrefix p flag ++
      [.forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat p.cols)) (.constNat p.block) (body p flag)] := by
  cases flag <;> rfl

theorem row_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (s : State α) (hb : 0<p.block) :
    ∃ final, run M (backward p flag).surfaceBody s=some final ∧
      final.mem=loopModel M p flag (s.pids 0) 0 s.mem := by
  let prepared := (prefixRun M p flag s).val
  have hp := (prefixRun M p flag s).property
  have hi := prefix_registers M p flag s
  have hpMem : prepared.mem=s.mem := by cases flag <;> unfold prepared prefixRun <;> rfl
  obtain ⟨final,he,hm,hr⟩ := loop_complete M p flag (s.pids 0) 0 prepared hi hb
  have hs : step M (.forRangeInt "i" (.constInt 0) (.castNatToInt (.constNat p.cols))
      (.constNat p.block) (body p flag)) prepared=some final := by
    simpa [step,evalOp_unfold] using he
  refine ⟨final,?_,?_⟩
  · rw [source_decomposition,run_append,hp]
    simpa [run,hs,prepared]
  · simpa only [hpMem] using hm

open VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms (runSchedule)

def gridModel {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (jobs : List Nat) (mem : Memory α) : Memory α :=
  jobs.foldl (fun current row => loopModel M p flag row 0 current) mem

def grid {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (s : State α) : Option (State α) :=
  runSchedule (fun row current => run M (backward p flag).surfaceBody (atRow current row))
    (List.range p.rows) s

theorem schedule_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (jobs : List Nat) (s : State α) (hb : 0<p.block) :
    ∃ final, runSchedule (fun row current => run M (backward p flag).surfaceBody
      (atRow current row)) jobs s=some final ∧ final.mem=gridModel M p flag jobs s.mem := by
  induction jobs generalizing s with
  | nil => exact ⟨s,rfl,rfl⟩
  | cons row rest ih =>
    obtain ⟨next,he,hm⟩ := row_complete M p flag (atRow s row) hb
    obtain ⟨final,hf,hmem⟩ := ih next
    refine ⟨final,?_,?_⟩
    · simp only [VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms.runSchedule,he,Option.bind_some]; exact hf
    · simpa only [gridModel,List.foldl_cons,hm,atRow,if_pos rfl] using hmem

theorem grid_complete {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (s : State α) (hb : 0<p.block) :
    ∃ final, grid M p flag s=some final ∧ final.mem=gridModel M p flag (List.range p.rows) s.mem :=
  schedule_complete M p flag _ s hb

end
end VeriTile.Bench.Repairs.KldivOps.ActualBackward

namespace VeriTile.Bench.Repairs.KldivOps.ActualBackward
open VeriTile.Triton FP.Structural
open Program (Memory memoryState writeMemory)
noncomputable section
set_option maxHeartbeats 8000000

 theorem chunk_value {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start col : Nat) (mem : Memory α)
    (lo : start≤col) (hi : col<start+p.block) (active : col<p.cols) :
    chunkMemory M p flag row start mem p.O (row*p.cols+col)=
      .mk .real (scalar M flag ((mem p.T (row*p.cols+col)).read .real)) := by
   inline_lets =>
    let j : TileIndex [p.block] := (⟨col-start,by omega⟩,PUnit.unit)
    have hj : start+j.1.val=col := by dsimp [j]; omega
    unfold chunkMemory writeMemory
    have hm := VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory
      (TileShape.allIndices [p.block]) (fun j => start+j.1.val<p.cols) p.O
      (fun j => row*p.cols+(start+j.1.val))
      (fun j => .mk .real (scalar M flag ((mem p.T (row*p.cols+(start+j.1.val))).read .real))) (memoryState mem)
    dsimp only [memoryState] at hm
    rw [←hm]
    have h := State.masked_scatter_readback p.O
      (fun j : TileIndex [p.block] => row*p.cols+(start+j.1.val))
      (fun j => .mk .real (scalar M flag ((mem p.T (row*p.cols+(start+j.1.val))).read .real)))
      (fun j => start+j.1.val<p.cols) (memoryState mem) j (by simpa only [hj] using active)
      (Program.lane_injective p row start)
    simpa only [hj] using h

theorem chunk_frame {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (mem : Memory α) (r : RegionName) (i : Nat)
    (outside : r≠p.O ∨ ∀ j : TileIndex [p.block], start+j.1.val<p.cols → i≠row*p.cols+(start+j.1.val)) :
    chunkMemory M p flag row start mem r i=mem r i := by
  unfold chunkMemory writeMemory
  have hm := VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory
    (TileShape.allIndices [p.block]) (fun j => start+j.1.val<p.cols) p.O
    (fun j => row*p.cols+(start+j.1.val))
    (fun j => .mk .real (scalar M flag ((mem p.T (row*p.cols+(start+j.1.val))).read .real))) (memoryState mem)
  dsimp only [memoryState] at hm
  rw [←hm]
  exact State.masked_scatter_frame _ _ _ _ _ _ _
    (outside.imp id (fun h j _ hj => h j hj)) (memoryState mem)

theorem loop_frame {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start : Nat) (mem : Memory α) (r : RegionName) (i : Nat)
    (outside : r≠p.O ∨ i < row*p.cols+start ∨ row*p.cols+p.cols ≤ i) :
    loopModel M p flag row start mem r i=mem r i := by
  rw [loopModel]
  split
  next active =>
    rw [loop_frame M p flag row (start+p.block) (chunkMemory M p flag row start mem) r i (by
      rcases outside with hr | hlo | hhi
      · exact Or.inl hr
      · exact Or.inr (Or.inl (by omega))
      · exact Or.inr (Or.inr hhi))]
    apply chunk_frame
    rcases outside with hr | hlo | hhi
    · exact Or.inl hr
    · right; intro j hj; omega
    · right; intro j hj; omega
  next => rfl
termination_by p.cols-start
decreasing_by omega

theorem loop_value {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (row start col : Nat) (mem : Memory α)
    (hb : 0<p.block) (lo : start≤col) (active : col<p.cols) (ht : p.T≠p.O) :
    loopModel M p flag row start mem p.O (row*p.cols+col)=
      .mk .real (scalar M flag ((mem p.T (row*p.cols+col)).read .real)) := by
  rw [loopModel,dif_pos ⟨hb,by omega⟩]
  by_cases hit : col<start+p.block
  · rw [loop_frame M p flag row (start+p.block)
      (chunkMemory M p flag row start mem) p.O (row*p.cols+col) (Or.inr (Or.inl (by omega)))]
    exact chunk_value M p flag row start col mem lo hit active
  · rw [loop_value M p flag row (start+p.block) col
      (chunkMemory M p flag row start mem) hb (by omega) active ht]
    rw [chunk_frame M p flag row start mem p.T (row*p.cols+col) (Or.inl ht)]
termination_by p.cols-start
decreasing_by omega

theorem grid_frame {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (jobs : List Nat) (mem : Memory α) (r : RegionName) (i : Nat)
    (outside : ∀ row∈jobs,r≠p.O ∨ i < row*p.cols ∨ row*p.cols+p.cols ≤ i) :
    gridModel M p flag jobs mem r i=mem r i := by
  induction jobs generalizing mem with
  | nil => rfl
  | cons row rest ih =>
    change gridModel M p flag rest (loopModel M p flag row 0 mem) r i=mem r i
    rw [ih _ (by intro x hx; exact outside x (by simp [hx]))]
    exact loop_frame M p flag row 0 mem r i (by simpa only [Nat.add_zero] using outside row (by simp))

theorem grid_value {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (jobs : List Nat) (mem : Memory α) (row col : Nat)
    (member : row∈jobs) (hb : 0<p.block) (hc : col<p.cols) (ht : p.T≠p.O) :
    gridModel M p flag jobs mem p.O (row*p.cols+col)=
      .mk .real (scalar M flag ((mem p.T (row*p.cols+col)).read .real)) := by
  induction jobs generalizing mem with
  | nil => simp at member
  | cons first rest ih =>
    change gridModel M p flag rest (loopModel M p flag first 0 mem) p.O (row*p.cols+col)=_
    by_cases later : row∈rest
    · rw [ih _ later,loop_frame M p flag first 0 mem p.T (row*p.cols+col) (Or.inl ht)]
    · have eq : row=first := by simpa only [List.mem_cons,later,or_false] using member
      subst first
      rw [grid_frame M p flag rest _ p.O (row*p.cols+col) (by
        intro other ho
        right
        by_contra h
        have lo : other*p.cols≤row*p.cols+col := by omega
        have hi : row*p.cols+col<other*p.cols+p.cols := by omega
        have he := Program.coordinate_row p.cols row col other hc lo hi
        exact later (he ▸ ho))]
      exact loop_value M p flag row 0 col mem hb (by omega) hc ht

theorem grid_tail {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters) (flag : Bool)
    (mem : Memory α) (i : Nat) (tail : p.rows*p.cols ≤ i) :
    gridModel M p flag (List.range p.rows) mem p.O i=mem p.O i := by
  apply grid_frame
  intro row hrow
  have hm := Nat.mul_le_mul_right p.cols (show row+1 ≤ p.rows by have := List.mem_range.mp hrow; omega)
  simp only [Nat.add_mul,Nat.one_mul] at hm
  exact Or.inr (Or.inr (by omega))

end
end VeriTile.Bench.Repairs.KldivOps.ActualBackward

namespace VeriTile.Bench.Repairs.KldivOps.ActualSafetyBackward
open VeriTile Triton FP.Structural FP.ProfiledRewrite Safety
noncomputable section
set_option maxHeartbeats 300000
set_option maxRecDepth 16000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

def command (p : Parameters) (flag : Bool) (i : Nat) : ComputeStmt :=
  (ActualBackward.body p flag).getD i (.effectMarker "")
def b0 (s : State α) (start : Nat) := s.setReg "i" .int [] (fun _ => (start:Int))
def b1 (p : Parameters) (s : State α) (start : Nat) :=
  (b0 s start).setReg "offsets" .int [p.block] (fun j => (start:Int)+(j.1.val:Int))
def b2 (p : Parameters) (s : State α) (start : Nat) :=
  (b1 p s start).setReg "mask" .bool [p.block] (fun j => decide (start+j.1.val<p.cols))
def raw (M : Algebra α) (p : Parameters) (s : State α) (row start : Nat) (j : TileIndex [p.block]) : α :=
  if start+j.1.val<p.cols then (s.mem p.T (row*p.cols+(start+j.1.val))).read .real
  else M.literal (some .fp32) .real 0
def b3 (M : Algebra α) (p : Parameters) (s : State α) (row start : Nat) :=
  (b2 p s start).setReg "target" .real [p.block] (fun j => M.fp32Load (raw M p s row start j))
def b4 (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) (row start : Nat) :=
  (b3 M p s row start).setReg "res" .real [p.block] (fun j => ActualBackward.scalar M flag (raw M p s row start j))

theorem step0 (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) (start : Nat) :
    step M (command p flag 0) (b0 s start)=some (b1 p s start) := by
  cases flag
  all_goals simp only [command,ActualBackward.body,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,b0,b1,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals try simp only [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
  all_goals rfl

theorem step1 (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) (start : Nat) :
    step M (command p flag 1) (b1 p s start)=some (b2 p s start) := by
  cases flag
  all_goals simp only [command,ActualBackward.body,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,b0,b1,b2,b3,b4,raw,ActualBackward.scalar,ofFloat,toFloat,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,Tile.active_int,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals try simp only [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
  all_goals
    change some ((b1 p s start).setReg "mask" .bool [p.block]
      (FP.Structural.bop (fun a b : Int => decide (a<b)) .scalarR
        (fun j => ((start+j.1.val:Nat):Int)) (fun _ => (p.cols:Int)))) =
      some ((b1 p s start).setReg "mask" .bool [p.block]
        (fun j => decide (start+j.1.val<p.cols)))
    congr 2
    funext j
    simp only [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Int.ofNat_lt]

theorem step2 (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) (row start : Nat)
    (h : ActualBackward.Registers p row s) :
    step M (command p flag 2) (b2 p s start)=some (b3 M p s row start) := by
  cases flag
  all_goals simp only [command,ActualBackward.body,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,b0,b1,b2,b3,b4,raw,ActualBackward.scalar,ofFloat,toFloat,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,Tile.active_int,h.target,h.output,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals try simp only [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
  all_goals rfl

theorem step3 (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) (row start : Nat) :
    step M (command p flag 3) (b3 M p s row start)=some (b4 M p flag s row start) := by
  cases flag
  all_goals simp only [command,ActualBackward.body,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,State.setReg,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,b0,b1,b2,b3,b4,raw,ActualBackward.scalar,ofFloat,toFloat,
    ←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt,Tile.active_int,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,
    Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals norm_num only
  all_goals try simp only [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_lt]
  all_goals simp [run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,State.setReg,numeric,ofFloat,toFloat,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals try dsimp only [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals rfl

end
end VeriTile.Bench.Repairs.KldivOps.ActualSafetyBackward

namespace VeriTile.Bench.Repairs.KldivOps.ActualSafetyBackward
open VeriTile Triton FP.Structural FP.ProfiledRewrite Safety
noncomputable section
set_option maxHeartbeats 500000
set_option maxRecDepth 18000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

/-- A list of source statements with no accesses is safe in every predecessor
state; no execution result is needed for this purely syntactic prefix. -/
theorem pure_trace (M : Algebra α) (bounds : RegionName → Nat) (code : List ComputeStmt)
    (pure : ∀ st∈code,∀ s,stepSafe M bounds st s) (s : State α) :
    traceSafeList M bounds code s := by
  induction code generalizing s with
  | nil => exact traceSafeList_nil _ _ _
  | cons st rest ih =>
    apply traceSafeList_cons_intro (pure st (by simp) s)
    intro t _
    exact ih (fun cmd member => pure cmd (by simp [member])) t

theorem body_commands (p : Parameters) (flag : Bool) : ActualBackward.body p flag =
    [command p flag 0,command p flag 1,command p flag 2,command p flag 3,command p flag 4] := by
  cases flag <;> rfl

theorem chunk_safe (M : Algebra α) (p : Parameters) (flag : Bool) (row start : Nat)
    (s : State α) (h : ActualBackward.Registers p row s) (bounds : RegionName → Nat)
    (ht : ∀ j : Fin p.block,start+j.val<p.cols → row*p.cols+(start+j.val)<bounds p.T)
    (ho : ∀ j : Fin p.block,start+j.val<p.cols → row*p.cols+(start+j.val)<bounds p.O) :
    traceSafeList M bounds (ActualBackward.body p flag) (b0 s start) := by
  rw [body_commands]
  refine traceSafeList_cons_of_step ?_ (step0 M p flag s start)
    (traceSafeList_cons_of_step ?_ (step1 M p flag s start)
      (traceSafeList_cons_of_step ?_ (step2 M p flag s row start h)
        (traceSafeList_cons_of_step ?_ (step3 M p flag s row start)
          (traceSafeList_cons_intro ?_ (by intro t _;exact traceSafeList_nil _ _ _)))))
  all_goals cases flag
  all_goals simp only [command,ActualBackward.body,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

    ComputeKernel.surfaceBody,List.getD,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD,
    stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,safeAddress_unfold,
    safeMask_unfold,addressSafe_unfold,maskActive_unfold,precisionContext,
    evalOp_unfold,Option.bind_eq_bind,Option.pure_def,Option.bind,
    engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    b0,b1,b2,b3,b4,State.setReg,h.target,h.output,
    numeric,numericLt,natLt,FP.Structural.bop,Region.cast,
    ne_eq,not_false_eq_true,not_true_eq_false,String.reduceEq,reduceCtorEq,
    decide_eq_true_eq,ite_true,ite_false,dite_true,dite_false,Bool.false_eq_true,Bool.true_eq,
    Option.some.injEq,forall_eq,forall_eq',exists_eq_left,exists_eq_left',true_and,and_true,
    Broadcast.leftIndex,Broadcast.rightIndex,←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt]
  all_goals try simp only [Bool.not_false,Bool.not_true,ite_true,ite_false]
  all_goals first
    | exact fun (j : TileIndex [p.block]) hj => ht j.1 hj
    | exact fun (j : TileIndex [p.block]) hj => ho j.1 hj
    | (apply traceSafeList_cons_intro
       · simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,precisionContext,true_and,and_true]
       · intro t _; exact traceSafeList_nil _ _ _)

theorem prefix_safe (M : Algebra α) (p : Parameters) (flag : Bool)
    (bounds : RegionName → Nat) (s : State α) :
    traceSafeList M bounds (ActualBackward.backwardPrefix p flag) s := by
  apply pure_trace
  intro cmd member state
  cases flag
  all_goals simp only [ActualBackward.backwardPrefix,backward,KernelDSL.backward,KernelDSL.backwardDefault,KernelDSL.backwardLog,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLog,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefault,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardDefaultOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.defaultTarget,_kldiv_kernel_backwardKernel,_kldiv_kernel_backward_index_commutedKernel,VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.MathStorage.storage,
    VeriTile.Bench.TritonBenchG.KldivOps.TypedSource.backwardLogOriginal,VeriTile.Bench.Repairs.KldivOps.BackwardSource.logarithmic,

    ComputeKernel.surfaceBody,List.take,Bool.false_eq_true,Bool.true_eq,ite_true,ite_false,
    List.mem_cons,List.not_mem_nil,or_false] at member
  all_goals rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp only [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    precisionContext,and_true]

theorem range_safe (M : Algebra α) (p : Parameters) (flag : Bool) (row start : Nat)
    (s : State α) (h : ActualBackward.Registers p row s) (positive : 0<p.block)
    (bounds : RegionName → Nat)
    (ht : ∀ col,col<p.cols → row*p.cols+col<bounds p.T)
    (ho : ∀ col,col<p.cols → row*p.cols+col<bounds p.O) :
    rangeIntSafe M bounds "i" (start:Int) (p.cols:Int) p.block (ActualBackward.body p flag) s := by
  by_cases active : start<p.cols
  · rw [rangeIntSafe_unfold,if_neg (Nat.ne_of_gt positive),if_pos (by exact_mod_cast active)]
    refine ⟨chunk_safe M p flag row start s h bounds (fun j hj => ht _ hj) (fun j hj => ho _ hj),?_⟩
    rw [(ActualBackward.chunkRun M p flag row start s h).property]
    simp only [←Int.natCast_add]
    exact range_safe M p flag row (start+p.block) _ (ActualBackward.chunk_registers M p flag row start s h)
      positive bounds ht ho
  · rw [rangeIntSafe_unfold,if_neg (Nat.ne_of_gt positive),if_neg (by exact_mod_cast active)]
    trivial
termination_by p.cols-start
decreasing_by omega

/-- Actual complete signed-loop source, preserving both target branches. -/
theorem source_safe (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α)
    (positive : 0<p.block) (bounds : RegionName → Nat)
    (ht : ∀ col,col<p.cols → s.pids 0*p.cols+col<bounds p.T)
    (ho : ∀ col,col<p.cols → s.pids 0*p.cols+col<bounds p.O) :
    FP.Structural.TraceSafe M bounds (KernelDSL.backward p flag) s := by
  rw [KernelDSL.backward_eq]
  unfold FP.Structural.TraceSafe
  rw [ActualBackward.source_decomposition,traceSafeList_append]
  refine ⟨prefix_safe M p flag bounds s,?_⟩
  intro prepared executed
  have same : prepared=(ActualBackward.prefixRun M p flag s).val :=
    Option.some.inj (executed.symm.trans (ActualBackward.prefixRun M p flag s).property)
  subst prepared
  apply traceSafeList_cons_intro
  · simp only [stepSafe_unfold,safeOp_unfold,evalOp_unfold,Option.bind_eq_bind,
      Option.pure_def,Option.bind,true_and]
    exact range_safe M p flag (s.pids 0) 0 _ (ActualBackward.prefix_registers M p flag s) positive bounds ht ho
  · intro final _
    exact traceSafeList_nil _ _ _

#axiomsClean source_safe
end
end VeriTile.Bench.Repairs.KldivOps.ActualSafetyBackward


namespace VeriTile.Bench.Repairs.KldivOps.ActualSourcePair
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

theorem backward_prefix_run {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (T O : RegionName) (st so N : Nat) (after : List ComputeStmt) :
    run M (backwardPrefix Bool.false T O st so N ++ after) s =
      run M (backwardPrefix Bool.true T O st so N ++ after) s := by
  rw [run_append, run_append]
  apply congrArg (fun (result : Option (State α)) => result.bind (run M after))
  simp only [backwardPrefix, run, row_step]

theorem backward_run (M : Algebra α) (p : Parameters) (flag : Bool) (s : State α) :
    run M (KernelDSL.backwardCandidate p flag).surfaceBody s =
      run M (KernelDSL.backward p flag).surfaceBody s := by
  conv_lhs => rw [show (KernelDSL.backwardCandidate p flag).surfaceBody = _ from
    SourcePair.backward_decomposition p flag Bool.true]
  conv_rhs => rw [show (KernelDSL.backward p flag).surfaceBody = _ from
    SourcePair.backward_decomposition p flag Bool.false]
  exact (backward_prefix_run M s _ _ _ _ _ _).symm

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

theorem backward_safe (M : Algebra α) (p : Parameters) (flag : Bool)
    (bounds : RegionName → Nat) (s : State α) :
    TraceSafe M bounds (KernelDSL.backwardCandidate p flag) s ↔
      TraceSafe M bounds (KernelDSL.backward p flag) s := by
  unfold TraceSafe
  conv_lhs => rw [show (KernelDSL.backwardCandidate p flag).surfaceBody = _ from
    SourcePair.backward_decomposition p flag Bool.true]
  conv_rhs => rw [show (KernelDSL.backward p flag).surfaceBody = _ from
    SourcePair.backward_decomposition p flag Bool.false]
  rw [traceSafeList_append,traceSafeList_append]
  have runs := backward_prefix_run M s p.T p.O p.cols p.cols p.cols []
  simp only [List.append_nil] at runs
  simp only [(prefix_safe M bounds p.Y p.T p.O p.cols p.cols p.cols p.cols Bool.true s).2,
    (prefix_safe M bounds p.Y p.T p.O p.cols p.cols p.cols p.cols Bool.false s).2,true_and,runs]


end
end VeriTile.Bench.Repairs.KldivOps.ActualSourcePair
