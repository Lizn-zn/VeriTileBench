import bench.support.FP.Lemmas.PackedLinear.SourceGraph
import bench.support.FP.Lemmas.PackedLinear.EntryDot
/-! The packed fc1 kernel against two separate gate/up products, for any
algebra whose default bf16 matrix product is computed entry by entry. -/
namespace VeriTile.Bench.Lemmas.PackedLinear.Generic
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Bench.Lemmas
open VeriTile.Bench.Lemmas.PackedLinear.SourceGraph (originalSource candidateSource)
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false
namespace ReshapeMatrixIndex
export VeriTile.Bench.Lemmas.PackedLinear.SourceGraph.ReshapeMatrixIndex (packedColumn packed_reshape_index)
end ReshapeMatrixIndex

def originalExecution {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) :
    {t : State α // run (EntryDot.model M E) (originalSource n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model,TileShape.axisDim]
  rfl

def candidateExecution {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) :
    {t : State α // run (EntryDot.model M E) (candidateSource n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model,TileShape.axisDim]
  rfl


theorem original_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) :
    (originalExecution M E n initial).val.mem q offset = initial.mem q offset := by
  simp only [originalExecution]
  exact FP.DenseTile.matrix_frame n 2048 _ _ _ q offset outside

theorem candidate_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) :
    (candidateExecution M E n initial).val.mem q offset = initial.mem q offset := by
  simp only [candidateExecution]
  exact FP.DenseTile.matrix_frame n 2048 _ _ _ q offset outside


def packedWeights {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (i : TileIndex [2048,12288]) : α :=
  if i.2.1.val < 6144 then
    if i.2.1.val < 6144 then Cell.read .bf16 (initial.mem "gate" (i.2.1.val*2048+i.1.val))
    else M.cast none .real .bf16 (M.literal none .real 0)
  else
    if 6144 ≤ i.2.1.val then Cell.read .bf16 (initial.mem "up" ((i.2.1.val-6144)*2048+i.1.val))
    else M.cast none .real .bf16 (M.literal none .real 0)

theorem gate_dot {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (p : Option ComputeDType) (n : Nat) (initial : State α)
    (row : Fin n) (col : Fin 6144) :
    EntryDot.values E p .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,6144] => Cell.read .bf16 (initial.mem "gate" (b.2.1.val*2048+b.1.val)))
      (row,col,PUnit.unit) =
    EntryDot.values E p .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (packedWeights (α := α) M initial) (row,ReshapeMatrixIndex.packedColumn 0 col,PUnit.unit) := by
  apply EntryDot.cell_ext
  · intro t; rfl
  · intro t
    simp [packedWeights,ReshapeMatrixIndex.packedColumn,col.isLt]

theorem up_dot {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (p : Option ComputeDType) (n : Nat) (initial : State α)
    (row : Fin n) (col : Fin 6144) :
    EntryDot.values E p .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,6144] => Cell.read .bf16 (initial.mem "up" (b.2.1.val*2048+b.1.val)))
      (row,col,PUnit.unit) =
    EntryDot.values E p .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (packedWeights (α := α) M initial) (row,ReshapeMatrixIndex.packedColumn 1 col,PUnit.unit) := by
  apply EntryDot.cell_ext
  · intro t; rfl
  · intro t
    have notGate : ¬ (6144+col.val < 6144) := by omega
    have isUp : 6144 ≤ 6144+col.val := by omega
    simp [packedWeights,ReshapeMatrixIndex.packedColumn,notGate,isUp]

theorem same {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (i : Fin (n*2048)) :
    (originalExecution M E n initial).val.mem "out" i.val = (candidateExecution M E n initial).val.mem "out" i.val := by
  simp only [originalExecution,candidateExecution]
  rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ i.val i.isLt,
    FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ i.val i.isLt]
  simp only [ofFloat,toFloat]
  apply congrArg (Cell.mk .bf16)
  apply congrArg (M.cast none .fp32 .bf16)
  apply EntryDot.cell_ext
  · intro t
    have gate := fun p => gate_dot M E p n initial (FP.DenseTile.matrixIndex n 2048 i.val i.isLt).1 t
    have up := fun p => up_dot M E p n initial (FP.DenseTile.matrixIndex n 2048 i.val i.isLt).1 t
    simp only [id_eq,transposeValues,ReshapeMatrixIndex.packed_reshape_index]
    repeat' rw [ReshapeMatrixIndex.packed_reshape_index]
    dsimp only [FP.DenseTile.matrixIndex] at gate up
    try simp only [packedWeights] at gate up
    rw [gate,up]
    try dsimp only [packedWeights,id,transposeValues,bop,Broadcast.leftIndex,Broadcast.rightIndex]
    rfl
  · intro t
    rfl


theorem original_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 12582912 ≤ bounds "gate")
    (hu : 12582912 ≤ bounds "up") (hd : 12582912 ≤ bounds "down")
    (hy : n*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (EntryDot.model M E) bounds (originalSource n).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem candidate_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 12582912 ≤ bounds "gate")
    (hu : 12582912 ≤ bounds "up") (hd : 12582912 ≤ bounds "down")
    (hy : n*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (EntryDot.model M E) bounds (candidateSource n).surfaceBody initial := by
  simp [candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k active; have hactive : k.val < 6144 := active; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k active; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega


theorem original_frame_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial final : State α)
    (executed : run (EntryDot.model M E) (originalSource n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) : final.mem q offset = initial.mem q offset := by
  have eq : final = (originalExecution M E n initial).val := Option.some.inj (executed.symm.trans (originalExecution M E n initial).property)
  rw [eq]
  exact original_frame M E n initial q offset outside

theorem candidate_frame_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial final : State α)
    (executed : run (EntryDot.model M E) (candidateSource n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) : final.mem q offset = initial.mem q offset := by
  have eq : final = (candidateExecution M E n initial).val := Option.some.inj (executed.symm.trans (candidateExecution M E n initial).property)
  rw [eq]
  exact candidate_frame M E n initial q offset outside

theorem same_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial left right : State α)
    (hl : run (EntryDot.model M E) (originalSource n).surfaceBody initial = some left)
    (hr : run (EntryDot.model M E) (candidateSource n).surfaceBody initial = some right)
    (i : Fin (n*2048)) : left.mem "out" i.val = right.mem "out" i.val := by
  have el : left = (originalExecution M E n initial).val := Option.some.inj (hl.symm.trans (originalExecution M E n initial).property)
  have er : right = (candidateExecution M E n initial).val := Option.some.inj (hr.symm.trans (candidateExecution M E n initial).property)
  rw [el,er]
  exact same M E n initial i

#axiomsClean same_run
#axiomsClean original_safe
#axiomsClean candidate_safe
end
end VeriTile.Bench.Lemmas.PackedLinear.Generic
