import bench.support.FP.DenseTile
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.ColumnLocalDot.ColumnLocalDot
namespace VeriTile.Bench.Lemmas.PackedLinear.SourceGraph.ReshapeMatrixIndex
open VeriTile Triton
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 1500000

theorem singleton (n : Nat) : TileShape.allIndices [n] =
    (List.finRange n).map (fun i => (i,PUnit.unit)) := by
  have general {α β : Type} (xs : List α) (f : α → β) :
      xs.flatMap (fun x => [f x]) = xs.map f := by
    induction xs with
    | nil => rfl
    | cons a xs ih => simp only [List.flatMap_cons,List.map_cons,ih,List.singleton_append]
  simpa only [TileShape.allIndices,List.map_cons,List.map_nil] using
    general (List.finRange n) (fun i => (i,PUnit.unit))

theorem matrix_succ (m n : Nat) : TileShape.allIndices [m+1,n] =
    ((TileShape.allIndices [n]).map (fun tail => ((0 : Fin (m+1)),tail))) ++
    ((TileShape.allIndices [m,n]).map (fun i => (i.1.succ,i.2))) := by
  simp only [TileShape.allIndices_cons,List.finRange_succ,List.flatMap_cons,
    List.flatMap_map,List.map_flatMap,List.map_map,Function.comp_apply]
  rfl

theorem matrix_get_optional (m n : Nat) (row : Fin m) (col : Fin n) :
    (TileShape.allIndices [m,n])[row.val*n+col.val]? = some (row,col,PUnit.unit) := by
  induction m with
  | zero => exact Fin.elim0 row
  | succ m ih =>
    refine Fin.cases ?_ (fun r => ?_) row
    · rw [matrix_succ,List.getElem?_append_left (by
        rw [List.length_map,TileShape.length_allIndices]
        simpa only [TileShape.product,Nat.mul_one,Fin.val_zero,Nat.zero_mul,Nat.zero_add] using col.isLt)]
      simp [singleton]
    · rw [matrix_succ,List.getElem?_append_right (by
        have h := col.isLt
        rw [List.length_map,TileShape.length_allIndices]
        simp only [TileShape.product,Nat.mul_one,Fin.val_succ,Nat.add_mul,Nat.one_mul]
        omega)]
      simp only [List.getElem?_map,List.length_map,TileShape.length_allIndices,
        TileShape.product,Nat.mul_one,Fin.val_succ,Nat.add_mul,Nat.one_mul]
      rw [TileShape.length_allIndices]
      simp only [TileShape.product,Nat.mul_one]
      have offset : r.val*n+n+col.val-n = r.val*n+col.val := by omega
      rw [offset,ih r]
      rfl

theorem matrix_get (m n : Nat) (row : Fin m) (col : Fin n) :
    (TileShape.allIndices [m,n])[row.val*n+col.val]'(by
      rw [TileShape.length_allIndices]
      have h := TileShape.linearIndex_lt [m,n] (row,col,PUnit.unit)
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h) =
        (row,col,PUnit.unit) := by
  have h := matrix_get_optional m n row col
  rw [List.getElem?_eq_getElem] at h
  · exact Option.some.inj h
  · rw [TileShape.length_allIndices]
    have b := TileShape.linearIndex_lt [m,n] (row,col,PUnit.unit)
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using b

def packedColumn (half : Fin 2) (col : Fin 6144) : Fin 12288 :=
  ⟨half.val*6144+col.val,by have a := half.isLt; have b := col.isLt; omega⟩

theorem packed_reshape (n : Nat) (row : Fin n) (half : Fin 2) (col : Fin 6144)
    (same : TileShape.product [n,12288] = TileShape.product [n,2,6144]) :
    TileShape.reshapeIndex same (row,half,col,PUnit.unit) =
      (row,packedColumn half col,PUnit.unit) := by
  have indexEq : TileShape.linearIndex [n,2,6144] (row,half,col,PUnit.unit) =
      row.val*12288+(packedColumn half col).val := by
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,packedColumn]
  have result := matrix_get_optional n 12288 row (packedColumn half col)
  rw [←indexEq] at result
  rw [List.getElem?_eq_getElem] at result
  · exact Option.some.inj result
  · rw [TileShape.length_allIndices,same]
    exact TileShape.linearIndex_lt [n,2,6144] (row,half,col,PUnit.unit)

theorem packed_reshape_index (n : Nat) (index : TileIndex [n,2,6144])
    (same : TileShape.product [n,12288] = TileShape.product [n,2,6144]) :
    TileShape.reshapeIndex same index =
      (index.1,packedColumn index.2.1 index.2.2.1,PUnit.unit) := by
  rcases index with ⟨row,half,col,tail⟩
  cases tail
  exact packed_reshape n row half col same

#axiomsClean packed_reshape_index
#axiomsClean packed_reshape
#axiomsClean singleton
#axiomsClean matrix_succ
#axiomsClean matrix_get_optional
#axiomsClean matrix_get
end
end VeriTile.Bench.Lemmas.PackedLinear.SourceGraph.ReshapeMatrixIndex

namespace VeriTile.Bench.Lemmas.PackedLinear.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section

abbrev model {α : Type} (M : FP.Structural.Algebra α) := VeriTile.Bench.Lemmas.ColumnLocalDot.model M
set_option maxRecDepth 50000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def originalSource (n : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let gate_ptr : RegionName := "gate"
  let up_ptr : RegionName := "up"
  let down_ptr : RegionName := "down"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(n))
    h = tl.arange($(2048))
    j = tl.arange($(6144))
    x = tl.load($(x_ptr) + r[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    wg = tl.load($(gate_ptr) + j[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    wu = tl.load($(up_ptr) + j[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    g = tl.dot(x, wg).to(tl.bfloat16)
    u = tl.dot(x, wu).to(tl.bfloat16)
    a = silu(g)
    a = a.to(tl.bfloat16)
    a = (a * u).to(tl.bfloat16)
    wd = tl.load($(down_ptr) + h[None, :] * $(6144) + j[:, None], dtype=tl.bfloat16)
    y = tl.dot(a, wd).to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(2048) + h[None, :], y)
  }

def candidateSource (n : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let gate_ptr : RegionName := "gate"
  let up_ptr : RegionName := "up"
  let down_ptr : RegionName := "down"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(n))
    h = tl.arange($(2048))
    j = tl.arange($(6144))
    x = tl.load($(x_ptr) + r[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    p = tl.arange($(12288))
    wg = tl.load($(gate_ptr) + p[None, :] * $(2048) + h[:, None], mask=p[None, :] < $(6144), other=0, dtype=tl.bfloat16)
    wu = tl.load($(up_ptr) + (p[None, :] - $(6144)) * $(2048) + h[:, None], mask=p[None, :] >= $(6144), other=0, dtype=tl.bfloat16)
    wp = tl.where(p[None, :] < $(6144), wg, wu)
    gu = tl.dot(x, wp).to(tl.bfloat16)
    gu = tl.trans(tl.reshape(gu, [$(n), $(2), $(6144)]))
    g = tl.split(gu, 0)
    u = tl.split(gu, 1)
    a = silu(g)
    a = a.to(tl.bfloat16)
    a = (a * u).to(tl.bfloat16)
    wd = tl.load($(down_ptr) + h[None, :] * $(6144) + j[:, None], dtype=tl.bfloat16)
    y = tl.dot(a, wd).to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(2048) + h[None, :], y)
  }

def originalExecution {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) :
    {t : State α // run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model,TileShape.axisDim]
  rfl

def candidateExecution {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) :
    {t : State α // run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (candidateSource n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model,TileShape.axisDim]
  rfl

theorem original_frame {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) :
    (originalExecution M n initial).val.mem q offset = initial.mem q offset := by
  simp only [originalExecution]
  exact FP.DenseTile.matrix_frame n 2048 _ _ _ q offset outside

theorem candidate_frame {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) :
    (candidateExecution M n initial).val.mem q offset = initial.mem q offset := by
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

theorem gate_dot {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α)
    (row : Fin n) (col : Fin 6144) :
    VeriTile.Bench.Lemmas.ColumnLocalDot.values M (some .fp32) .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,6144] => Cell.read .bf16 (initial.mem "gate" (b.2.1.val*2048+b.1.val)))
      (row,col,PUnit.unit) =
    VeriTile.Bench.Lemmas.ColumnLocalDot.values M (some .fp32) .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (packedWeights (α := α) M initial) (row,ReshapeMatrixIndex.packedColumn 0 col,PUnit.unit) := by
  apply VeriTile.Bench.Lemmas.ColumnLocalDot.cell_ext
  · intro t; rfl
  · intro t
    simp [packedWeights,ReshapeMatrixIndex.packedColumn,col.isLt]

theorem up_dot {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α)
    (row : Fin n) (col : Fin 6144) :
    VeriTile.Bench.Lemmas.ColumnLocalDot.values M (some .fp32) .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,6144] => Cell.read .bf16 (initial.mem "up" (b.2.1.val*2048+b.1.val)))
      (row,col,PUnit.unit) =
    VeriTile.Bench.Lemmas.ColumnLocalDot.values M (some .fp32) .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (initial.mem "x" (a.1.val*2048+a.2.1.val)))
      (packedWeights (α := α) M initial) (row,ReshapeMatrixIndex.packedColumn 1 col,PUnit.unit) := by
  apply VeriTile.Bench.Lemmas.ColumnLocalDot.cell_ext
  · intro t; rfl
  · intro t
    have notGate : ¬ (6144+col.val < 6144) := by omega
    have isUp : 6144 ≤ 6144+col.val := by omega
    simp [packedWeights,ReshapeMatrixIndex.packedColumn,notGate,isUp]

theorem same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (i : Fin (n*2048)) :
    (originalExecution M n initial).val.mem "out" i.val = (candidateExecution M n initial).val.mem "out" i.val := by
  simp only [originalExecution,candidateExecution]
  rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ i.val i.isLt,
    FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ i.val i.isLt]
  simp only [ofFloat,toFloat]
  apply congrArg (Cell.mk .bf16)
  apply congrArg (M.cast none .fp32 .bf16)
  apply VeriTile.Bench.Lemmas.ColumnLocalDot.cell_ext
  · intro t
    have gate := gate_dot M n initial (FP.DenseTile.matrixIndex n 2048 i.val i.isLt).1 t
    have up := up_dot M n initial (FP.DenseTile.matrixIndex n 2048 i.val i.isLt).1 t
    simp only [id_eq,transposeValues,ReshapeMatrixIndex.packed_reshape_index]
    repeat' rw [ReshapeMatrixIndex.packed_reshape_index]
    dsimp only [FP.DenseTile.matrixIndex] at gate up
    try simp only [packedWeights] at gate up
    rw [gate,up]
    try dsimp only [packedWeights,id,transposeValues,bop,Broadcast.leftIndex,Broadcast.rightIndex]
    rfl
  · intro t
    rfl

theorem original_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 12582912 ≤ bounds "gate")
    (hu : 12582912 ≤ bounds "up") (hd : 12582912 ≤ bounds "down")
    (hy : n*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (originalSource n).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem candidate_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 12582912 ≤ bounds "gate")
    (hu : 12582912 ≤ bounds "up") (hd : 12582912 ≤ bounds "down")
    (hy : n*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (candidateSource n).surfaceBody initial := by
  simp [candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k active; have hactive : k.val < 6144 := active; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k active; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  · intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem original_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial final : State α)
    (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) : final.mem q offset = initial.mem q offset := by
  have eq : final = (originalExecution M n initial).val := Option.some.inj (executed.symm.trans (originalExecution M n initial).property)
  rw [eq]
  exact original_frame M n initial q offset outside

theorem candidate_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial final : State α)
    (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (candidateSource n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) : final.mem q offset = initial.mem q offset := by
  have eq : final = (candidateExecution M n initial).val := Option.some.inj (executed.symm.trans (candidateExecution M n initial).property)
  rw [eq]
  exact candidate_frame M n initial q offset outside

theorem same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial left right : State α)
    (hl : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some left)
    (hr : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (candidateSource n).surfaceBody initial = some right)
    (i : Fin (n*2048)) : left.mem "out" i.val = right.mem "out" i.val := by
  have el : left = (originalExecution M n initial).val := Option.some.inj (hl.symm.trans (originalExecution M n initial).property)
  have er : right = (candidateExecution M n initial).val := Option.some.inj (hr.symm.trans (candidateExecution M n initial).property)
  rw [el,er]
  exact same M n initial i
def source (candidate : Bool) : ComputeKernel :=
  if candidate then candidateSource 16 else originalSource 16

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[32768],"x"⟩,⟨.bf16,[12582912],"gate"⟩,⟨.bf16,[12582912],"up"⟩,⟨.bf16,[12582912],"down"⟩]
  outputs := [⟨.bf16,[32768],"out"⟩]
  scratch := []
  buffers := ["x","gate","up","down","out"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

open scoped VeriTile.Spec
#axiomsClean same
#axiomsClean original_safe
#axiomsClean candidate_safe
end
end VeriTile.Bench.Lemmas.PackedLinear.SourceGraph
