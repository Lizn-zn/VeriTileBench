import bench.support.FP.DenseTile
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.ColumnLocalDot.ColumnLocalDot
namespace VeriTile.Bench.BugDetection.ben_chunked_tokens.SourceGraph.ShiftedDenseTile
open VeriTile Triton FP.Structural FP.DenseTile
noncomputable section
set_option maxHeartbeats 1000000
set_option maxRecDepth 12000

theorem read {α : Type} (shape : TileShape) (base : Nat) (r : RegionName)
    (values : TileIndex shape → Cell α) (s : State α) (i : TileIndex shape) :
    ((TileShape.allIndices shape).foldl
      (fun t j => t.write r (base + TileShape.linearIndex shape j) (values j)) s).mem
        r (base + TileShape.linearIndex shape i) = values i := by
  apply State.scatter_readback
  intro a b h
  exact linearIndex_injective shape (Nat.add_left_cancel h)

theorem frame {α : Type} (shape : TileShape) (base : Nat) (r : RegionName)
    (values : TileIndex shape → Cell α) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ r ∨ offset < base ∨ base + TileShape.product shape ≤ offset) :
    ((TileShape.allIndices shape).foldl
      (fun t j => t.write r (base + TileShape.linearIndex shape j) (values j)) s).mem q offset = s.mem q offset := by
  apply State.scatter_frame
  rcases outside with h | h | h
  · exact Or.inl h
  · exact Or.inr fun i _ => by omega
  · exact Or.inr fun i _ => by have bound := TileShape.linearIndex_lt shape i; omega

theorem matrix_at {α : Type} (rows cols base : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (s : State α) (offset : Nat)
    (low : base ≤ offset) (inside : offset < base + rows * cols) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (base + j.1.val * cols + j.2.1.val) (values j)) s).mem r offset =
      values (matrixIndex rows cols (offset-base) (by omega)) := by
  have h := read [rows,cols] base r values s (matrixIndex rows cols (offset-base) (by omega))
  rw [matrixIndex_offset, Nat.add_sub_of_le low] at h
  simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, Nat.add_assoc] using h

theorem matrix_frame {α : Type} (rows cols base : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ r ∨ offset < base ∨ base + rows * cols ≤ offset) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (base + j.1.val * cols + j.2.1.val) (values j)) s).mem q offset = s.mem q offset := by
  have h := frame [rows,cols] base r values s q offset (by simpa [TileShape.product] using outside)
  simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, Nat.add_assoc] using h

theorem matrix_memory {α : Type} (rows cols base : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (s : State α) (q : RegionName) (offset : Nat) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (base + j.1.val * cols + j.2.1.val) (values j)) s).mem q offset =
      if h : q = r ∧ base ≤ offset ∧ offset < base + rows * cols then
        values (matrixIndex rows cols (offset-base) (by omega)) else s.mem q offset := by
  by_cases h : q = r ∧ base ≤ offset ∧ offset < base + rows * cols
  · rw [dif_pos h]
    have same := h.1
    subst q
    exact matrix_at rows cols base r values s offset h.2.1 h.2.2
  · rw [dif_neg h]
    apply matrix_frame
    by_cases same : q = r
    · right
      by_cases low : base ≤ offset
      · exact Or.inr (Nat.le_of_not_gt fun inside => h ⟨same, low, inside⟩)
      · exact Or.inl (Nat.lt_of_not_ge low)
    · exact Or.inl same

/-- The zero-base form also matches source stores with the leading zero erased. -/
theorem unshifted_memory {α : Type} (rows cols : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (s : State α) (q : RegionName) (offset : Nat) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (j.1.val * cols + j.2.1.val) (values j)) s).mem q offset =
      if h : q = r ∧ offset < rows * cols then
        values (matrixIndex rows cols offset h.2) else s.mem q offset := by
  have h := matrix_memory rows cols 0 r values s q offset
  simpa only [Nat.zero_add, Nat.sub_zero, Nat.zero_le, true_and] using h

#axiomsClean unshifted_memory

#axiomsClean read
#axiomsClean frame
#axiomsClean matrix_at
#axiomsClean matrix_frame
#axiomsClean matrix_memory
end
end VeriTile.Bench.BugDetection.ben_chunked_tokens.SourceGraph.ShiftedDenseTile

namespace VeriTile.Bench.BugDetection.ben_chunked_tokens.SourceGraph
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
    r = tl.arange($(2*n))
    h = tl.arange($(2048))
    j = tl.arange($(1024))
    x = tl.load($(x_ptr) + r[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    wg = tl.load($(gate_ptr) + j[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    wu = tl.load($(up_ptr) + j[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    g = tl.dot(x, wg).to(tl.bfloat16)
    u = tl.dot(x, wu).to(tl.bfloat16)
    a = silu(g)
    a = a.to(tl.bfloat16)
    a = (a * u).to(tl.bfloat16)
    wd = tl.load($(down_ptr) + h[None, :] * $(1024) + j[:, None], dtype=tl.bfloat16)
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
    for chunk in range($(2)) {
      r = tl.arange($(n))
      h = tl.arange($(2048))
      j = tl.arange($(1024))
      x = tl.load($(x_ptr) + (r[:, None] + chunk * $(n)) * $(2048) + h[None, :], dtype=tl.bfloat16)
      wg = tl.load($(gate_ptr) + j[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
      wu = tl.load($(up_ptr) + j[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
      g = tl.dot(x, wg).to(tl.bfloat16)
      u = tl.dot(x, wu).to(tl.bfloat16)
      a = silu(g)
      a = a.to(tl.bfloat16)
      a = (a * u).to(tl.bfloat16)
      wd = tl.load($(down_ptr) + h[None, :] * $(1024) + j[:, None], dtype=tl.bfloat16)
      y = tl.dot(a, wd).to(tl.bfloat16)
      tl.store($(out_ptr) + (r[:, None] + chunk * $(n)) * $(2048) + h[None, :], y)
    }
  }

def body (n : Nat) : List ComputeStmt :=
  match (candidateSource n).surfaceBody with
  | [.forRangeDyn _ _ _ _ code] => code
  | _ => []

theorem source_decomposition (n : Nat) : (candidateSource n).surfaceBody =
    [.forRangeDyn "chunk" (.constNat 0) (.constNat 2) (.constNat 1) (body n)] := by rfl

def originalExecution {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) :
    {t : State α // run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
  rfl

def bodyExecution {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat) (initial : State α) :
    {t : State α // run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n)
      (initial.setReg "chunk" .nat [] (fun _ => head)) = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
  rfl

theorem write_address (n head : Nat) (i : TileIndex [n,2048]) :
    (i.1.val+head*n)*2048+i.2.1.val = head*(n*2048)+i.1.val*2048+i.2.1.val := by
  simp only [Nat.add_mul,Nat.mul_assoc]
  omega

theorem original_frame {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ (2*n)*2048 ≤ offset) :
    (originalExecution M n initial).val.mem q offset = initial.mem q offset := by
  simp only [originalExecution]
  exact FP.DenseTile.matrix_frame (2*n) 2048 _ _ _ q offset outside

theorem body_frame {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (initial : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ offset < head*(n*2048) ∨ head*(n*2048)+n*2048 ≤ offset) :
    (bodyExecution M n head initial).val.mem q offset = initial.mem q offset := by
  simp only [bodyExecution,write_address]
  exact ShiftedDenseTile.matrix_frame n 2048 (head*(n*2048)) _ _ _ q offset outside

theorem row_dot {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (left right : State α) (region : RegionName)
    (hx : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (hw : ∀ offset, left.mem region offset = right.mem region offset)
    (globalRow : Fin (2*n)) (localRow : Fin n) (sameRow : globalRow.val = localRow.val+head*n)
    (col : Fin 1024) :
    VeriTile.Bench.Lemmas.ColumnLocalDot.values M (some .fp32) .bf16 .bf16 .fp32 []
      (fun a : TileIndex [2*n,2048] => Cell.read .bf16 (left.mem "x" (a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,1024] => Cell.read .bf16 (left.mem region (b.2.1.val*2048+b.1.val)))
      (globalRow,col,PUnit.unit) =
    VeriTile.Bench.Lemmas.ColumnLocalDot.values M (some .fp32) .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (right.mem "x" (head*(n*2048)+a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,1024] => Cell.read .bf16 (right.mem region (b.2.1.val*2048+b.1.val)))
      (localRow,col,PUnit.unit) := by
  apply VeriTile.Bench.Lemmas.ColumnLocalDot.cell_ext
  · intro t
    simp only
    rw [hx]
    congr 2
    rw [sameRow,Nat.add_mul]
    simp only [Nat.mul_assoc]
    omega
  · intro t
    exact congrArg (Cell.read .bf16) (hw _)

theorem body_same_original {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (left right : State α)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "gate" offset = right.mem "gate" offset)
    (h2 : ∀ offset, left.mem "up" offset = right.mem "up" offset)
    (h3 : ∀ offset, left.mem "down" offset = right.mem "down" offset)
    (i : Fin ((2*n)*2048))
    (low : head*(n*2048) ≤ i.val) (high : i.val < head*(n*2048)+n*2048) :
    (originalExecution M n left).val.mem "out" i.val = (bodyExecution M n head right).val.mem "out" i.val := by
  have normalizedLow : (head*n)*2048 ≤ i.val := by simpa only [Nat.mul_assoc] using low
  have normalizedHigh : i.val < (head*n)*2048+n*2048 := by simpa only [Nat.mul_assoc] using high
  have rowSame : i.val/2048 = (i.val-head*(n*2048))/2048 + head*n := by
    rw [←Nat.mul_assoc]
    omega
  have colSame : i.val%2048 = (i.val-head*(n*2048))%2048 := by
    rw [←Nat.mul_assoc]
    omega
  simp only [originalExecution,bodyExecution,write_address]
  rw [FP.DenseTile.matrix_at_explicit (2*n) 2048 "out" _ _ i.val i.isLt,
    ShiftedDenseTile.matrix_at n 2048 (head*(n*2048)) "out" _ _ i.val low high]
  simp only [ofFloat,toFloat]
  apply congrArg (Cell.mk .bf16)
  apply congrArg (M.cast none .fp32 .bf16)
  apply VeriTile.Bench.Lemmas.ColumnLocalDot.cell_ext
  · intro t
    have gate := row_dot M n head left right "gate" h0 h1
      (FP.DenseTile.matrixIndex (2*n) 2048 i.val i.isLt).1
      (FP.DenseTile.matrixIndex n 2048 (i.val-head*(n*2048)) (by omega)).1 rowSame t
    have up := row_dot M n head left right "up" h0 h2
      (FP.DenseTile.matrixIndex (2*n) 2048 i.val i.isLt).1
      (FP.DenseTile.matrixIndex n 2048 (i.val-head*(n*2048)) (by omega)).1 rowSame t
    dsimp only [FP.DenseTile.matrixIndex] at gate up
    simp only [id_eq,gate,up]
  · intro t
    simp only [FP.DenseTile.matrixIndex,colSame]
    rw [h3]

theorem body_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (a b : State α) (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (a.setReg "chunk" .nat [] (fun _ => head)) = some b)
    (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ offset < head*(n*2048) ∨ head*(n*2048)+n*2048 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (bodyExecution M n head a).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M n head a).property)
  rw [eq]
  exact body_frame M n head a q offset outside

theorem body_same_run {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (left right rout : State α)
    (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (right.setReg "chunk" .nat [] (fun _ => head)) = some rout)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "gate" offset = right.mem "gate" offset)
    (h2 : ∀ offset, left.mem "up" offset = right.mem "up" offset)
    (h3 : ∀ offset, left.mem "down" offset = right.mem "down" offset)
    (i : Fin ((2*n)*2048)) (low : head*(n*2048) ≤ i.val) (high : i.val < head*(n*2048)+n*2048) :
    (originalExecution M n left).val.mem "out" i.val = rout.mem "out" i.val := by
  have eq : rout = (bodyExecution M n head right).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M n head right).property)
  rw [eq]
  exact body_same_original M n head left right h0 h1 h2 h3 i low high

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) where
  s1 : State α
  s2 : State α
  h1 : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (initial.setReg "chunk" .nat [] (fun _ => 0)) = some s1
  h2 : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (s1.setReg "chunk" .nat [] (fun _ => 1)) = some s2

def trace {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) : Trace M n initial := by
  obtain ⟨s1,h1⟩ := bodyExecution M n 0 initial
  obtain ⟨s2,h2⟩ := bodyExecution M n 1 s1
  exact ⟨s1,s2,h1,h2⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (t : Trace M n initial) :
    run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (candidateSource n).surfaceBody initial = some t.s2 := by
  rw [source_decomposition]
  simp only [run,step,evalOp_unfold,Option.bind_some]
  change (range (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) "chunk" 0 2 1 (body n) initial >>= fun z => some z) = some t.s2
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h1,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h2,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (t : Trace M n initial) (i : Fin ((2*n)*2048)) :
    (originalExecution M n initial).val.mem "out" i.val = t.s2.mem "out" i.val := by
  by_cases first : i.val < n*2048
  · rw [body_frame_run M n 1 t.s1 t.s2 t.h2 "out" i.val (Or.inr (Or.inl (by simpa using first)))]
    exact body_same_run M n 0 initial initial t.s1 t.h1 (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) i (by omega) (by simpa using first)
  · have dx : ∀ offset, initial.mem "x" offset = t.s1.mem "x" offset := by
      intro offset; rw [body_frame_run M n 0 initial t.s1 t.h1 "x" offset (Or.inl (by decide))]
    have dg : ∀ offset, initial.mem "gate" offset = t.s1.mem "gate" offset := by
      intro offset; rw [body_frame_run M n 0 initial t.s1 t.h1 "gate" offset (Or.inl (by decide))]
    have du : ∀ offset, initial.mem "up" offset = t.s1.mem "up" offset := by
      intro offset; rw [body_frame_run M n 0 initial t.s1 t.h1 "up" offset (Or.inl (by decide))]
    have dd : ∀ offset, initial.mem "down" offset = t.s1.mem "down" offset := by
      intro offset; rw [body_frame_run M n 0 initial t.s1 t.h1 "down" offset (Or.inl (by decide))]
    have bound := i.isLt
    exact body_same_run M n 1 initial t.s1 t.s2 t.h2 dx dg du dd i (by omega) (by omega)

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (t : Trace M n initial) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ (2*n)*2048 ≤ offset) : t.s2.mem q offset = initial.mem q offset := by
  rw [body_frame_run M n 1 t.s1 t.s2 t.h2 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · exact Or.inr (Or.inr (by omega)))]
  exact body_frame_run M n 0 initial t.s1 t.h1 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · exact Or.inr (Or.inr (by omega)))

theorem original_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n≤8)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 2097152 ≤ bounds "gate")
    (hu : 2097152 ≤ bounds "up") (hd : 2097152 ≤ bounds "down")
    (hy : (2*n)*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (originalSource n).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first
  | exact True.intro
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem body_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (head : Nat) (active : head<2) (bounded : n≤8)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 2097152 ≤ bounds "gate")
    (hu : 2097152 ≤ bounds "up") (hd : 2097152 ≤ bounds "down")
    (hy : (2*n)*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (body n) (initial.setReg "chunk" .nat [] (fun _ => head)) := by
  have groupBound : head*n ≤ n := by
    have h := Nat.mul_le_mul_right n (show head≤1 by omega)
    simpa using h
  simp [body,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first
  | exact True.intro
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n≤8)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 2097152 ≤ bounds "gate")
    (hu : 2097152 ≤ bounds "up") (hd : 2097152 ≤ bounds "down")
    (hy : (2*n)*2048 ≤ bounds "out") (initial : State α) (t : Trace M n initial) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (candidateSource n).surfaceBody initial := by
  rw [source_decomposition]
  have safeRange : Safety.rangeSafe (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds "chunk" 0 2 1 (body n) initial := by
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M n 0 (by decide) bounded bounds hx hg hu hd hy initial, ?_⟩
    rw [t.h1]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M n 1 (by decide) bounded bounds hx hg hu hd hy t.s1, ?_⟩
    rw [t.h2]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp
  apply Safety.traceSafeList_cons_intro
  · simpa [Safety.stepSafe,Safety.safeOp,evalOp_unfold] using safeRange
  · intro u _; simp only [Safety.traceSafeList]

theorem original_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial left : State α) (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some left)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ (2*n)*2048 ≤ offset) : left.mem q offset = initial.mem q offset := by
  have eq : left = (originalExecution M n initial).val := Option.some.inj (executed.symm.trans (originalExecution M n initial).property)
  rw [eq]
  exact original_frame M n initial q offset outside

theorem trace_same_output_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial left : State α) (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some left)
    (t : Trace M n initial) (i : Fin ((2*n)*2048)) : left.mem "out" i.val = t.s2.mem "out" i.val := by
  have eq : left = (originalExecution M n initial).val := Option.some.inj (executed.symm.trans (originalExecution M n initial).property)
  rw [eq]
  exact trace_same_output M n initial t i

def source (candidate : Bool) : ComputeKernel :=
  if candidate then candidateSource 8 else originalSource 8

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[32768],"x"⟩,⟨.bf16,[2097152],"gate"⟩,⟨.bf16,[2097152],"up"⟩,⟨.bf16,[2097152],"down"⟩]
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
#axiomsClean trace_same_output
#axiomsClean trace_frame
#axiomsClean original_safe
#axiomsClean trace_safe
end
end VeriTile.Bench.BugDetection.ben_chunked_tokens.SourceGraph
