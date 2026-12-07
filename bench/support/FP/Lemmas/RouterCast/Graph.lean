import bench.support.FP.PointwiseScratch
import bench.support.FP.DenseTile


namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 8000
set_option maxHeartbeats 4000000

/-- Copies and FP32 loads preserve the stored carrier. BF16 widening uses one
explicit primitive conversion, independently of the source FP32 spelling.
No narrowing conversion or arithmetic primitive is removed. -/
def scalar {α : Type} (M : Algebra α) : Algebra α :=
  {M with
    fp32Load := id
    cast := fun p src dst x =>
      if src=dst then x
      else if (src=.real ∨ src=.fp32) ∧ (dst=.real ∨ dst=.fp32) then x
      else if src=.bf16 ∧ (dst=.real ∨ dst=.fp32) then M.cast (some .fp32) .bf16 .fp32 x
      else M.cast p src dst x}

/-- Each output lane folds the same ordered FP32 scalar products. This selected
software dot interpretation is explicit and makes no native backend claim. -/
def values {α : Type} (M : Algebra α) (left right : FloatDType) :
    (batch : TileShape) → {m k n : Nat} →
    Values α left.toTileDType (batch ++ [m,k]) →
    Values α right.toTileDType (batch ++ [k,n]) →
    Values α .real (batch ++ [m,n])
  | [],_,k,_,a,b => fun (row,col,_) =>
      (List.finRange k).foldl (fun acc t =>
        M.binary (some .fp32) .fp32 .add acc
          (M.binary (some .fp32) .fp32 .mul
            (M.cast (some .fp32) left .fp32 (toFloat left (a (row,t,PUnit.unit))))
            (M.cast (some .fp32) right .fp32 (toFloat right (b (t,col,PUnit.unit))))))
        (M.literal (some .fp32) .fp32 0)
  | _::rest,_,_,_,a,b => fun (head,tail) =>
      values M left right rest (fun i => a (head,i)) (fun i => b (head,i)) tail

def model {α : Type} (M : Algebra α) : Algebra α :=
  {scalar M with
   dot := fun _p {batch} {m} {k} {n} a b =>
     some (values (scalar M) .fp32 .fp32 batch a b)
   dotTyped := fun p left right out options {batch} {m} {k} {n} a b =>
    if (left = .bf16 ∧ right = .bf16 ∨ left = .fp32 ∧ right = .fp32) ∧ out = .fp32 ∧ options = {} then
      Option.some (fun i => ofFloat out (values (scalar M) left right batch a b i))
    else M.dotTyped p left right out options a b}

theorem supported_real {α : Type} (M : Algebra α) (p : Option ComputeDType)
    {batch : TileShape} {m k n : Nat}
    (a : Values α .real (batch ++ [m,k]))
    (b : Values α .real (batch ++ [k,n])) :
    (model M).dot p a b = some (values (scalar M) .fp32 .fp32 batch a b) := rfl

theorem supported {α : Type} (M : Algebra α) (p : Option ComputeDType)
    (left right : FloatDType)
    (types : left=.bf16 ∧ right=.bf16 ∨ left=.fp32 ∧ right=.fp32)
    {batch : TileShape} {m k n : Nat}
    (a : Values α left.toTileDType (batch ++ [m,k]))
    (b : Values α right.toTileDType (batch ++ [k,n])) :
    (model M).dotTyped p left right .fp32 {} a b =
      some (values (scalar M) left right batch a b) := by
  simp [model,types,ofFloat]

theorem cast_same {α : Type} (M : Algebra α) (p : Option ComputeDType)
    (d : FloatDType) (x : α) : (model M).cast p d d x = x := by
  simp [model,scalar]
theorem cast_widen {α : Type} (M : Algebra α) (p : Option ComputeDType) (x : α) :
    (model M).cast p .bf16 .real x = M.cast (some .fp32) .bf16 .fp32 x := by
  simp [model,scalar]

theorem values_widen {α : Type} (M : Algebra α) {m k n : Nat}
    (a : Values α .bf16 [m,k]) (b : Values α .bf16 [k,n]) :
    values (scalar M) .fp32 .fp32 []
      (fun i => M.cast (some .fp32) .bf16 .fp32 (a i))
      (fun i => M.cast (some .fp32) .bf16 .fp32 (b i)) =
    values (scalar M) .bf16 .bf16 [] a b := by
  funext i
  simp only [values,toFloat,scalar]
  simp

#axiomsClean supported
#axiomsClean supported_real
#axiomsClean cast_same
#axiomsClean cast_widen
#axiomsClean values_widen
end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def originalSource (rows cols width : Nat) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vmul_ptr : RegionName := "vmul"
  let vto_copy_ptr : RegionName := "vto_copy"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vmm_ptr : RegionName := "vmm"
  triton {
    r0_z = tl.arange($(cols*width))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(width)) % $(cols)) * $(width)) + (r0_z % $(width))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(cols*width)])
    tl.store($(vmul_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(rows*width))
    r1_value = tl.load($(input0_ptr) + ((((r1_z / $(width)) % $(rows)) * $(width)) + (r1_z % $(width))), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(rows*width)])
    tl.store($(vto_copy_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(cols*width))
    r2_value = tl.load($(vmul_ptr) + ((((r2_z / $(width)) % $(cols)) * $(width)) + (r2_z % $(width))), dtype=tl.bfloat16)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(cols*width)])
    tl.store($(vto_copy_1_ptr) + r2_z, r2_value)
    r3_row = tl.arange($(rows))
    r3_col = tl.arange($(cols))
    r3_lane = tl.arange($(width))
    r3_left = tl.load($(vto_copy_ptr) + (((r3_row[:, None] % $(rows)) * $(width)) + (r3_lane[None, :] % $(width))), dtype=tl.float32)
    r3_right = tl.load($(vto_copy_1_ptr) + (((r3_col[None, :] % $(cols)) * $(width)) + (r3_lane[:, None] % $(width))), dtype=tl.float32)
    r3_value = tl.dot(r3_left, r3_right)
    r3_value = r3_value.to(tl.float32)
    tl.store($(vmm_ptr) + ((r3_row[:, None] * $(cols)) + r3_col[None, :]), r3_value)
    z = tl.arange($(rows*cols))
    value = tl.load($(vmm_ptr) + ((((z / $(cols)) % $(rows)) * $(cols)) + (z % $(cols))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(rows*cols)])
    tl.store($(out_ptr) + z, value)
  }

def original0 (rows cols width : Nat) (n : Nat) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_ptr : RegionName := "vmul"
  triton {
    r0_z = tl.arange($(n))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(width)) % $(cols)) * $(width)) + (r0_z % $(width))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vmul_ptr) + r0_z, r0_value)
  }

def original0Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat) (initial : State α) :
    {final : State α // run (model M) (original0 rows cols width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original0,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean original0Execution

def original1 (rows cols width : Nat) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r1_z = tl.arange($(n))
    r1_value = tl.load($(input0_ptr) + ((((r1_z / $(width)) % $(rows)) * $(width)) + (r1_z % $(width))), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vto_copy_ptr) + r1_z, r1_value)
  }

def original1Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat) (initial : State α) :
    {final : State α // run (model M) (original1 rows cols width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original1,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean original1Execution

def original2 (rows cols width : Nat) (n : Nat) : ComputeKernel :=
  let vmul_ptr : RegionName := "vmul"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r2_z = tl.arange($(n))
    r2_value = tl.load($(vmul_ptr) + ((((r2_z / $(width)) % $(cols)) * $(width)) + (r2_z % $(width))), dtype=tl.bfloat16)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vto_copy_1_ptr) + r2_z, r2_value)
  }

def original2Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat) (initial : State α) :
    {final : State α // run (model M) (original2 rows cols width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original2,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean original2Execution

def original3 (rows cols width : Nat) : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vmm_ptr : RegionName := "vmm"
  triton {
    r3_row = tl.arange($(rows))
    r3_col = tl.arange($(cols))
    r3_lane = tl.arange($(width))
    r3_left = tl.load($(vto_copy_ptr) + (((r3_row[:, None] % $(rows)) * $(width)) + (r3_lane[None, :] % $(width))), dtype=tl.float32)
    r3_right = tl.load($(vto_copy_1_ptr) + (((r3_col[None, :] % $(cols)) * $(width)) + (r3_lane[:, None] % $(width))), dtype=tl.float32)
    r3_value = tl.dot(r3_left, r3_right)
    r3_value = r3_value.to(tl.float32)
    tl.store($(vmm_ptr) + ((r3_row[:, None] * $(cols)) + r3_col[None, :]), r3_value)
  }

def original3Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (initial : State α) :
    {final : State α // run (model M) (original3 rows cols width).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original3,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean original3Execution

def original4 (rows cols width : Nat) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vmm_ptr : RegionName := "vmm"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vmm_ptr) + ((((z / $(cols)) % $(rows)) * $(cols)) + (z % $(cols))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def original4Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat) (initial : State α) :
    {final : State α // run (model M) (original4 rows cols width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original4,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean original4Execution

theorem original_stages (rows cols width : Nat) : (originalSource rows cols width).surfaceBody =
    (original0 rows cols width (cols*width)).surfaceBody ++ ((original1 rows cols width (rows*width)).surfaceBody ++ ((original2 rows cols width (cols*width)).surfaceBody ++ ((original3 rows cols width).surfaceBody ++ ((original4 rows cols width (rows*cols)).surfaceBody)))) := by rfl

def candidateSource (rows cols width : Nat) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vmul_ptr : RegionName := "vmul"
  let vmm_ptr : RegionName := "vmm"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  let candidate_vmm_ptr : RegionName := "candidate_vmm"
  triton {
    r0_z = tl.arange($(cols*width))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(width)) % $(cols)) * $(width)) + (r0_z % $(width))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(cols*width)])
    tl.store($(candidate_vmul_ptr) + r0_z, r0_value)
    r1_row = tl.arange($(rows))
    r1_col = tl.arange($(cols))
    r1_lane = tl.arange($(width))
    r1_left = tl.load($(input0_ptr) + (((r1_row[:, None] % $(rows)) * $(width)) + (r1_lane[None, :] % $(width))), dtype=tl.bfloat16)
    r1_right = tl.load($(candidate_vmul_ptr) + (((r1_col[None, :] % $(cols)) * $(width)) + (r1_lane[:, None] % $(width))), dtype=tl.bfloat16)
    r1_value = tl.dot(r1_left, r1_right)
    r1_value = r1_value.to(tl.float32)
    tl.store($(candidate_vmm_ptr) + ((r1_row[:, None] * $(cols)) + r1_col[None, :]), r1_value)
    z = tl.arange($(rows*cols))
    value = tl.load($(candidate_vmm_ptr) + ((((z / $(cols)) % $(rows)) * $(cols)) + (z % $(cols))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(rows*cols)])
    tl.store($(out_ptr) + z, value)
  }

def candidate0 (rows cols width : Nat) (n : Nat) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  triton {
    r0_z = tl.arange($(n))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(width)) % $(cols)) * $(width)) + (r0_z % $(width))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(candidate_vmul_ptr) + r0_z, r0_value)
  }

def candidate0Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat) (initial : State α) :
    {final : State α // run (model M) (candidate0 rows cols width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate0,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean candidate0Execution

def candidate1 (rows cols width : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  let candidate_vmm_ptr : RegionName := "candidate_vmm"
  triton {
    r1_row = tl.arange($(rows))
    r1_col = tl.arange($(cols))
    r1_lane = tl.arange($(width))
    r1_left = tl.load($(input0_ptr) + (((r1_row[:, None] % $(rows)) * $(width)) + (r1_lane[None, :] % $(width))), dtype=tl.bfloat16)
    r1_right = tl.load($(candidate_vmul_ptr) + (((r1_col[None, :] % $(cols)) * $(width)) + (r1_lane[:, None] % $(width))), dtype=tl.bfloat16)
    r1_value = tl.dot(r1_left, r1_right)
    r1_value = r1_value.to(tl.float32)
    tl.store($(candidate_vmm_ptr) + ((r1_row[:, None] * $(cols)) + r1_col[None, :]), r1_value)
  }

def candidate1Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (initial : State α) :
    {final : State α // run (model M) (candidate1 rows cols width).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate1,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean candidate1Execution

def candidate2 (rows cols width : Nat) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let candidate_vmm_ptr : RegionName := "candidate_vmm"
  triton {
    z = tl.arange($(n))
    value = tl.load($(candidate_vmm_ptr) + ((((z / $(cols)) % $(rows)) * $(cols)) + (z % $(cols))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def candidate2Execution {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat) (initial : State α) :
    {final : State α // run (model M) (candidate2 rows cols width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate2,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,supported,supported_real]
  rfl
#axiomsClean candidate2Execution

theorem candidate_stages (rows cols width : Nat) : (candidateSource rows cols width).surfaceBody =
    (candidate0 rows cols width (cols*width)).surfaceBody ++ ((candidate1 rows cols width).surfaceBody ++ ((candidate2 rows cols width (rows*cols)).surfaceBody)) := by rfl

#axiomsClean original_stages
#axiomsClean candidate_stages
end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def ordinaryIndex (rows width offset : Nat) : Nat := (offset/width%rows)*width+offset%width

theorem ordinaryIndex_eq (rows width offset : Nat) (inside : offset<rows*width) :
    ordinaryIndex rows width offset=offset := by
  have positive : 0<width := by
    by_contra impossible
    have hw : width=0 := by omega
    simp [hw] at inside
  have row : offset/width<rows := (Nat.div_lt_iff_lt_mul positive).mpr inside
  simp only [ordinaryIndex,Nat.mod_eq_of_lt row]
  simpa only [Nat.mul_comm] using Nat.div_add_mod offset width

def scaled {α : Type} (M : Algebra α) (a : α) : α :=
  (model M).binary none .bf16 .mul a
    ((model M).cast none .real .bf16 ((model M).literal none .real 0.02))

theorem original0_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width n : Nat) (initial : State α) (i : Fin n) :
    (original0Execution M rows cols width n initial).val.mem "vmul" i.val =
      Cell.mk .bf16 (scaled M (Cell.read .bf16 (initial.mem "parameter0" (ordinaryIndex cols width i.val)))) := by
  simp only [original0Execution]
  rw [dense_at n "vmul" _ _ i.val i.isLt]
  simp only [scaled,ordinaryIndex,ofFloat,toFloat,cast_same,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv]
  rfl

theorem candidate0_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width n : Nat) (initial : State α) (i : Fin n) :
    (candidate0Execution M rows cols width n initial).val.mem "candidate_vmul" i.val =
      Cell.mk .bf16 (scaled M (Cell.read .bf16 (initial.mem "parameter0" (ordinaryIndex cols width i.val)))) := by
  simp only [candidate0Execution]
  rw [dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simp only [scaled,ordinaryIndex,ofFloat,toFloat,cast_same,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv]
  rfl

theorem original1_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width n : Nat) (initial : State α) (i : Fin n) :
    (original1Execution M rows cols width n initial).val.mem "vto_copy" i.val =
      Cell.mk .real (M.cast (some .fp32) .bf16 .fp32
        (Cell.read .bf16 (initial.mem "input0" (ordinaryIndex rows width i.val)))) := by
  simp only [original1Execution]
  rw [dense_at n "vto_copy" _ _ i.val i.isLt]
  simp only [ordinaryIndex,ofFloat,toFloat,cast_widen,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv]
  rfl

theorem original2_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width n : Nat) (initial : State α) (i : Fin n) :
    (original2Execution M rows cols width n initial).val.mem "vto_copy_1" i.val =
      Cell.mk .real (M.cast (some .fp32) .bf16 .fp32
        (Cell.read .bf16 (initial.mem "vmul" (ordinaryIndex cols width i.val)))) := by
  simp only [original2Execution]
  rw [dense_at n "vto_copy_1" _ _ i.val i.isLt]
  simp only [ordinaryIndex,ofFloat,toFloat,cast_widen,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv]
  rfl

theorem original4_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width n : Nat) (initial : State α) (i : Fin n) :
    (original4Execution M rows cols width n initial).val.mem "out" i.val =
      Cell.mk .real (Cell.read .real (initial.mem "vmm" (ordinaryIndex rows cols i.val))) := by
  simp only [original4Execution]
  rw [dense_at n "out" _ _ i.val i.isLt]
  simp only [ordinaryIndex,ofFloat,toFloat,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv,model,scalar,id_eq]

theorem candidate2_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width n : Nat) (initial : State α) (i : Fin n) :
    (candidate2Execution M rows cols width n initial).val.mem "out" i.val =
      Cell.mk .real (Cell.read .real (initial.mem "candidate_vmm" (ordinaryIndex rows cols i.val))) := by
  simp only [candidate2Execution]
  rw [dense_at n "out" _ _ i.val i.isLt]
  simp only [ordinaryIndex,ofFloat,toFloat,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv,model,scalar,id_eq]

#axiomsClean ordinaryIndex_eq
#axiomsClean original0_at
#axiomsClean candidate0_at
#axiomsClean original1_at
#axiomsClean original2_at
#axiomsClean original4_at
#axiomsClean candidate2_at
end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The DSL's float32 loads/stores use real cells with explicit FP32 compute
precision. The typed BF16 dot keeps BF16 cells. -/
def stored {α : Type} [Inhabited α] (d : FloatDType) (cell : Cell α) : α :=
  if d=.fp32 then Cell.read .real cell else toFloat d (Cell.read d.toTileDType cell)

def loadLeft {α : Type} [Inhabited α] (d : FloatDType) (state : State α) (region : RegionName)
    (rows width : Nat) : Values α d.toTileDType [rows,width] :=
  fun i => ofFloat d (stored d (state.mem region (i.1.val%rows*width+i.2.1.val%width)))
def loadRight {α : Type} [Inhabited α] (d : FloatDType) (state : State α) (region : RegionName)
    (cols width : Nat) : Values α d.toTileDType [width,cols] :=
  fun i => ofFloat d (stored d (state.mem region (i.2.1.val%cols*width+i.1.val%width)))

theorem model_load {α : Type} (M : Algebra α) (a : α) : (model M).fp32Load a=a := rfl

theorem cast_real {α : Type} (M : Algebra α) (p : Option ComputeDType) (a : α) :
    (model M).cast p .fp32 .real a=a := by simp [model,scalar]

theorem original3_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width : Nat) (initial : State α) (i : Fin (rows*cols)) :
    (original3Execution M rows cols width initial).val.mem "vmm" i.val =
      Cell.mk .real (values (scalar M) .fp32 .fp32 []
        (loadLeft .fp32 initial "vto_copy" rows width)
        (loadRight .fp32 initial "vto_copy_1" cols width)
        (FP.DenseTile.matrixIndex rows cols i.val i.isLt)) := by
  simp only [original3Execution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "vmm" _ _ i.val i.isLt]
  simp only [loadLeft,loadRight,stored,ofFloat,toFloat,cast_same,cast_real,model_load,id_eq,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv]
  rfl

theorem candidate1_at {α : Type} [Inhabited α] (M : Algebra α)
    (rows cols width : Nat) (initial : State α) (i : Fin (rows*cols)) :
    (candidate1Execution M rows cols width initial).val.mem "candidate_vmm" i.val =
      Cell.mk .real (values (scalar M) .bf16 .bf16 []
        (loadLeft .bf16 initial "input0" rows width)
        (loadRight .bf16 initial "candidate_vmul" cols width)
        (FP.DenseTile.matrixIndex rows cols i.val i.isLt)) := by
  simp only [candidate1Execution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "candidate_vmm" _ _ i.val i.isLt]
  simp only [loadLeft,loadRight,stored,ofFloat,toFloat,cast_same,cast_real,model_load,id_eq,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv]
  rfl

#axiomsClean cast_real
#axiomsClean model_load
#axiomsClean original3_at
#axiomsClean candidate1_at
end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

structure OriginalTrace {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  s3 : State α
  s4 : State α
  h0 : run (model M) (original0 rows cols width (cols*width)).surfaceBody initial = some s0
  h1 : run (model M) (original1 rows cols width (rows*width)).surfaceBody s0 = some s1
  h2 : run (model M) (original2 rows cols width (cols*width)).surfaceBody s1 = some s2
  h3 : run (model M) (original3 rows cols width).surfaceBody s2 = some s3
  h4 : run (model M) (original4 rows cols width (rows*cols)).surfaceBody s3 = some s4

def originalTrace {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (initial : State α) : OriginalTrace M rows cols width initial := by
  obtain ⟨s0,h0⟩ := original0Execution M rows cols width (cols*width) initial
  obtain ⟨s1,h1⟩ := original1Execution M rows cols width (rows*width) s0
  obtain ⟨s2,h2⟩ := original2Execution M rows cols width (cols*width) s1
  obtain ⟨s3,h3⟩ := original3Execution M rows cols width s2
  obtain ⟨s4,h4⟩ := original4Execution M rows cols width (rows*cols) s3
  exact ⟨s0,s1,s2,s3,s4,h0,h1,h2,h3,h4⟩

theorem original_trace_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : OriginalTrace M rows cols width initial) :
    run (model M) (originalSource rows cols width).surfaceBody initial = some t.s4 := by
  rw [original_stages]
  rw [run_append,t.h0]
  simp only [Option.bind_some]
  rw [run_append,t.h1]
  simp only [Option.bind_some]
  rw [run_append,t.h2]
  simp only [Option.bind_some]
  rw [run_append,t.h3]
  simp only [Option.bind_some]
  exact t.h4

theorem original0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original0 rows cols width n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul" ∨ n≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (original0Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original0Execution M rows cols width n initial).property)
  rw [same]
  simp only [original0Execution]
  exact dense_frame n "vmul" _ _ q offset outside
#axiomsClean original0_frame_run

theorem original1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original1 rows cols width n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy" ∨ n≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (original1Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original1Execution M rows cols width n initial).property)
  rw [same]
  simp only [original1Execution]
  exact dense_frame n "vto_copy" _ _ q offset outside
#axiomsClean original1_frame_run

theorem original2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original2 rows cols width n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_1" ∨ n≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (original2Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original2Execution M rows cols width n initial).property)
  rw [same]
  simp only [original2Execution]
  exact dense_frame n "vto_copy_1" _ _ q offset outside
#axiomsClean original2_frame_run

theorem original3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial final : State α) (executed : run (model M) (original3 rows cols width).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmm" ∨ rows*cols≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (original3Execution M rows cols width initial).val :=
    Option.some.inj (executed.symm.trans (original3Execution M rows cols width initial).property)
  rw [same]
  simp only [original3Execution]
  exact FP.DenseTile.matrix_frame rows cols "vmm" _ _ q offset outside
#axiomsClean original3_frame_run

theorem original4_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original4 rows cols width n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"out" ∨ n≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (original4Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original4Execution M rows cols width n initial).property)
  rw [same]
  simp only [original4Execution]
  exact dense_frame n "out" _ _ q offset outside
#axiomsClean original4_frame_run

#axiomsClean originalTrace
#axiomsClean original_trace_run

structure CandidateTrace {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  h0 : run (model M) (candidate0 rows cols width (cols*width)).surfaceBody initial = some s0
  h1 : run (model M) (candidate1 rows cols width).surfaceBody s0 = some s1
  h2 : run (model M) (candidate2 rows cols width (rows*cols)).surfaceBody s1 = some s2

def candidateTrace {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (initial : State α) : CandidateTrace M rows cols width initial := by
  obtain ⟨s0,h0⟩ := candidate0Execution M rows cols width (cols*width) initial
  obtain ⟨s1,h1⟩ := candidate1Execution M rows cols width s0
  obtain ⟨s2,h2⟩ := candidate2Execution M rows cols width (rows*cols) s1
  exact ⟨s0,s1,s2,h0,h1,h2⟩

theorem candidate_trace_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : CandidateTrace M rows cols width initial) :
    run (model M) (candidateSource rows cols width).surfaceBody initial = some t.s2 := by
  rw [candidate_stages]
  rw [run_append,t.h0]
  simp only [Option.bind_some]
  rw [run_append,t.h1]
  simp only [Option.bind_some]
  exact t.h2

theorem candidate0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (candidate0 rows cols width n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul" ∨ n≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (candidate0Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate0Execution M rows cols width n initial).property)
  rw [same]
  simp only [candidate0Execution]
  exact dense_frame n "candidate_vmul" _ _ q offset outside
#axiomsClean candidate0_frame_run

theorem candidate1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial final : State α) (executed : run (model M) (candidate1 rows cols width).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmm" ∨ rows*cols≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (candidate1Execution M rows cols width initial).val :=
    Option.some.inj (executed.symm.trans (candidate1Execution M rows cols width initial).property)
  rw [same]
  simp only [candidate1Execution]
  exact FP.DenseTile.matrix_frame rows cols "candidate_vmm" _ _ q offset outside
#axiomsClean candidate1_frame_run

theorem candidate2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (candidate2 rows cols width n).surfaceBody initial = some final)
    (q : RegionName) (offset : Nat) (outside : q≠"out" ∨ n≤offset) :
    final.mem q offset = initial.mem q offset := by
  have same : final = (candidate2Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate2Execution M rows cols width n initial).property)
  rw [same]
  simp only [candidate2Execution]
  exact dense_frame n "out" _ _ q offset outside
#axiomsClean candidate2_frame_run

#axiomsClean candidateTrace
#axiomsClean candidate_trace_run

end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

theorem linear_lt (rows cols : Nat) (i : Fin rows) (j : Fin cols) :
    i.val*cols+j.val<rows*cols := by
  simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using
    TileShape.linearIndex_lt [rows,cols] (i,j,PUnit.unit)


theorem original0_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original0 rows cols width n).surfaceBody initial = some final)
    (i : Fin n) : final.mem "vmul" i.val =
    Cell.mk .bf16 (scaled M (Cell.read .bf16 (initial.mem "parameter0" (ordinaryIndex cols width i.val)))) := by
  have same : final = (original0Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original0Execution M rows cols width n initial).property)
  rw [same]
  exact original0_at M rows cols width n initial i

theorem original1_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original1 rows cols width n).surfaceBody initial = some final)
    (i : Fin n) : final.mem "vto_copy" i.val =
    Cell.mk .real (M.cast (some .fp32) .bf16 .fp32 (Cell.read .bf16 (initial.mem "input0" (ordinaryIndex rows width i.val)))) := by
  have same : final = (original1Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original1Execution M rows cols width n initial).property)
  rw [same]
  exact original1_at M rows cols width n initial i

theorem original2_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original2 rows cols width n).surfaceBody initial = some final)
    (i : Fin n) : final.mem "vto_copy_1" i.val =
    Cell.mk .real (M.cast (some .fp32) .bf16 .fp32 (Cell.read .bf16 (initial.mem "vmul" (ordinaryIndex cols width i.val)))) := by
  have same : final = (original2Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original2Execution M rows cols width n initial).property)
  rw [same]
  exact original2_at M rows cols width n initial i

theorem original3_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial final : State α) (executed : run (model M) (original3 rows cols width).surfaceBody initial = some final)
    (i : Fin (rows*cols)) : final.mem "vmm" i.val =
    Cell.mk .real (values (scalar M) .fp32 .fp32 [] (loadLeft .fp32 initial "vto_copy" rows width) (loadRight .fp32 initial "vto_copy_1" cols width) (FP.DenseTile.matrixIndex rows cols i.val i.isLt)) := by
  have same : final = (original3Execution M rows cols width initial).val :=
    Option.some.inj (executed.symm.trans (original3Execution M rows cols width initial).property)
  rw [same]
  exact original3_at M rows cols width initial i

theorem original4_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (original4 rows cols width n).surfaceBody initial = some final)
    (i : Fin n) : final.mem "out" i.val =
    Cell.mk .real (Cell.read .real (initial.mem "vmm" (ordinaryIndex rows cols i.val))) := by
  have same : final = (original4Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (original4Execution M rows cols width n initial).property)
  rw [same]
  exact original4_at M rows cols width n initial i

theorem candidate0_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (candidate0 rows cols width n).surfaceBody initial = some final)
    (i : Fin n) : final.mem "candidate_vmul" i.val =
    Cell.mk .bf16 (scaled M (Cell.read .bf16 (initial.mem "parameter0" (ordinaryIndex cols width i.val)))) := by
  have same : final = (candidate0Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate0Execution M rows cols width n initial).property)
  rw [same]
  exact candidate0_at M rows cols width n initial i

theorem candidate1_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial final : State α) (executed : run (model M) (candidate1 rows cols width).surfaceBody initial = some final)
    (i : Fin (rows*cols)) : final.mem "candidate_vmm" i.val =
    Cell.mk .real (values (scalar M) .bf16 .bf16 [] (loadLeft .bf16 initial "input0" rows width) (loadRight .bf16 initial "candidate_vmul" cols width) (FP.DenseTile.matrixIndex rows cols i.val i.isLt)) := by
  have same : final = (candidate1Execution M rows cols width initial).val :=
    Option.some.inj (executed.symm.trans (candidate1Execution M rows cols width initial).property)
  rw [same]
  exact candidate1_at M rows cols width initial i

theorem candidate2_at_run {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (n : Nat)
    (initial final : State α) (executed : run (model M) (candidate2 rows cols width n).surfaceBody initial = some final)
    (i : Fin n) : final.mem "out" i.val =
    Cell.mk .real (Cell.read .real (initial.mem "candidate_vmm" (ordinaryIndex rows cols i.val))) := by
  have same : final = (candidate2Execution M rows cols width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate2Execution M rows cols width n initial).property)
  rw [same]
  exact candidate2_at M rows cols width n initial i

theorem original_input_copy {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : OriginalTrace M rows cols width initial) (i : Fin (rows*width)) :
    t.s2.mem "vto_copy" i.val = Cell.mk .real
      (M.cast (some .fp32) .bf16 .fp32 (Cell.read .bf16 (initial.mem "input0" i.val))) := by
  rw [original2_frame_run M rows cols width (cols*width) t.s1 t.s2 t.h2 "vto_copy" i.val (Or.inl (by decide))]
  rw [original1_at_run M rows cols width (rows*width) t.s0 t.s1 t.h1 i]
  rw [ordinaryIndex_eq rows width i.val i.isLt]
  rw [original0_frame_run M rows cols width (cols*width) initial t.s0 t.h0 "input0" i.val (Or.inl (by decide))]

theorem original_weight_copy {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : OriginalTrace M rows cols width initial) (i : Fin (cols*width)) :
    t.s2.mem "vto_copy_1" i.val = Cell.mk .real
      (M.cast (some .fp32) .bf16 .fp32 (scaled M (Cell.read .bf16 (initial.mem "parameter0" i.val)))) := by
  rw [original2_at_run M rows cols width (cols*width) t.s1 t.s2 t.h2 i]
  rw [ordinaryIndex_eq cols width i.val i.isLt]
  rw [original1_frame_run M rows cols width (rows*width) t.s0 t.s1 t.h1 "vmul" i.val (Or.inl (by decide))]
  rw [original0_at_run M rows cols width (cols*width) initial t.s0 t.h0 i]
  rw [ordinaryIndex_eq cols width i.val i.isLt,Cell.read_same]

def scaledRight {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (cols width : Nat) : Values α .bf16 [width,cols] :=
  fun i => scaled M (Cell.read .bf16 (initial.mem "parameter0" (i.2.1.val*width+i.1.val)))

theorem original_left_values {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : OriginalTrace M rows cols width initial) :
    loadLeft .fp32 t.s2 "vto_copy" rows width =
      fun i => M.cast (some .fp32) .bf16 .fp32 (loadLeft .bf16 initial "input0" rows width i) := by
  funext i
  simp only [loadLeft,stored,ofFloat,toFloat,Nat.mod_eq_of_lt i.1.isLt,Nat.mod_eq_of_lt i.2.1.isLt]
  rw [original_input_copy M rows cols width initial t ⟨_,linear_lt rows width i.1 i.2.1⟩,Cell.read_same]
  simp [FloatDType.toTileDType]

theorem original_right_values {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : OriginalTrace M rows cols width initial) :
    loadRight .fp32 t.s2 "vto_copy_1" cols width =
      fun i => M.cast (some .fp32) .bf16 .fp32 (scaledRight M initial cols width i) := by
  funext i
  simp only [loadRight,scaledRight,stored,ofFloat,toFloat,Nat.mod_eq_of_lt i.1.isLt,Nat.mod_eq_of_lt i.2.1.isLt]
  rw [original_weight_copy M rows cols width initial t ⟨_,linear_lt cols width i.2.1 i.1⟩,Cell.read_same]
  simp [FloatDType.toTileDType]

theorem candidate_left_values {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : CandidateTrace M rows cols width initial) :
    loadLeft .bf16 t.s0 "input0" rows width = loadLeft .bf16 initial "input0" rows width := by
  funext i
  simp only [loadLeft,stored,ofFloat,toFloat]
  rw [candidate0_frame_run M rows cols width (cols*width) initial t.s0 t.h0 "input0" _ (Or.inl (by decide))]

theorem candidate_right_values {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : CandidateTrace M rows cols width initial) :
    loadRight .bf16 t.s0 "candidate_vmul" cols width = scaledRight M initial cols width := by
  funext i
  simp only [loadRight,scaledRight,stored,ofFloat,toFloat,Nat.mod_eq_of_lt i.1.isLt,Nat.mod_eq_of_lt i.2.1.isLt]
  have inside := linear_lt cols width i.2.1 i.1
  rw [candidate0_at_run M rows cols width (cols*width) initial t.s0 t.h0 ⟨_,inside⟩,
    ordinaryIndex_eq cols width _ inside]
  simp [FloatDType.toTileDType]

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (left : OriginalTrace M rows cols width initial)
    (right : CandidateTrace M rows cols width initial) (i : Fin (rows*cols)) :
    left.s4.mem "out" i.val = right.s2.mem "out" i.val := by
  rw [original4_at_run M rows cols width (rows*cols) left.s3 left.s4 left.h4 i,
    candidate2_at_run M rows cols width (rows*cols) right.s1 right.s2 right.h2 i,
    ordinaryIndex_eq rows cols i.val i.isLt]
  rw [original3_at_run M rows cols width left.s2 left.s3 left.h3 i,
    candidate1_at_run M rows cols width right.s0 right.s1 right.h1 i]
  simp only [Cell.read_same]
  rw [original_left_values M rows cols width initial left,
    original_right_values M rows cols width initial left,
    candidate_left_values M rows cols width initial right,
    candidate_right_values M rows cols width initial right]
  exact congrArg (Cell.mk .real)
    (congrFun (values_widen M (m := rows) (k := width) (n := cols)
      (loadLeft .bf16 initial "input0" rows width) (scaledRight M initial cols width))
      (FP.DenseTile.matrixIndex rows cols i.val i.isLt))

#axiomsClean original0_at_run

#axiomsClean original1_at_run

#axiomsClean original2_at_run

#axiomsClean original3_at_run

#axiomsClean original4_at_run

#axiomsClean candidate0_at_run

#axiomsClean candidate1_at_run

#axiomsClean candidate2_at_run

#axiomsClean linear_lt

#axiomsClean original_input_copy

#axiomsClean original_weight_copy

#axiomsClean original_left_values

#axiomsClean original_right_values

#axiomsClean candidate_left_values

#axiomsClean candidate_right_values

#axiomsClean trace_same_output

end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

theorem productIndex_lt (rows width a b : Nat) (hr : 0<rows) (hw : 0<width) :
    (a%rows)*width+b%width<rows*width :=
  linear_lt rows width ⟨a%rows,Nat.mod_lt _ hr⟩ ⟨b%width,Nat.mod_lt _ hw⟩

theorem original0_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (n : Nat)
    (bounds : RegionName → Nat) (hr0 : cols*width≤bounds "parameter0")
    (hw : n≤bounds "vmul") (initial : State α) :
    Safety.traceSafeList (model M) bounds (original0 rows cols width n).surfaceBody initial := by
  simp [original0,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i
    exact (productIndex_lt cols width (i.val/width) i.val pc pw).trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem original1_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (n : Nat)
    (bounds : RegionName → Nat) (hr0 : rows*width≤bounds "input0")
    (hw : n≤bounds "vto_copy") (initial : State α) :
    Safety.traceSafeList (model M) bounds (original1 rows cols width n).surfaceBody initial := by
  simp [original1,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i
    exact (productIndex_lt rows width (i.val/width) i.val pr pw).trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem original2_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (n : Nat)
    (bounds : RegionName → Nat) (hr0 : cols*width≤bounds "vmul")
    (hw : n≤bounds "vto_copy_1") (initial : State α) :
    Safety.traceSafeList (model M) bounds (original2 rows cols width n).surfaceBody initial := by
  simp [original2,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i
    exact (productIndex_lt cols width (i.val/width) i.val pc pw).trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem original3_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : rows*width≤bounds "vto_copy") (hr1 : cols*width≤bounds "vto_copy_1")
    (hw : rows*cols≤bounds "vmm") (initial : State α) :
    Safety.traceSafeList (model M) bounds (original3 rows cols width).surfaceBody initial := by
  simp [original3,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i k
    first
    | exact (productIndex_lt rows width i.val k.val pr pw).trans_le hr0
    | exact (linear_lt rows width i k).trans_le hr0
  · intro i k
    first
    | exact (productIndex_lt cols width k.val i.val pc pw).trans_le hr1
    | exact (linear_lt cols width k i).trans_le hr1
  · intro i j
    exact (linear_lt rows cols i j).trans_le hw

theorem original4_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (n : Nat)
    (bounds : RegionName → Nat) (hr0 : rows*cols≤bounds "vmm")
    (hw : n≤bounds "out") (initial : State α) :
    Safety.traceSafeList (model M) bounds (original4 rows cols width n).surfaceBody initial := by
  simp [original4,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i
    exact (productIndex_lt rows cols (i.val/cols) i.val pr pc).trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem candidate0_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (n : Nat)
    (bounds : RegionName → Nat) (hr0 : cols*width≤bounds "parameter0")
    (hw : n≤bounds "candidate_vmul") (initial : State α) :
    Safety.traceSafeList (model M) bounds (candidate0 rows cols width n).surfaceBody initial := by
  simp [candidate0,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i
    exact (productIndex_lt cols width (i.val/width) i.val pc pw).trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem candidate1_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : rows*width≤bounds "input0") (hr1 : cols*width≤bounds "candidate_vmul")
    (hw : rows*cols≤bounds "candidate_vmm") (initial : State α) :
    Safety.traceSafeList (model M) bounds (candidate1 rows cols width).surfaceBody initial := by
  simp [candidate1,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i k
    first
    | exact (productIndex_lt rows width i.val k.val pr pw).trans_le hr0
    | exact (linear_lt rows width i k).trans_le hr0
  · intro i k
    first
    | exact (productIndex_lt cols width k.val i.val pc pw).trans_le hr1
    | exact (linear_lt cols width k i).trans_le hr1
  · intro i j
    exact (linear_lt rows cols i j).trans_le hw

theorem candidate2_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat) (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (n : Nat)
    (bounds : RegionName → Nat) (hr0 : rows*cols≤bounds "candidate_vmm")
    (hw : n≤bounds "out") (initial : State α) :
    Safety.traceSafeList (model M) bounds (candidate2 rows cols width n).surfaceBody initial := by
  simp [candidate2,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,supported,supported_real]
  try simp only [Safety.safeOp.eq_def]
  try simp only [true_and, and_true]
  repeat' apply And.intro
  · intro i
    exact (productIndex_lt rows cols (i.val/cols) i.val pr pc).trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem original_trace_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (bounds : RegionName → Nat)
    (h0 : cols*width≤bounds "parameter0")
    (h1 : rows*width≤bounds "input0")
    (h2 : cols*width≤bounds "vmul")
    (h3 : rows*width≤bounds "vto_copy")
    (h4 : cols*width≤bounds "vto_copy_1")
    (h5 : rows*cols≤bounds "vmm")
    (h6 : rows*cols≤bounds "out")
    (initial : State α) (t : OriginalTrace M rows cols width initial) :
    Safety.traceSafeList (model M) bounds (originalSource rows cols width).surfaceBody initial := by
  rw [original_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨original0_safe M rows cols width pr pc pw (cols*width) bounds h0 h2 initial,?_⟩
  intro z0 hz0
  have eq0 : z0=t.s0 := Option.some.inj (hz0.symm.trans t.h0)
  subst z0
  rw [Safety.traceSafeList_append]
  refine ⟨original1_safe M rows cols width pr pc pw (rows*width) bounds h1 h3 t.s0,?_⟩
  intro z1 hz1
  have eq1 : z1=t.s1 := Option.some.inj (hz1.symm.trans t.h1)
  subst z1
  rw [Safety.traceSafeList_append]
  refine ⟨original2_safe M rows cols width pr pc pw (cols*width) bounds h2 h4 t.s1,?_⟩
  intro z2 hz2
  have eq2 : z2=t.s2 := Option.some.inj (hz2.symm.trans t.h2)
  subst z2
  rw [Safety.traceSafeList_append]
  refine ⟨original3_safe M rows cols width pr pc pw bounds h3 h4 h5 t.s2,?_⟩
  intro z3 hz3
  have eq3 : z3=t.s3 := Option.some.inj (hz3.symm.trans t.h3)
  subst z3
  exact original4_safe M rows cols width pr pc pw (rows*cols) bounds h5 h6 t.s3

theorem candidate_trace_safe {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (pr : 0<rows) (pc : 0<cols) (pw : 0<width) (bounds : RegionName → Nat)
    (h0 : cols*width≤bounds "parameter0")
    (h1 : rows*width≤bounds "input0")
    (h2 : cols*width≤bounds "candidate_vmul")
    (h3 : rows*cols≤bounds "candidate_vmm")
    (h4 : rows*cols≤bounds "out")
    (initial : State α) (t : CandidateTrace M rows cols width initial) :
    Safety.traceSafeList (model M) bounds (candidateSource rows cols width).surfaceBody initial := by
  rw [candidate_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨candidate0_safe M rows cols width pr pc pw (cols*width) bounds h0 h2 initial,?_⟩
  intro z0 hz0
  have eq0 : z0=t.s0 := Option.some.inj (hz0.symm.trans t.h0)
  subst z0
  rw [Safety.traceSafeList_append]
  refine ⟨candidate1_safe M rows cols width pr pc pw bounds h1 h2 h3 t.s0,?_⟩
  intro z1 hz1
  have eq1 : z1=t.s1 := Option.some.inj (hz1.symm.trans t.h1)
  subst z1
  exact candidate2_safe M rows cols width pr pc pw (rows*cols) bounds h3 h4 t.s1

#axiomsClean original0_safe

#axiomsClean original1_safe

#axiomsClean original2_safe

#axiomsClean original3_safe

#axiomsClean original4_safe

#axiomsClean original_trace_safe

#axiomsClean candidate0_safe

#axiomsClean candidate1_safe

#axiomsClean candidate2_safe

#axiomsClean candidate_trace_safe

#axiomsClean productIndex_lt
end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
namespace VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph
open VeriTile Triton
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem original_trace_frame {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : OriginalTrace M rows cols width initial) (q : RegionName) (offset : Nat)
    (h0 : q≠"vmul" ∨ cols*width≤offset)
    (h1 : q≠"vto_copy" ∨ rows*width≤offset)
    (h2 : q≠"vto_copy_1" ∨ cols*width≤offset)
    (h3 : q≠"vmm" ∨ rows*cols≤offset)
    (h4 : q≠"out" ∨ rows*cols≤offset)
    : t.s4.mem q offset = initial.mem q offset := by
  rw [original4_frame_run M rows cols width (rows*cols) t.s3 t.s4 t.h4 q offset h4]
  rw [original3_frame_run M rows cols width t.s2 t.s3 t.h3 q offset h3]
  rw [original2_frame_run M rows cols width (cols*width) t.s1 t.s2 t.h2 q offset h2]
  rw [original1_frame_run M rows cols width (rows*width) t.s0 t.s1 t.h1 q offset h1]
  rw [original0_frame_run M rows cols width (cols*width) initial t.s0 t.h0 q offset h0]
#axiomsClean original_trace_frame

theorem candidate_trace_frame {α : Type} [Inhabited α] (M : Algebra α) (rows cols width : Nat)
    (initial : State α) (t : CandidateTrace M rows cols width initial) (q : RegionName) (offset : Nat)
    (h0 : q≠"candidate_vmul" ∨ cols*width≤offset)
    (h1 : q≠"candidate_vmm" ∨ rows*cols≤offset)
    (h2 : q≠"out" ∨ rows*cols≤offset)
    : t.s2.mem q offset = initial.mem q offset := by
  rw [candidate2_frame_run M rows cols width (rows*cols) t.s1 t.s2 t.h2 q offset h2]
  rw [candidate1_frame_run M rows cols width t.s0 t.s1 t.h1 q offset h1]
  rw [candidate0_frame_run M rows cols width (cols*width) initial t.s0 t.h0 q offset h0]
#axiomsClean candidate_trace_frame

end
end VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph