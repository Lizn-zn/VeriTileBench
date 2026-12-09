import bench.support.FP.Lemmas.RouterCast.Graph
import bench.support.FP.Lemmas.WgradAccum.WordLaws
import bench.support.FP.DenseTile
import Mathlib.Tactic.FinCases
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.PortTable

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

/-- The active storage format selects its word component. Constructors fill the
other component deterministically, so public observations retain the full carrier.
Arbitrary inputs need no extra well-formedness or finite-word restriction. -/
abbrev Carrier := FP.Value .bf16 × FP.Value .fp32
instance : Inhabited Carrier := ⟨(FP.Value.zero .bf16,FP.Value.zero .fp32)⟩
def value16 (x : FP.Value .bf16) : Carrier := (x,FP.cast .fp32 .ieeeValue x)
def value32 (x : FP.Value .fp32) : Carrier := (FP.cast .bf16 .ieeeValue x,x)

noncomputable def word (rest : Algebra Carrier) : Algebra Carrier :=
  {rest with
    literal := fun _p d x =>
      if x=0 then if d=.bf16 then value16 (.zero .bf16) else value32 (.zero .fp32)
      else if x=1 then if d=.bf16 then value16 (FP.ScalarOpsLaws.one .bf16) else value32 (FP.ScalarOpsLaws.one .fp32)
      else rest.literal _p d x
    cast := fun p src dst x =>
      match src,dst with
      | .bf16,.fp32 | .bf16,.real => value32 (FP.cast .fp32 .ieeeValue x.1)
      | .fp32,.bf16 | .real,.bf16 => value16 (FP.cast .bf16 .ieeeValue x.2)
      | _,_ => rest.cast p src dst x
    binary := fun p d op a b =>
      match d,op with
      | .fp32,.mul | .real,.mul => value32 (FP.mul .ieeeValue a.2 b.2)
      | .fp32,.add | .real,.add => value32 (FP.add .ieeeValue a.2 b.2)
      | .bf16,.mul => value16 (FP.mul .ieeeValue a.1 b.1)
      | .bf16,.add => value16 (FP.add .ieeeValue a.1 b.1)
      | _,_ => rest.binary p d op a b}

def model (rest : Algebra Carrier) : Algebra Carrier :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.model (word rest)

theorem model_load (rest : Algebra Carrier) (a : Carrier) : (model rest).fp32Load a=a := rfl
theorem cast_same (rest : Algebra Carrier) (p : Option ComputeDType) (d : FloatDType) (a : Carrier) :
    (model rest).cast p d d a=a :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.cast_same (word rest) p d a
theorem cast_narrow (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).cast p .fp32 .bf16 a=value16 (FP.cast .bf16 .ieeeValue a.2) := rfl
theorem cast_narrow_real (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).cast p .real .bf16 a=value16 (FP.cast .bf16 .ieeeValue a.2) := rfl
theorem literal_one (rest : Algebra Carrier) (p : Option ComputeDType) :
    (model rest).literal p .real 1=value32 (FP.ScalarOpsLaws.one .fp32) := by
  norm_num [model,VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.model,
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar,word,show FloatDType.real≠.bf16 by decide]
theorem narrow_one : FP.cast .bf16 .ieeeValue (FP.ScalarOpsLaws.one .fp32)=FP.ScalarOpsLaws.one .bf16 := by kernel_decide
theorem model_mul16 (rest : Algebra Carrier) (p : Option ComputeDType) (a b : Carrier) :
    (model rest).binary p .bf16 .mul a b=value16 (FP.mul .ieeeValue a.1 b.1) := rfl

theorem narrowed_mul_one (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).binary p .bf16 .mul ((model rest).cast p .fp32 .bf16 a)
      ((model rest).cast p .real .bf16 ((model rest).literal p .real 1)) =
    (model rest).cast p .fp32 .bf16 a := by
  simp only [literal_one,cast_narrow,cast_narrow_real,model_mul16,value16,value32,narrow_one]
  exact congrArg value16
    (VeriTile.Bench.Lemmas.WgradAccum.SourceGraph.WordResults.mul_cast_one .bf16 a.2)

theorem scalar_mul_comm (rest : Algebra Carrier) (a b : Carrier) :
    (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar (word rest)).binary
      (some .fp32) .fp32 .mul a b =
    (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar (word rest)).binary
      (some .fp32) .fp32 .mul b a :=
  congrArg value32 (FP.ScalarOpsLaws.mul_comm .ieeeValue a.2 b.2)

theorem dot_supported (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .bf16 [m,k]) (b : Values Carrier .bf16 [k,n]) :
    (model rest).dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b =
      some (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
        (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar (word rest))
        .bf16 .bf16 [] a b) :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.supported
    (word rest) p .bf16 .bf16 (Or.inl ⟨rfl,rfl⟩) (batch := []) (m := m) (k := k) (n := n) a b

#axiomsClean model_load
#axiomsClean cast_same
#axiomsClean cast_narrow
#axiomsClean cast_narrow_real
#axiomsClean literal_one
#axiomsClean narrow_one
#axiomsClean model_mul16
#axiomsClean narrowed_mul_one
#axiomsClean scalar_mul_comm
#axiomsClean dot_supported
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem block_offset_injective (rows cols base : Nat) :
    Function.Injective (fun j : TileIndex [rows,cols] => base+j.1.val*cols+j.2.1.val) := by
  intro i j eq
  apply FP.DenseTile.linearIndex_injective [rows,cols]
  simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
  apply Nat.add_left_cancel (n := base)
  simpa only [Nat.add_assoc] using eq

theorem block_at {α : Type} (rows cols base : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (initial : State α) (i : Fin (rows*cols)) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun s j => s.write r (base+j.1.val*cols+j.2.1.val) (values j)) initial).mem r (base+i.val) =
      values (FP.DenseTile.matrixIndex rows cols i.val i.isLt) := by
  have fact := State.scatter_readback r
    (fun j : TileIndex [rows,cols] => base+j.1.val*cols+j.2.1.val) values initial
    (FP.DenseTile.matrixIndex rows cols i.val i.isLt) (block_offset_injective rows cols base)
  have offsetEq : base+(FP.DenseTile.matrixIndex rows cols i.val i.isLt).1.val*cols+
      (FP.DenseTile.matrixIndex rows cols i.val i.isLt).2.1.val = base+i.val := by
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,Nat.add_assoc] using
      congrArg (fun x => base+x) (FP.DenseTile.matrixIndex_offset rows cols i.val i.isLt)
  simpa only [offsetEq] using fact

theorem block_frame {α : Type} (rows cols base : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (initial : State α) (q : RegionName) (offset : Nat)
    (outside : q≠r ∨ offset<base ∨ base+rows*cols≤offset) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun s j => s.write r (base+j.1.val*cols+j.2.1.val) (values j)) initial).mem q offset =
      initial.mem q offset := by
  apply State.scatter_frame
  rcases outside with h | h | h
  · exact Or.inl h
  · exact Or.inr fun i _ => by omega
  · refine Or.inr fun i _ => ?_
    have bound := VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.linear_lt rows cols i.1 i.2.1
    omega

#axiomsClean block_offset_injective
#axiomsClean block_at
#axiomsClean block_frame
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem dot_transpose (rest : Algebra Carrier) {m k n : Nat}
    (a : Values Carrier .bf16 [m,k]) (b : Values Carrier .bf16 [k,n])
    (row : Fin m) (col : Fin n) :
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
      (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar (word rest))
      .bf16 .bf16 [] a b (row,col,PUnit.unit) =
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
      (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar (word rest))
      .bf16 .bf16 [] (fun i => b (i.2.1,i.1,PUnit.unit)) (fun i => a (i.2.1,i.1,PUnit.unit))
      (col,row,PUnit.unit) := by
  simp only [VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values,toFloat]
  apply congrArg (fun step : Carrier → Fin k → Carrier =>
    (List.finRange k).foldl step
      ((VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar (word rest)).literal
        (some .fp32) .fp32 0))
  funext acc lane
  apply congrArg
  exact scalar_mul_comm rest _ _

#axiomsClean dot_transpose
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

def inputValues (initial : State Carrier) (g m width : Nat) : Values Carrier .bf16 [m,width] :=
  fun j => Cell.read .bf16 (initial.mem "input0" ((g%3)*(m*width)+(j.1.val%m)*width+j.2.1.val%width))
def gramValues (rest : Algebra Carrier) (initial : State Carrier) (g m width : Nat) :
    TileIndex [m,m] → Carrier :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
    (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar (word rest))
    .bf16 .bf16 [] (inputValues initial g m width)
    (fun j => inputValues initial g m width (j.2.1,j.1,PUnit.unit))
def gramCells (rest : Algebra Carrier) (initial : State Carrier) (g m width : Nat) :
    TileIndex [m,m] → Cell Carrier := fun j =>
  Cell.mk .bf16 (value16 (FP.cast .bf16 .ieeeValue (gramValues rest initial g m width j).2))


theorem gram_symmetric (rest : Algebra Carrier) (initial : State Carrier) (g m width : Nat)
    (row col : Fin m) : gramCells rest initial g m width (row,col,PUnit.unit)=
      gramCells rest initial g m width (col,row,PUnit.unit) := by
  unfold gramCells
  apply congrArg (fun x : Carrier => Cell.mk .bf16 (value16 (FP.cast .bf16 .ieeeValue x.2)))
  simpa only [gramValues,inputValues] using
    dot_transpose rest (inputValues initial g m width)
      (fun j => inputValues initial g m width (j.2.1,j.1,PUnit.unit)) row col

theorem gram_mul_one (rest : Algebra Carrier) (p : Option ComputeDType) (initial : State Carrier)
    (g m width : Nat) (j : TileIndex [m,m]) :
    Cell.mk .bf16 ((model rest).binary p .bf16 .mul (Cell.read .bf16 (gramCells rest initial g m width j))
      ((model rest).cast p .real .bf16 ((model rest).literal p .real 1))) =
    gramCells rest initial g m width j := by
  unfold gramCells
  simp only [Cell.read_same]
  change Cell.mk .bf16 ((model rest).binary p .bf16 .mul
    ((model rest).cast p .fp32 .bf16 (gramValues rest initial g m width j))
    ((model rest).cast p .real .bf16 ((model rest).literal p .real 1))) =
    Cell.mk .bf16 ((model rest).cast p .fp32 .bf16 (gramValues rest initial g m width j))
  rw [narrowed_mul_one]

#axiomsClean gram_symmetric
#axiomsClean gram_mul_one
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def dotLoop (r : RegionName) (m width : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vbmm_ptr : RegionName := r
  triton {
    r0_row = tl.arange($(m))
    r0_col = tl.arange($(m))
    r0_lane = tl.arange($(width))
    for r0_group in range($(3)) {
      r0_left = tl.load($(input0_ptr) + (((r0_group % $(3)) * $(m*width)) + ((r0_row[:, None] % $(m)) * $(width)) + (r0_lane[None, :] % $(width))), dtype=tl.bfloat16)
      r0_right = tl.load($(input0_ptr) + (((r0_group % $(3)) * $(m*width)) + ((r0_col[None, :] % $(m)) * $(width)) + (r0_lane[:, None] % $(width))), dtype=tl.bfloat16)
      r0_value = tl.dot(r0_left, r0_right)
      r0_value = r0_value.to(tl.bfloat16)
      tl.store($(vbmm_ptr) + ((r0_group * $(m*m)) + (r0_row[:, None] * $(m)) + r0_col[None, :]), r0_value)
    }
  }

def dotPrefix (r : RegionName) (m width : Nat) := (dotLoop r m width).surfaceBody.take 3
def dotBody (r : RegionName) (m width : Nat) :=
  match (dotLoop r m width).surfaceBody[3]? with
  | some (.forRangeDyn _ _ _ _ body) => body
  | _ => []
theorem dotLoop_code (r : RegionName) (m width : Nat) :
    (dotLoop r m width).surfaceBody=dotPrefix r m width ++
      [.forRangeDyn "r0_group" (.constNat 0) (.constNat 3) (.constNat 1) (dotBody r m width)] := by rfl

structure IndexRegs (m width : Nat) (s : State Carrier) where
  row : s.regs .nat [m] "r0_row"=some (fun i => i.1.val)
  col : s.regs .nat [m] "r0_col"=some (fun i => i.1.val)
  lane : s.regs .nat [width] "r0_lane"=some (fun i => i.1.val)

def indexState (m width : Nat) (s : State Carrier) :=
  ((s.setReg "r0_row" .nat [m] (fun i => i.1.val)).setReg "r0_col" .nat [m] (fun i => i.1.val)).setReg
    "r0_lane" .nat [width] (fun i => i.1.val)
theorem prefix_run (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier) :
    run (model rest) (dotPrefix r m width) initial=some (indexState m width initial) := by
  simp [dotPrefix,dotLoop,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    indexState,State.setReg]
theorem prefix_regs (m width : Nat) (initial : State Carrier) : IndexRegs m width (indexState m width initial) := by
  constructor <;> simp [indexState,State.setReg]

#axiomsClean dotLoop_code
#axiomsClean prefix_run
#axiomsClean prefix_regs
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

def bodyExecution (rest : Algebra Carrier) (r : RegionName) (m width g : Nat) (initial : State Carrier)
    (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g)) :
    {final : State Carrier // run (model rest) (dotBody r m width) initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [dotBody,dotLoop,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    indices.row,indices.col,indices.lane,group,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,dot_supported]
  rfl

#axiomsClean bodyExecution
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem body_indices (rest : Algebra Carrier) (r : RegionName) (m width g : Nat) (initial : State Carrier)
    (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g)) :
    IndexRegs m width (bodyExecution rest r m width g initial indices group).val := by
  constructor <;> simp [bodyExecution,State.scatter_regs,State.setReg,indices.row,indices.col,indices.lane]

theorem body_indices_run (rest : Algebra Carrier) (r : RegionName) (m width g : Nat)
    (initial final : State Carrier) (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g))
    (executed : run (model rest) (dotBody r m width) initial=some final) : IndexRegs m width final := by
  have same : final=(bodyExecution rest r m width g initial indices group).val :=
    Option.some.inj (executed.symm.trans (bodyExecution rest r m width g initial indices group).property)
  rw [same]
  exact body_indices rest r m width g initial indices group

theorem group_indices (m width : Nat) (initial : State Carrier) (indices : IndexRegs m width initial) (g : Nat) :
    IndexRegs m width (initial.setReg "r0_group" .nat [] (fun _ => g)) := by
  constructor <;> simp [State.setReg,indices.row,indices.col,indices.lane]

theorem group_reg (initial : State Carrier) (g : Nat) :
    (initial.setReg "r0_group" .nat [] (fun _ => g)).regs .nat [] "r0_group"=some (fun _ => g) := by
  simp [State.setReg]

theorem body_frame (rest : Algebra Carrier) (r : RegionName) (m width g : Nat) (initial : State Carrier)
    (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g))
    (q : RegionName) (offset : Nat) (outside : q≠r ∨ offset<g*(m*m) ∨ g*(m*m)+m*m≤offset) :
    (bodyExecution rest r m width g initial indices group).val.mem q offset=initial.mem q offset := by
  simp only [bodyExecution]
  rw [block_frame m m (g*(m*m)) r _ _ q offset outside]

theorem body_at (rest : Algebra Carrier) (r : RegionName) (m width g : Nat) (initial : State Carrier)
    (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g)) (i : Fin (m*m)) :
    (bodyExecution rest r m width g initial indices group).val.mem r (g*(m*m)+i.val)=
      gramCells rest initial g m width (FP.DenseTile.matrixIndex m m i.val i.isLt) := by
  simp only [bodyExecution]
  rw [block_at m m (g*(m*m)) r _ _ i]
  simp only [gramCells,gramValues,inputValues,ofFloat,toFloat,cast_narrow,model_load]
  rfl

theorem body_frame_run (rest : Algebra Carrier) (r : RegionName) (m width g : Nat)
    (initial final : State Carrier) (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g))
    (executed : run (model rest) (dotBody r m width) initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠r ∨ offset<g*(m*m) ∨ g*(m*m)+m*m≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(bodyExecution rest r m width g initial indices group).val :=
    Option.some.inj (executed.symm.trans (bodyExecution rest r m width g initial indices group).property)
  rw [same]
  exact body_frame rest r m width g initial indices group q offset outside

theorem body_at_run (rest : Algebra Carrier) (r : RegionName) (m width g : Nat)
    (initial final : State Carrier) (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g))
    (executed : run (model rest) (dotBody r m width) initial=some final) (i : Fin (m*m)) :
    final.mem r (g*(m*m)+i.val)=gramCells rest initial g m width (FP.DenseTile.matrixIndex m m i.val i.isLt) := by
  have same : final=(bodyExecution rest r m width g initial indices group).val :=
    Option.some.inj (executed.symm.trans (bodyExecution rest r m width g initial indices group).property)
  rw [same]
  exact body_at rest r m width g initial indices group i

#axiomsClean body_frame_run
#axiomsClean body_at_run
#axiomsClean body_indices
#axiomsClean body_indices_run
#axiomsClean group_indices
#axiomsClean group_reg
#axiomsClean body_frame
#axiomsClean body_at
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

structure LoopTrace (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier) where
  s0 : State Carrier
  s1 : State Carrier
  s2 : State Carrier
  h0 : run (model rest) (dotBody r m width)
    ((indexState m width initial).setReg "r0_group" .nat [] (fun _ => 0))=some s0
  h1 : run (model rest) (dotBody r m width) (s0.setReg "r0_group" .nat [] (fun _ => 1))=some s1
  h2 : run (model rest) (dotBody r m width) (s1.setReg "r0_group" .nat [] (fun _ => 2))=some s2

def loopTrace (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier) :
    LoopTrace rest r m width initial := by
  let seed := indexState m width initial
  let a0 := seed.setReg "r0_group" .nat [] (fun _ => 0)
  have i0 : IndexRegs m width a0 := group_indices m width seed (prefix_regs m width initial) 0
  have g0 : a0.regs .nat [] "r0_group"=some (fun _ => 0) := group_reg seed 0
  obtain ⟨s0,h0⟩ := bodyExecution rest r m width 0 a0 i0 g0
  have s0i := body_indices_run rest r m width 0 a0 s0 i0 g0 h0
  let a1 := s0.setReg "r0_group" .nat [] (fun _ => 1)
  have i1 : IndexRegs m width a1 := group_indices m width s0 s0i 1
  have g1 : a1.regs .nat [] "r0_group"=some (fun _ => 1) := group_reg s0 1
  obtain ⟨s1,h1⟩ := bodyExecution rest r m width 1 a1 i1 g1
  have s1i := body_indices_run rest r m width 1 a1 s1 i1 g1 h1
  let a2 := s1.setReg "r0_group" .nat [] (fun _ => 2)
  have i2 : IndexRegs m width a2 := group_indices m width s1 s1i 2
  have g2 : a2.regs .nat [] "r0_group"=some (fun _ => 2) := group_reg s1 2
  obtain ⟨s2,h2⟩ := bodyExecution rest r m width 2 a2 i2 g2
  exact ⟨s0,s1,s2,h0,h1,h2⟩

theorem loop_trace_run (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (t : LoopTrace rest r m width initial) :
    run (model rest) (dotLoop r m width).surfaceBody initial=some t.s2 := by
  rw [dotLoop_code,run_append,prefix_run]
  simp only [Option.bind_some]
  suffices hrange : range (model rest) "r0_group" 0 3 1 (dotBody r m width) (indexState m width initial)=some t.s2 by
    simpa only [run,step,evalOp_unfold,Bind.bind,Option.bind,hrange]
  rw [range]
  simp only [show ¬(1 : Nat)=0 by decide,show (0 : Nat)<3 by decide,ite_false,ite_true]
  rw [t.h0]
  simp only [Bind.bind,Option.bind]
  rw [range]
  simp only [show ¬(1 : Nat)=0 by decide,show (0+1 : Nat)<3 by decide,ite_false,ite_true]
  rw [t.h1]
  simp only [Bind.bind,Option.bind]
  rw [range]
  simp only [show ¬(1 : Nat)=0 by decide,show (0+1+1 : Nat)<3 by decide,ite_false,ite_true]
  rw [t.h2]
  simp only [Bind.bind,Option.bind]
  rw [range]
  simp

def dotLoopExecution (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (dotLoop r m width).surfaceBody initial=some final} :=
  ⟨(loopTrace rest r m width initial).s2,loop_trace_run rest r m width initial (loopTrace rest r m width initial)⟩

#axiomsClean loopTrace
#axiomsClean loop_trace_run
#axiomsClean dotLoopExecution
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem trace_i0 (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier) :
    IndexRegs m width ((indexState m width initial).setReg "r0_group" .nat [] (fun _ => 0)) :=
  group_indices m width _ (prefix_regs m width initial) 0

theorem trace_i1 (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (t : LoopTrace rest r m width initial) :
    IndexRegs m width (t.s0.setReg "r0_group" .nat [] (fun _ => 1)) :=
  group_indices m width _
    (body_indices_run rest r m width 0 _ t.s0 (trace_i0 rest r m width initial) (group_reg _ 0) t.h0) 1

theorem trace_i2 (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (t : LoopTrace rest r m width initial) :
    IndexRegs m width (t.s1.setReg "r0_group" .nat [] (fun _ => 2)) :=
  group_indices m width _
    (body_indices_run rest r m width 1 _ t.s1 (trace_i1 rest r m width initial t) (group_reg _ 1) t.h1) 2

theorem trace_input0 (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (t : LoopTrace rest r m width initial) (separate : ("input0" : RegionName)≠r) (k : Nat) :
    t.s0.mem "input0" k=initial.mem "input0" k := by
  rw [body_frame_run rest r m width 0 _ t.s0 (trace_i0 rest r m width initial)
    (group_reg _ 0) t.h0 "input0" k (Or.inl separate)]
  rfl

theorem trace_input1 (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (t : LoopTrace rest r m width initial) (separate : ("input0" : RegionName)≠r) (k : Nat) :
    t.s1.mem "input0" k=initial.mem "input0" k := by
  rw [body_frame_run rest r m width 1 _ t.s1 (trace_i1 rest r m width initial t)
    (group_reg _ 1) t.h1 "input0" k (Or.inl separate)]
  change t.s0.mem "input0" k=initial.mem "input0" k
  exact trace_input0 rest r m width initial t separate k

theorem gram_cells_memory (rest : Algebra Carrier) (a b : State Carrier) (g m width : Nat)
    (same : ∀ k, a.mem "input0" k=b.mem "input0" k) :
    gramCells rest a g m width=gramCells rest b g m width := by
  unfold gramCells gramValues inputValues
  simp only [same]

theorem loop_trace_frame (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (t : LoopTrace rest r m width initial) (q : RegionName) (offset : Nat)
    (outside : q≠r ∨ 3*m*m≤offset) : t.s2.mem q offset=initial.mem q offset := by
  have h0 : q≠r ∨ offset<0*(m*m) ∨ 0*(m*m)+m*m≤offset := by
    rcases outside with h | h
    · exact Or.inl h
    · right; right; simp only [Nat.mul_assoc] at *; omega
  have h1 : q≠r ∨ offset<1*(m*m) ∨ 1*(m*m)+m*m≤offset := by
    rcases outside with h | h
    · exact Or.inl h
    · right; right; simp only [Nat.mul_assoc] at *; omega
  have h2 : q≠r ∨ offset<2*(m*m) ∨ 2*(m*m)+m*m≤offset := by
    rcases outside with h | h
    · exact Or.inl h
    · right; right; simp only [Nat.mul_assoc] at *; omega
  rw [body_frame_run rest r m width 2 _ t.s2 (trace_i2 rest r m width initial t)
    (group_reg _ 2) t.h2 q offset h2]
  change t.s1.mem q offset=initial.mem q offset
  rw [body_frame_run rest r m width 1 _ t.s1 (trace_i1 rest r m width initial t)
    (group_reg _ 1) t.h1 q offset h1]
  change t.s0.mem q offset=initial.mem q offset
  rw [body_frame_run rest r m width 0 _ t.s0 (trace_i0 rest r m width initial)
    (group_reg _ 0) t.h0 q offset h0]
  rfl

theorem dotLoop_frame (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (q : RegionName) (offset : Nat) (outside : q≠r ∨ 3*m*m≤offset) :
    (dotLoopExecution rest r m width initial).val.mem q offset=initial.mem q offset :=
  loop_trace_frame rest r m width initial (loopTrace rest r m width initial) q offset outside

#axiomsClean trace_i0
#axiomsClean trace_i1
#axiomsClean trace_i2
#axiomsClean trace_input0
#axiomsClean trace_input1
#axiomsClean gram_cells_memory
#axiomsClean loop_trace_frame
#axiomsClean dotLoop_frame
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem loop_trace_at (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (t : LoopTrace rest r m width initial) (separate : ("input0" : RegionName)≠r)
    (g : Fin 3) (i : Fin (m*m)) :
    t.s2.mem r (g.val*(m*m)+i.val)=
      gramCells rest initial g.val m width (FP.DenseTile.matrixIndex m m i.val i.isLt) := by
  have hi := i.isLt
  fin_cases g
  · change t.s2.mem r (0*(m*m)+i.val)=gramCells rest initial 0 m width _
    rw [body_frame_run rest r m width 2 _ t.s2 (trace_i2 rest r m width initial t)
      (group_reg _ 2) t.h2 r (0*(m*m)+i.val) (by right; left; omega)]
    change t.s1.mem r (0*(m*m)+i.val)=_
    rw [body_frame_run rest r m width 1 _ t.s1 (trace_i1 rest r m width initial t)
      (group_reg _ 1) t.h1 r (0*(m*m)+i.val) (by right; left; omega)]
    change t.s0.mem r (0*(m*m)+i.val)=_
    rw [body_at_run rest r m width 0 _ t.s0 (trace_i0 rest r m width initial)
      (group_reg _ 0) t.h0 i]
    rfl
  · change t.s2.mem r (1*(m*m)+i.val)=gramCells rest initial 1 m width _
    rw [body_frame_run rest r m width 2 _ t.s2 (trace_i2 rest r m width initial t)
      (group_reg _ 2) t.h2 r (1*(m*m)+i.val) (by right; left; omega)]
    change t.s1.mem r (1*(m*m)+i.val)=_
    rw [body_at_run rest r m width 1 _ t.s1 (trace_i1 rest r m width initial t)
      (group_reg _ 1) t.h1 i]
    exact congrFun (gram_cells_memory rest _ initial 1 m width
      (fun k => trace_input0 rest r m width initial t separate k)) _
  · change t.s2.mem r (2*(m*m)+i.val)=gramCells rest initial 2 m width _
    rw [body_at_run rest r m width 2 _ t.s2 (trace_i2 rest r m width initial t)
      (group_reg _ 2) t.h2 i]
    exact congrFun (gram_cells_memory rest _ initial 2 m width
      (fun k => trace_input1 rest r m width initial t separate k)) _

theorem dotLoop_at (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial : State Carrier)
    (separate : ("input0" : RegionName)≠r) (g : Fin 3) (i : Fin (m*m)) :
    (dotLoopExecution rest r m width initial).val.mem r (g.val*(m*m)+i.val)=
      gramCells rest initial g.val m width (FP.DenseTile.matrixIndex m m i.val i.isLt) :=
  loop_trace_at rest r m width initial (loopTrace rest r m width initial) separate g i

theorem dotLoop_at_run (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial final : State Carrier)
    (executed : run (model rest) (dotLoop r m width).surfaceBody initial=some final)
    (separate : ("input0" : RegionName)≠r) (g : Fin 3) (i : Fin (m*m)) :
    final.mem r (g.val*(m*m)+i.val)=gramCells rest initial g.val m width (FP.DenseTile.matrixIndex m m i.val i.isLt) := by
  have same : final=(dotLoopExecution rest r m width initial).val :=
    Option.some.inj (executed.symm.trans (dotLoopExecution rest r m width initial).property)
  rw [same]
  exact dotLoop_at rest r m width initial separate g i

theorem dotLoop_frame_run (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (initial final : State Carrier)
    (executed : run (model rest) (dotLoop r m width).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠r ∨ 3*m*m≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(dotLoopExecution rest r m width initial).val :=
    Option.some.inj (executed.symm.trans (dotLoopExecution rest r m width initial).property)
  rw [same]
  exact dotLoop_frame rest r m width initial q offset outside

#axiomsClean loop_trace_at
#axiomsClean dotLoop_at
#axiomsClean dotLoop_at_run
#axiomsClean dotLoop_frame_run
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

def rowIndex (m z : Nat) := z/m%m
def colIndex (m z : Nat) := z%m
def groupIndex (m z : Nat) := z/(m*m)%3
def localIndex (m z : Nat) := rowIndex m z*m+colIndex m z
def transposedIndex (m z : Nat) := colIndex m z*m+rowIndex m z
def fullIndex (m z : Nat) := groupIndex m z*(m*m)+localIndex m z

theorem group_bound (m z : Nat) : groupIndex m z<3 := Nat.mod_lt _ (by decide)
theorem local_bound (m z : Nat) (pr : 0<m) : localIndex m z<m*m :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.productIndex_lt m m (z/m) z pr pr
theorem transposed_bound (m z : Nat) (pr : 0<m) : transposedIndex m z<m*m :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.productIndex_lt m m z (z/m) pr pr

theorem full_eq (m : Nat) (pr : 0<m) (i : Fin (3*m*m)) : fullIndex m i.val=i.val := by
  have hg : i.val/(m*m)<3 := (Nat.div_lt_iff_lt_mul (Nat.mul_pos pr pr)).2
    (by simpa only [Nat.mul_assoc] using i.isLt)
  have nested := Nat.div_div_eq_div_mul i.val m m
  have reconstructed : (i.val/m/m)*m+(i.val/m)%m=i.val/m := by
    simpa only [Nat.mul_comm] using Nat.div_add_mod (i.val/m) m
  calc
    fullIndex m i.val = ((i.val/m/m)*m+(i.val/m)%m)*m+i.val%m := by
      dsimp only [fullIndex,groupIndex,localIndex,rowIndex,colIndex]
      rw [Nat.mod_eq_of_lt hg,←nested]
      ring
    _ = i.val := by
      rw [reconstructed]
      simpa only [Nat.mul_comm] using Nat.div_add_mod i.val m

theorem matrix_local (m z : Nat) (pr : 0<m) :
    FP.DenseTile.matrixIndex m m (localIndex m z) (local_bound m z pr)=
      ((⟨rowIndex m z,Nat.mod_lt _ pr⟩ : Fin m),(⟨colIndex m z,Nat.mod_lt _ pr⟩ : Fin m),PUnit.unit) := by
  apply FP.DenseTile.linearIndex_injective [m,m]
  rw [FP.DenseTile.matrixIndex_offset]
  simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,localIndex]

theorem matrix_transposed (m z : Nat) (pr : 0<m) :
    FP.DenseTile.matrixIndex m m (transposedIndex m z) (transposed_bound m z pr)=
      ((⟨colIndex m z,Nat.mod_lt _ pr⟩ : Fin m),(⟨rowIndex m z,Nat.mod_lt _ pr⟩ : Fin m),PUnit.unit) := by
  apply FP.DenseTile.linearIndex_injective [m,m]
  rw [FP.DenseTile.matrixIndex_offset]
  simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,transposedIndex]

#axiomsClean group_bound
#axiomsClean local_bound
#axiomsClean transposed_bound
#axiomsClean full_eq
#axiomsClean matrix_local
#axiomsClean matrix_transposed
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def originalSource (m width : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vbmm_ptr : RegionName := "vbmm"
  triton {
    r0_row = tl.arange($(m))
    r0_col = tl.arange($(m))
    r0_lane = tl.arange($(width))
    for r0_group in range($(3)) {
      r0_left = tl.load($(input0_ptr) + (((r0_group % $(3)) * $(m*width)) + ((r0_row[:, None] % $(m)) * $(width)) + (r0_lane[None, :] % $(width))), dtype=tl.bfloat16)
      r0_right = tl.load($(input0_ptr) + (((r0_group % $(3)) * $(m*width)) + ((r0_col[None, :] % $(m)) * $(width)) + (r0_lane[:, None] % $(width))), dtype=tl.bfloat16)
      r0_value = tl.dot(r0_left, r0_right)
      r0_value = r0_value.to(tl.bfloat16)
      tl.store($(vbmm_ptr) + ((r0_group * $(m*m)) + (r0_row[:, None] * $(m)) + r0_col[None, :]), r0_value)
    }
    z = tl.arange($(3*m*m))
    value = tl.load($(vbmm_ptr) + ((((z / $(m*m)) % $(3)) * $(m*m)) + (((z / $(m)) % $(m)) * $(m)) + (z % $(m))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(3*m*m)])
    tl.store($(out_ptr) + z, value)
  }

abbrev original0 (m width : Nat) := dotLoop "vbmm" m width
abbrev original0Execution (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) := dotLoopExecution rest "vbmm" m width initial

def original1 (m width n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vbmm_ptr : RegionName := "vbmm"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vbmm_ptr) + ((((z / $(m*m)) % $(3)) * $(m*m)) + (((z / $(m)) % $(m)) * $(m)) + (z % $(m))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def original1Execution (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (original1 m width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [original1,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,dot_supported]
  rfl
#axiomsClean original1Execution

theorem original_stages (m width : Nat) : (originalSource m width).surfaceBody =
    (original0 (m) (width)).surfaceBody ++ ((original1 (m) (width) (3*m*m)).surfaceBody) := by rfl
#axiomsClean original_stages

def candidateSource (m width : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vbmm_ptr : RegionName := "vbmm"
  let candidate_vbmm_ptr : RegionName := "candidate_vbmm"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  let candidate_vle_ptr : RegionName := "candidate_vle"
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  triton {
    r0_row = tl.arange($(m))
    r0_col = tl.arange($(m))
    r0_lane = tl.arange($(width))
    for r0_group in range($(3)) {
      r0_left = tl.load($(input0_ptr) + (((r0_group % $(3)) * $(m*width)) + ((r0_row[:, None] % $(m)) * $(width)) + (r0_lane[None, :] % $(width))), dtype=tl.bfloat16)
      r0_right = tl.load($(input0_ptr) + (((r0_group % $(3)) * $(m*width)) + ((r0_col[None, :] % $(m)) * $(width)) + (r0_lane[:, None] % $(width))), dtype=tl.bfloat16)
      r0_value = tl.dot(r0_left, r0_right)
      r0_value = r0_value.to(tl.bfloat16)
      tl.store($(candidate_vbmm_ptr) + ((r0_group * $(m*m)) + (r0_row[:, None] * $(m)) + r0_col[None, :]), r0_value)
    }
    r1_z = tl.arange($(3*m*m))
    r1_value = (tl.load($(candidate_vbmm_ptr) + ((((r1_z / $(m*m)) % $(3)) * $(m*m)) + (((r1_z / $(m)) % $(m)) * $(m)) + (r1_z % $(m))), dtype=tl.bfloat16) * tl.cast(1.0, tl.bfloat16))
    r1_value = r1_value.to(tl.bfloat16)
    r1_value = tl.broadcast_to(r1_value, [$(3*m*m)])
    tl.store($(candidate_vmul_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(m*m))
    r2_value = (tl.cast(((r2_z / $(m)) % $(m)), tl.int64) <= tl.cast((r2_z % $(m)), tl.int64))
    r2_value = tl.broadcast_to(r2_value, [$(m*m)])
    tl.store($(candidate_vle_ptr) + r2_z, r2_value)
    r3_z = tl.arange($(3*m*m))
    r3_value = tl.where(tl.load($(candidate_vle_ptr) + ((((r3_z / $(m)) % $(m)) * $(m)) + (r3_z % $(m))), dtype=tl.int1), tl.load($(candidate_vmul_ptr) + ((((r3_z / $(m*m)) % $(3)) * $(m*m)) + (((r3_z / $(m)) % $(m)) * $(m)) + (r3_z % $(m))), dtype=tl.bfloat16), tl.load($(candidate_vmul_ptr) + ((((r3_z / $(m*m)) % $(3)) * $(m*m)) + ((r3_z % $(m)) * $(m)) + ((r3_z / $(m)) % $(m))), dtype=tl.bfloat16))
    r3_value = r3_value.to(tl.bfloat16)
    r3_value = tl.broadcast_to(r3_value, [$(3*m*m)])
    tl.store($(candidate_vwhere_ptr) + r3_z, r3_value)
    z = tl.arange($(3*m*m))
    value = tl.load($(candidate_vwhere_ptr) + ((((z / $(m*m)) % $(3)) * $(m*m)) + (((z / $(m)) % $(m)) * $(m)) + (z % $(m))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(3*m*m)])
    tl.store($(out_ptr) + z, value)
  }

abbrev candidate0 (m width : Nat) := dotLoop "candidate_vbmm" m width
abbrev candidate0Execution (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) := dotLoopExecution rest "candidate_vbmm" m width initial

def candidate1 (m width n : Nat) : ComputeKernel :=
  let candidate_vbmm_ptr : RegionName := "candidate_vbmm"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  triton {
    r1_z = tl.arange($(n))
    r1_value = (tl.load($(candidate_vbmm_ptr) + ((((r1_z / $(m*m)) % $(3)) * $(m*m)) + (((r1_z / $(m)) % $(m)) * $(m)) + (r1_z % $(m))), dtype=tl.bfloat16) * tl.cast(1.0, tl.bfloat16))
    r1_value = r1_value.to(tl.bfloat16)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(candidate_vmul_ptr) + r1_z, r1_value)
  }

def candidate1Execution (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (candidate1 m width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate1,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,dot_supported]
  rfl
#axiomsClean candidate1Execution

def candidate2 (m width n : Nat) : ComputeKernel :=
  let candidate_vle_ptr : RegionName := "candidate_vle"
  triton {
    r2_z = tl.arange($(n))
    r2_value = (tl.cast(((r2_z / $(m)) % $(m)), tl.int64) <= tl.cast((r2_z % $(m)), tl.int64))
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(candidate_vle_ptr) + r2_z, r2_value)
  }

def candidate2Execution (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (candidate2 m width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate2,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,dot_supported]
  rfl
#axiomsClean candidate2Execution

def candidate3 (m width n : Nat) : ComputeKernel :=
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  let candidate_vle_ptr : RegionName := "candidate_vle"
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  triton {
    r3_z = tl.arange($(n))
    r3_value = tl.where(tl.load($(candidate_vle_ptr) + ((((r3_z / $(m)) % $(m)) * $(m)) + (r3_z % $(m))), dtype=tl.int1), tl.load($(candidate_vmul_ptr) + ((((r3_z / $(m*m)) % $(3)) * $(m*m)) + (((r3_z / $(m)) % $(m)) * $(m)) + (r3_z % $(m))), dtype=tl.bfloat16), tl.load($(candidate_vmul_ptr) + ((((r3_z / $(m*m)) % $(3)) * $(m*m)) + ((r3_z % $(m)) * $(m)) + ((r3_z / $(m)) % $(m))), dtype=tl.bfloat16))
    r3_value = r3_value.to(tl.bfloat16)
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(candidate_vwhere_ptr) + r3_z, r3_value)
  }

def candidate3Execution (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (candidate3 m width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate3,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,dot_supported]
  rfl
#axiomsClean candidate3Execution

def candidate4 (m width n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  triton {
    z = tl.arange($(n))
    value = tl.load($(candidate_vwhere_ptr) + ((((z / $(m*m)) % $(3)) * $(m*m)) + (((z / $(m)) % $(m)) * $(m)) + (z % $(m))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def candidate4Execution (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (candidate4 m width n).surfaceBody initial = some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidate4,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,dot_supported]
  rfl
#axiomsClean candidate4Execution

theorem candidate_stages (m width : Nat) : (candidateSource m width).surfaceBody =
    (candidate0 (m) (width)).surfaceBody ++ ((candidate1 (m) (width) (3*m*m)).surfaceBody ++ ((candidate2 (m) (width) (m*m)).surfaceBody ++ ((candidate3 (m) (width) (3*m*m)).surfaceBody ++ ((candidate4 (m) (width) (3*m*m)).surfaceBody)))) := by rfl
#axiomsClean candidate_stages

end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

structure OriginalTrace (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) where
  s0 : State Carrier
  s1 : State Carrier
  h0 : run (model rest) (original0 (m) (width)).surfaceBody initial=some s0
  h1 : run (model rest) (original1 (m) (width) (3*m*m)).surfaceBody s0=some s1

def originalTrace (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) : OriginalTrace rest m width initial := by
  obtain ⟨s0,h0⟩ := original0Execution rest (m) (width) initial
  obtain ⟨s1,h1⟩ := original1Execution rest (m) (width) (3*m*m) s0
  exact ⟨s0,s1,h0,h1⟩

theorem original_trace_run (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) (t : OriginalTrace rest m width initial) :
    run (model rest) (originalSource m width).surfaceBody initial=some t.s1 := by
  rw [original_stages]
  rw [run_append,t.h0]
  simp only [Option.bind_some]
  exact t.h1

theorem original0_frame_run (rest : Algebra Carrier) (m width : Nat) (initial final : State Carrier)
    (executed : run (model rest) (original0 m width).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vbmm" ∨ 3*m*m≤offset) :
    final.mem q offset=initial.mem q offset := by
  exact dotLoop_frame_run rest "vbmm" m width initial final executed q offset outside
#axiomsClean original0_frame_run

theorem original1_frame_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (original1 m width n).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"out" ∨ n≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original1Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (original1Execution rest m width n initial).property)
  rw [same]
  simp only [original1Execution]
  exact dense_frame n "out" _ _ q offset outside
#axiomsClean original1_frame_run

#axiomsClean originalTrace
#axiomsClean original_trace_run

structure CandidateTrace (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) where
  s0 : State Carrier
  s1 : State Carrier
  s2 : State Carrier
  s3 : State Carrier
  s4 : State Carrier
  h0 : run (model rest) (candidate0 (m) (width)).surfaceBody initial=some s0
  h1 : run (model rest) (candidate1 (m) (width) (3*m*m)).surfaceBody s0=some s1
  h2 : run (model rest) (candidate2 (m) (width) (m*m)).surfaceBody s1=some s2
  h3 : run (model rest) (candidate3 (m) (width) (3*m*m)).surfaceBody s2=some s3
  h4 : run (model rest) (candidate4 (m) (width) (3*m*m)).surfaceBody s3=some s4

def candidateTrace (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) : CandidateTrace rest m width initial := by
  obtain ⟨s0,h0⟩ := candidate0Execution rest (m) (width) initial
  obtain ⟨s1,h1⟩ := candidate1Execution rest (m) (width) (3*m*m) s0
  obtain ⟨s2,h2⟩ := candidate2Execution rest (m) (width) (m*m) s1
  obtain ⟨s3,h3⟩ := candidate3Execution rest (m) (width) (3*m*m) s2
  obtain ⟨s4,h4⟩ := candidate4Execution rest (m) (width) (3*m*m) s3
  exact ⟨s0,s1,s2,s3,s4,h0,h1,h2,h3,h4⟩

theorem candidate_trace_run (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier) (t : CandidateTrace rest m width initial) :
    run (model rest) (candidateSource m width).surfaceBody initial=some t.s4 := by
  rw [candidate_stages]
  rw [run_append,t.h0]
  simp only [Option.bind_some]
  rw [run_append,t.h1]
  simp only [Option.bind_some]
  rw [run_append,t.h2]
  simp only [Option.bind_some]
  rw [run_append,t.h3]
  simp only [Option.bind_some]
  exact t.h4

theorem candidate0_frame_run (rest : Algebra Carrier) (m width : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate0 m width).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vbmm" ∨ 3*m*m≤offset) :
    final.mem q offset=initial.mem q offset := by
  exact dotLoop_frame_run rest "candidate_vbmm" m width initial final executed q offset outside
#axiomsClean candidate0_frame_run

theorem candidate1_frame_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate1 m width n).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul" ∨ n≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate1Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate1Execution rest m width n initial).property)
  rw [same]
  simp only [candidate1Execution]
  exact dense_frame n "candidate_vmul" _ _ q offset outside
#axiomsClean candidate1_frame_run

theorem candidate2_frame_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate2 m width n).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vle" ∨ n≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate2Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate2Execution rest m width n initial).property)
  rw [same]
  simp only [candidate2Execution]
  exact dense_frame n "candidate_vle" _ _ q offset outside
#axiomsClean candidate2_frame_run

theorem candidate3_frame_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate3 m width n).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vwhere" ∨ n≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate3Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate3Execution rest m width n initial).property)
  rw [same]
  simp only [candidate3Execution]
  exact dense_frame n "candidate_vwhere" _ _ q offset outside
#axiomsClean candidate3_frame_run

theorem candidate4_frame_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate4 m width n).surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"out" ∨ n≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate4Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate4Execution rest m width n initial).property)
  rw [same]
  simp only [candidate4Execution]
  exact dense_frame n "out" _ _ q offset outside
#axiomsClean candidate4_frame_run

#axiomsClean candidateTrace
#axiomsClean candidate_trace_run

end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

theorem original1_at (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) (i : Fin n) :
    (original1Execution rest m width n initial).val.mem "out" i.val=Cell.mk .bf16 ((Cell.read .bf16 (initial.mem "vbmm" (fullIndex m i.val)))) := by
  simp only [original1Execution]
  rw [dense_at n "out" _ _ i.val i.isLt]
  simp only [fullIndex,groupIndex,localIndex,transposedIndex,rowIndex,colIndex,
    ofFloat,toFloat,id_eq,cast_same,model_load,model_mul16,numeric,bop,numericEq,numericLt,natLt,natLe,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv,Nat.add_assoc]
  try simp only [show (1.0 : ℝ)=1 by norm_num,literal_one,cast_narrow_real,value16,value32,id_eq,narrow_one]
  try rfl
#axiomsClean original1_at

theorem candidate1_at (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) (i : Fin n) :
    (candidate1Execution rest m width n initial).val.mem "candidate_vmul" i.val=Cell.mk .bf16 (value16 (FP.mul .ieeeValue (Cell.read .bf16 (initial.mem "candidate_vbmm" (fullIndex m i.val))).1 (FP.ScalarOpsLaws.one .bf16))) := by
  simp only [candidate1Execution]
  rw [dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simp only [fullIndex,groupIndex,localIndex,transposedIndex,rowIndex,colIndex,
    ofFloat,toFloat,id_eq,cast_same,model_load,model_mul16,numeric,bop,numericEq,numericLt,natLt,natLe,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv,Nat.add_assoc]
  try simp only [show (1.0 : ℝ)=1 by norm_num,literal_one,cast_narrow_real,value16,value32,id_eq,narrow_one]
  try rfl
#axiomsClean candidate1_at

theorem candidate3_at (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) (i : Fin n) :
    (candidate3Execution rest m width n initial).val.mem "candidate_vwhere" i.val=Cell.mk .bf16 (if Cell.read .bool (initial.mem "candidate_vle" (localIndex m i.val)) then (Cell.read .bf16 (initial.mem "candidate_vmul" (fullIndex m i.val))) else (Cell.read .bf16 (initial.mem "candidate_vmul" (groupIndex m i.val*(m*m)+transposedIndex m i.val)))) := by
  simp only [candidate3Execution]
  rw [dense_at n "candidate_vwhere" _ _ i.val i.isLt]
  simp only [fullIndex,groupIndex,localIndex,transposedIndex,rowIndex,colIndex,
    ofFloat,toFloat,id_eq,cast_same,model_load,model_mul16,numeric,bop,numericEq,numericLt,natLt,natLe,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv,Nat.add_assoc]
  try simp only [show (1.0 : ℝ)=1 by norm_num,literal_one,cast_narrow_real,value16,value32,id_eq,narrow_one]
  try rfl
#axiomsClean candidate3_at

theorem candidate4_at (rest : Algebra Carrier) (m width n : Nat) (initial : State Carrier) (i : Fin n) :
    (candidate4Execution rest m width n initial).val.mem "out" i.val=Cell.mk .bf16 ((Cell.read .bf16 (initial.mem "candidate_vwhere" (fullIndex m i.val)))) := by
  simp only [candidate4Execution]
  rw [dense_at n "out" _ _ i.val i.isLt]
  simp only [fullIndex,groupIndex,localIndex,transposedIndex,rowIndex,colIndex,
    ofFloat,toFloat,id_eq,cast_same,model_load,model_mul16,numeric,bop,numericEq,numericLt,natLt,natLe,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,integralFloorDiv,Nat.add_assoc]
  try simp only [show (1.0 : ℝ)=1 by norm_num,literal_one,cast_narrow_real,value16,value32,id_eq,narrow_one]
  try rfl
#axiomsClean candidate4_at

end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem original1_at_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (original1 m width n).surfaceBody initial=some final) (i : Fin n) :
    final.mem "out" i.val=Cell.mk .bf16 ((Cell.read .bf16 (initial.mem "vbmm" (fullIndex m i.val)))) := by
  have same : final=(original1Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (original1Execution rest m width n initial).property)
  rw [same]
  exact original1_at rest m width n initial i
#axiomsClean original1_at_run

theorem candidate1_at_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate1 m width n).surfaceBody initial=some final) (i : Fin n) :
    final.mem "candidate_vmul" i.val=Cell.mk .bf16 (value16 (FP.mul .ieeeValue (Cell.read .bf16 (initial.mem "candidate_vbmm" (fullIndex m i.val))).1 (FP.ScalarOpsLaws.one .bf16))) := by
  have same : final=(candidate1Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate1Execution rest m width n initial).property)
  rw [same]
  exact candidate1_at rest m width n initial i
#axiomsClean candidate1_at_run

theorem candidate3_at_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate3 m width n).surfaceBody initial=some final) (i : Fin n) :
    final.mem "candidate_vwhere" i.val=Cell.mk .bf16 (if Cell.read .bool (initial.mem "candidate_vle" (localIndex m i.val)) then (Cell.read .bf16 (initial.mem "candidate_vmul" (fullIndex m i.val))) else (Cell.read .bf16 (initial.mem "candidate_vmul" (groupIndex m i.val*(m*m)+transposedIndex m i.val)))) := by
  have same : final=(candidate3Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate3Execution rest m width n initial).property)
  rw [same]
  exact candidate3_at rest m width n initial i
#axiomsClean candidate3_at_run

theorem candidate4_at_run (rest : Algebra Carrier) (m width n : Nat) (initial final : State Carrier)
    (executed : run (model rest) (candidate4 m width n).surfaceBody initial=some final) (i : Fin n) :
    final.mem "out" i.val=Cell.mk .bf16 ((Cell.read .bf16 (initial.mem "candidate_vwhere" (fullIndex m i.val)))) := by
  have same : final=(candidate4Execution rest m width n initial).val :=
    Option.some.inj (executed.symm.trans (candidate4Execution rest m width n initial).property)
  rw [same]
  exact candidate4_at rest m width n initial i
#axiomsClean candidate4_at_run

end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem group_offset_bound (m : Nat) (g : Fin 3) (j : Fin (m*m)) :
    g.val*(m*m)+j.val<3*m*m := by
  have step := Nat.mul_le_mul_right (m*m) (show g.val+1≤3 by omega)
  have hj := j.isLt
  simp only [Nat.add_mul,Nat.one_mul,Nat.mul_assoc] at *
  omega

theorem original_output (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (initial : State Carrier)
    (o : OriginalTrace rest m width initial) (i : Fin (3*m*m)) :
    o.s1.mem "out" i.val=gramCells rest initial (groupIndex m i.val) m width
      (FP.DenseTile.matrixIndex m m (localIndex m i.val) (local_bound m i.val pr)) := by
  rw [original1_at_run rest m width (3*m*m) o.s0 o.s1 o.h1 i]
  change Cell.mk .bf16 (Cell.read .bf16 (o.s0.mem "vbmm" (groupIndex m i.val*(m*m)+localIndex m i.val)))=_
  rw [dotLoop_at_run rest "vbmm" m width initial o.s0 o.h0 (by decide)
    ⟨groupIndex m i.val,group_bound m i.val⟩ ⟨localIndex m i.val,local_bound m i.val pr⟩]
  simp only [gramCells,Cell.read_same]

theorem candidate_mul_at (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (initial : State Carrier)
    (c : CandidateTrace rest m width initial) (g : Fin 3) (j : Fin (m*m)) :
    c.s1.mem "candidate_vmul" (g.val*(m*m)+j.val)=
      gramCells rest initial g.val m width (FP.DenseTile.matrixIndex m m j.val j.isLt) := by
  let i : Fin (3*m*m) := ⟨g.val*(m*m)+j.val,group_offset_bound m g j⟩
  have hi := candidate1_at_run rest m width (3*m*m) c.s0 c.s1 c.h1 i
  rw [full_eq m pr i] at hi
  change c.s1.mem "candidate_vmul" (g.val*(m*m)+j.val)=_ at hi
  rw [hi,dotLoop_at_run rest "candidate_vbmm" m width initial c.s0 c.h0 (by decide) g j]
  simp only [gramCells,Cell.read_same,value16]
  exact congrArg (fun x => Cell.mk .bf16 (value16 x))
    (VeriTile.Bench.Lemmas.WgradAccum.SourceGraph.WordResults.mul_cast_one .bf16
      (gramValues rest initial g.val m width (FP.DenseTile.matrixIndex m m j.val j.isLt)).2)

theorem candidate_where_at (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (initial : State Carrier)
    (c : CandidateTrace rest m width initial) (i : Fin (3*m*m)) :
    c.s3.mem "candidate_vwhere" i.val=gramCells rest initial (groupIndex m i.val) m width
      (FP.DenseTile.matrixIndex m m (localIndex m i.val) (local_bound m i.val pr)) := by
  rw [candidate3_at_run rest m width (3*m*m) c.s2 c.s3 c.h3 i]
  change Cell.mk .bf16 (if Cell.read .bool (c.s2.mem "candidate_vle" (localIndex m i.val)) then
    Cell.read .bf16 (c.s2.mem "candidate_vmul" (groupIndex m i.val*(m*m)+localIndex m i.val)) else
    Cell.read .bf16 (c.s2.mem "candidate_vmul" (groupIndex m i.val*(m*m)+transposedIndex m i.val)))=_
  rw [candidate2_frame_run rest m width (m*m) c.s1 c.s2 c.h2 "candidate_vmul"
    (groupIndex m i.val*(m*m)+localIndex m i.val) (Or.inl (by decide)),
    candidate2_frame_run rest m width (m*m) c.s1 c.s2 c.h2 "candidate_vmul"
      (groupIndex m i.val*(m*m)+transposedIndex m i.val) (Or.inl (by decide))]
  rw [candidate_mul_at rest m width pr initial c ⟨groupIndex m i.val,group_bound m i.val⟩
      ⟨localIndex m i.val,local_bound m i.val pr⟩,
    candidate_mul_at rest m width pr initial c ⟨groupIndex m i.val,group_bound m i.val⟩
      ⟨transposedIndex m i.val,transposed_bound m i.val pr⟩]
  rw [matrix_local m i.val pr,matrix_transposed m i.val pr]
  have symmetry := gram_symmetric rest initial (groupIndex m i.val) m width
    ⟨rowIndex m i.val,Nat.mod_lt _ pr⟩ ⟨colIndex m i.val,Nat.mod_lt _ pr⟩
  rw [←symmetry]
  simp only [gramCells,Cell.read_same,ite_self]

theorem outputs_equal (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (initial : State Carrier)
    (o : OriginalTrace rest m width initial) (c : CandidateTrace rest m width initial) (i : Fin (3*m*m)) :
    o.s1.mem "out" i.val=c.s4.mem "out" i.val := by
  rw [candidate4_at_run rest m width (3*m*m) c.s3 c.s4 c.h4 i,full_eq m pr i,
    candidate_where_at rest m width pr initial c i,original_output rest m width pr initial o i]
  simp only [gramCells,Cell.read_same]

#axiomsClean group_offset_bound
#axiomsClean original_output
#axiomsClean candidate_mul_at
#axiomsClean candidate_where_at
#axiomsClean outputs_equal
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

theorem input_address_bound (m width : Nat) (pr : 0<m) (pw : 0<width) (g row lane : Nat) :
    (g%3)*(m*width)+(row%m)*width+lane%width<3*m*width := by
  have laneBound := VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.productIndex_lt
    m width row lane pr pw
  have cap := Nat.mul_le_mul_right (m*width) (show g%3+1≤3 by have h:=Nat.mod_lt g (by decide : 0<3); omega)
  simp only [Nat.add_mul,Nat.one_mul,Nat.mul_assoc] at *
  omega

theorem body_safe (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (pr : 0<m) (pw : 0<width)
    (g : Fin 3) (bounds : RegionName → Nat) (hr : 3*m*width≤bounds "input0") (hw : 3*m*m≤bounds r)
    (initial : State Carrier) (indices : IndexRegs m width initial)
    (group : initial.regs .nat [] "r0_group"=some (fun _ => g.val)) :
    Safety.traceSafeList (model rest) bounds (dotBody r m width) initial := by
  simp [dotBody,dotLoop,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,
    indices.row,indices.col,indices.lane,group,
    State.setReg,numeric,integralMod,integralFloorDiv,numericLt,numericLe,natLt,natLe,numericEq,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,dot_supported]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro row lane
    exact (input_address_bound m width pr pw g.val row.val lane.val).trans_le hr
  · intro lane col
    exact (input_address_bound m width pr pw g.val col.val lane.val).trans_le hr
  · intro row col
    have inside := VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.linear_lt m m row col
    have bound := group_offset_bound m g ⟨_,inside⟩
    simpa only [Nat.add_assoc] using bound.trans_le hw

theorem prefix_safe (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (bounds : RegionName → Nat)
    (initial : State Carrier) : Safety.traceSafeList (model rest) bounds (dotPrefix r m width) initial := by
  simp [dotPrefix,dotLoop,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg]

#axiomsClean input_address_bound
#axiomsClean body_safe
#axiomsClean prefix_safe
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem dotLoop_safe (rest : Algebra Carrier) (r : RegionName) (m width : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat) (hr : 3*m*width≤bounds "input0") (hw : 3*m*m≤bounds r)
    (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (dotLoop r m width).surfaceBody initial := by
  rw [dotLoop_code,Safety.traceSafeList_append]
  refine ⟨prefix_safe rest r m width bounds initial,?_⟩
  intro after executed
  have same : after=indexState m width initial := Option.some.inj
    (executed.symm.trans (prefix_run rest r m width initial))
  subst after
  have safeRange : Safety.rangeSafe (model rest) bounds "r0_group" 0 3 1
      (dotBody r m width) (indexState m width initial) := by
    apply Safety.rangeSafe_of_invariant (model rest) bounds "r0_group" 3 1 (dotBody r m width)
      (fun _ s => IndexRegs m width s)
    · intro q active s indices
      exact body_safe rest r m width pr pw ⟨q,active⟩ bounds hr hw _
        (group_indices m width s indices q) (group_reg s q)
    · intro q active s indices u ran
      exact body_indices_run rest r m width q _ u
        (group_indices m width s indices q) (group_reg s q) ran
    · exact prefix_regs m width initial
  simp [Safety.traceSafeList,Safety.stepSafe,Safety.safeOp,evalOp_unfold,step]
  refine ⟨safeRange,?_⟩
  split <;> trivial


#axiomsClean dotLoop_safe
end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

theorem original0_safe (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : 3*m*width≤bounds "input0")
    (hw : 3*m*m≤bounds "vbmm") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (original0 m width).surfaceBody initial :=
  dotLoop_safe rest "vbmm" m width pr pw bounds hr0 hw initial

theorem original1_safe (rest : Algebra Carrier) (m width n : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : 3*m*m≤bounds "vbmm")
    (hw : n≤bounds "out") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (original1 m width n).surfaceBody initial := by
  simp [original1,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,dot_supported]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i
    have bound := group_offset_bound m ⟨groupIndex m i.val,group_bound m i.val⟩
      ⟨localIndex m i.val,local_bound m i.val pr⟩
    simpa only [groupIndex,localIndex,rowIndex,colIndex,Nat.mul_assoc,Nat.add_assoc] using bound.trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem candidate0_safe (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : 3*m*width≤bounds "input0")
    (hw : 3*m*m≤bounds "candidate_vbmm") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (candidate0 m width).surfaceBody initial :=
  dotLoop_safe rest "candidate_vbmm" m width pr pw bounds hr0 hw initial

theorem candidate1_safe (rest : Algebra Carrier) (m width n : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : 3*m*m≤bounds "candidate_vbmm")
    (hw : n≤bounds "candidate_vmul") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (candidate1 m width n).surfaceBody initial := by
  simp [candidate1,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,dot_supported]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i
    have bound := group_offset_bound m ⟨groupIndex m i.val,group_bound m i.val⟩
      ⟨localIndex m i.val,local_bound m i.val pr⟩
    simpa only [groupIndex,localIndex,rowIndex,colIndex,Nat.mul_assoc,Nat.add_assoc] using bound.trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem candidate2_safe (rest : Algebra Carrier) (m width n : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat)
    (hw : n≤bounds "candidate_vle") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (candidate2 m width n).surfaceBody initial := by
  simp [candidate2,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,dot_supported]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i
    exact i.isLt.trans_le hw

theorem candidate3_safe (rest : Algebra Carrier) (m width n : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : m*m≤bounds "candidate_vle") (hr1 : 3*m*m≤bounds "candidate_vmul")
    (hw : n≤bounds "candidate_vwhere") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (candidate3 m width n).surfaceBody initial := by
  simp [candidate3,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,dot_supported]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i
    have bound := local_bound m i.val pr
    simpa only [localIndex,rowIndex,colIndex] using bound.trans_le hr0
  · intro i
    have bound := group_offset_bound m ⟨groupIndex m i.val,group_bound m i.val⟩
      ⟨localIndex m i.val,local_bound m i.val pr⟩
    simpa only [groupIndex,localIndex,rowIndex,colIndex,Nat.mul_assoc,Nat.add_assoc] using bound.trans_le hr1
  · intro i
    have bound := group_offset_bound m ⟨groupIndex m i.val,group_bound m i.val⟩
      ⟨transposedIndex m i.val,transposed_bound m i.val pr⟩
    simpa only [groupIndex,transposedIndex,rowIndex,colIndex,Nat.mul_assoc,Nat.add_assoc] using bound.trans_le hr1
  · intro i
    exact i.isLt.trans_le hw

theorem candidate4_safe (rest : Algebra Carrier) (m width n : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat) (hr0 : 3*m*m≤bounds "candidate_vwhere")
    (hw : n≤bounds "out") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (candidate4 m width n).surfaceBody initial := by
  simp [candidate4,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,integralMod,integralFloorDiv,IntegerExpr.sameShape,dot_supported]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals try exact True.intro
  · intro i
    have bound := group_offset_bound m ⟨groupIndex m i.val,group_bound m i.val⟩
      ⟨localIndex m i.val,local_bound m i.val pr⟩
    simpa only [groupIndex,localIndex,rowIndex,colIndex,Nat.mul_assoc,Nat.add_assoc] using bound.trans_le hr0
  · intro i
    exact i.isLt.trans_le hw

theorem original_trace_safe (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat)
    (h0 : 3*m*width≤bounds "input0")
    (h1 : 3*m*m≤bounds "vbmm")
    (h2 : 3*m*m≤bounds "out")
    (initial : State Carrier) (t : OriginalTrace rest m width initial) :
    Safety.traceSafeList (model rest) bounds (originalSource m width).surfaceBody initial := by
  rw [original_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨original0_safe rest (m) (width) pr pw bounds h0 h1 initial,?_⟩
  intro z0 hz0
  have same : z0=t.s0 := Option.some.inj (hz0.symm.trans t.h0)
  subst z0
  exact original1_safe rest (m) (width) (3*m*m) pr pw bounds h1 h2 t.s0

theorem candidate_trace_safe (rest : Algebra Carrier) (m width : Nat) (pr : 0<m) (pw : 0<width)
    (bounds : RegionName → Nat)
    (h0 : 3*m*width≤bounds "input0")
    (h1 : 3*m*m≤bounds "candidate_vbmm")
    (h2 : 3*m*m≤bounds "candidate_vmul")
    (h3 : m*m≤bounds "candidate_vle")
    (h4 : 3*m*m≤bounds "candidate_vwhere")
    (h5 : 3*m*m≤bounds "out")
    (initial : State Carrier) (t : CandidateTrace rest m width initial) :
    Safety.traceSafeList (model rest) bounds (candidateSource m width).surfaceBody initial := by
  rw [candidate_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨candidate0_safe rest (m) (width) pr pw bounds h0 h1 initial,?_⟩
  intro z0 hz0
  have same : z0=t.s0 := Option.some.inj (hz0.symm.trans t.h0)
  subst z0
  rw [Safety.traceSafeList_append]
  refine ⟨candidate1_safe rest (m) (width) (3*m*m) pr pw bounds h1 h2 t.s0,?_⟩
  intro z1 hz1
  have same : z1=t.s1 := Option.some.inj (hz1.symm.trans t.h1)
  subst z1
  rw [Safety.traceSafeList_append]
  refine ⟨candidate2_safe rest (m) (width) (m*m) pr pw bounds h3 t.s1,?_⟩
  intro z2 hz2
  have same : z2=t.s2 := Option.some.inj (hz2.symm.trans t.h2)
  subst z2
  rw [Safety.traceSafeList_append]
  refine ⟨candidate3_safe rest (m) (width) (3*m*m) pr pw bounds h3 h2 h4 t.s2,?_⟩
  intro z3 hz3
  have same : z3=t.s3 := Option.some.inj (hz3.symm.trans t.h3)
  subst z3
  exact candidate4_safe rest (m) (width) (3*m*m) pr pw bounds h4 h5 t.s3

#axiomsClean original0_safe

#axiomsClean original1_safe

#axiomsClean original_trace_safe

#axiomsClean candidate0_safe

#axiomsClean candidate1_safe

#axiomsClean candidate2_safe

#axiomsClean candidate3_safe

#axiomsClean candidate4_safe

#axiomsClean candidate_trace_safe

end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph

namespace VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem original_trace_frame (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier)
    (t : OriginalTrace rest m width initial) (q : RegionName) (offset : Nat)
    (h0 : q≠"vbmm" ∨ 3*m*m≤offset)
    (h1 : q≠"out" ∨ 3*m*m≤offset)
    : t.s1.mem q offset=initial.mem q offset := by
  rw [original1_frame_run rest (m) (width) (3*m*m) t.s0 t.s1 t.h1 q offset h1]
  rw [original0_frame_run rest (m) (width) initial t.s0 t.h0 q offset h0]
#axiomsClean original_trace_frame

theorem candidate_trace_frame (rest : Algebra Carrier) (m width : Nat) (initial : State Carrier)
    (t : CandidateTrace rest m width initial) (q : RegionName) (offset : Nat)
    (h0 : q≠"candidate_vbmm" ∨ 3*m*m≤offset)
    (h1 : q≠"candidate_vmul" ∨ 3*m*m≤offset)
    (h2 : q≠"candidate_vle" ∨ m*m≤offset)
    (h3 : q≠"candidate_vwhere" ∨ 3*m*m≤offset)
    (h4 : q≠"out" ∨ 3*m*m≤offset)
    : t.s4.mem q offset=initial.mem q offset := by
  rw [candidate4_frame_run rest (m) (width) (3*m*m) t.s3 t.s4 t.h4 q offset h4]
  rw [candidate3_frame_run rest (m) (width) (3*m*m) t.s2 t.s3 t.h3 q offset h3]
  rw [candidate2_frame_run rest (m) (width) (m*m) t.s1 t.s2 t.h2 q offset h2]
  rw [candidate1_frame_run rest (m) (width) (3*m*m) t.s0 t.s1 t.h1 q offset h1]
  rw [candidate0_frame_run rest (m) (width) initial t.s0 t.h0 q offset h0]
#axiomsClean candidate_trace_frame

end
end VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph
