import bench.tritonbench_g.lora_expand_gemv.FPEquiv
import bench.tritonbench_g.lora_expand_gemv.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.Actual
open VeriTile Triton FP.Structural FPValue
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

/-- The actual typed sum callback: no fixed or substituted reduction plan. -/
structure Ports (α : Type) where
  model : Algebra α
  sum : Option ComputeDType → (dtype : FloatDType) → {shape : TileShape} →
    (ax : Fin shape.length) → (keep : Bool) → Values α dtype.toTileDType shape →
    Values α dtype.toTileDType (TileShape.reduceShape shape ax keep)
  sum_support : ∀ p dtype shape (ax : Fin shape.length) keep (xs : Values α dtype.toTileDType shape),
    model.reduceSumTyped p dtype (shape:=shape) ax keep xs=some (sum p dtype ax keep xs)

/-- The masked FP32 activation load and subsequent untagged half cast. -/
def inputValue {α : Type} [Inhabited α] (p : Ports α) (g : Geometry) (s : State α) (k : Nat) : α :=
  p.model.cast none .real .fp16 (p.model.fp32Load
    (if g.even=Bool.true ∨ k<g.K then (s.mem "X" (xoff g (s.pids 1) k)).read .real
     else p.model.literal (some .fp32) .real 0))

def weightValue {α : Type} [Inhabited α] (p : Ports α) (g : Geometry) (s : State α) (n k : Nat) : α :=
  if n<1 ∧ k<g.K then
    (s.mem "W" (woff g ((s.mem "I" (s.pids 1)).read .int).toNat (s.pids 0+n) k)).read .fp16
  else p.model.cast none .real .fp16 (p.model.literal none .real 0.0)

/-- ADD_INPUTS determines the source precision slot for both multiply and reduction. -/
def products {α : Type} [Inhabited α] (p : Ports α) (g : Geometry) (s : State α) : Values α .fp16 [256,g.block] :=
  fun i=>p.model.binary (if g.add then some .fp32 else none) .fp16 .mul
    (inputValue p g s i.2.1.val) (weightValue p g s i.1.val i.2.1.val)

def value {α : Type} [Inhabited α] (p : Ports α) (g : Geometry) (s : State α) : α :=
  let total:=p.model.cast (some .fp32) .fp16 .real
    (p.sum (if g.add then some .fp32 else none) .fp16 (shape:=[256,g.block]) (1:Fin 2) Bool.false (products p g s) (0,()))
  if g.add then p.model.binary (some .fp32) .real .add total
    (p.model.fp32Load ((s.mem "Y" (yoff g (s.pids 1) (s.pids 0))).read .real))
  else total

def memory {α : Type} [Inhabited α] (p : Ports α) (g : Geometry) (s : State α) : RegionName→Nat→Cell α :=
  if (s.mem "I" (s.pids 1)).read .int=-1 then s.mem
  else (s.write "Y" (yoff g (s.pids 1) (s.pids 0)) (.mk .real (value p g s))).mem

private theorem active_lanes : (TileShape.allIndices [256]).filter (fun i=>decide (i.1.val<1))=[(0,())] := by decide
private theorem active_lanes_zero : (TileShape.allIndices [256]).filter (fun i=>decide (i.1.val=0))=[(0,())] := by decide

theorem signed_weight_base (g : Geometry) (n : Nat) (z : Int) (nonneg : 0≤z) :
    ((g.l0 : Int)*z+(n:Int)*g.wn).toNat=z.toNat*g.l0+n*g.wn := by
  lift z to Nat using nonneg
  simp only [←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast]
  rw [Nat.mul_comm g.l0 z]

private theorem active_lanes_fin_zero : (TileShape.allIndices [256]).filter (fun i=>decide (i.1=0))=[(0,())] := by decide

theorem source_complete {α : Type} [Inhabited α] (p : Ports α) (g : Geometry) (s : State α) (positive : 0<g.N)
    (valid : (s.mem "I" (s.pids 1)).read .int=-1 ∨ 0≤(s.mem "I" (s.pids 1)).read .int) :
    ∃ t,FP.Structural.exec p.model (source .singleHalf .single g.parameters) s=some t ∧
      t.mem=memory p g s := by
  have sourceEq : source .singleHalf .single g.parameters =
      VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_kernel .single .half .single .i64
      "X" "W" "Y" "I" g.N g.K g.xm g.xk g.l0 g.wn g.wk g.ym g.yn 256 g.block g.N g.even g.add Bool.true := rfl
  rw [sourceEq]
  have one := length_one g positive
  change (g.N+g.N-1)/g.N=1 at one
  cases he : g.even <;> cases ha : g.add
  all_goals
    by_cases skipped : (s.mem "I" (s.pids 1)).read .int=-1
    all_goals
      refine ⟨?_,?_,?_⟩
      rotate_left
      · simp (maxSteps := 1500000) [ComputeKernel.surfaceBody,
          VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_kernel,
          FP.Structural.exec,run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,numeric,
          bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,FloatDType.numericDType,
          FloatDType.toTileDType,Region.cast,Option.bind,State.setReg,he,ha,one,skipped,p.sum_support]
        try rfl
        try (rw [FP.Structural.range]
             simp (maxSteps := 1500000) [run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,numeric,
              bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,FloatDType.numericDType,
              FloatDType.toTileDType,Region.cast,Option.bind,State.setReg,he,ha,one,skipped,p.sum_support]
             rw [FP.Structural.range]
             simp)
        try rfl
      · have hbase : (s.mem "I" (s.pids 1)).read .int≠-1 →
            ((g.l0:Int)*(s.mem "I" (s.pids 1)).read .int+(s.pids 0:Int)*g.wn).toNat=
            ((s.mem "I" (s.pids 1)).read .int).toNat*g.l0+s.pids 0*g.wn := by
          intro active
          exact signed_weight_base g _ _ (valid.resolve_left active)
        simp (maxSteps := 1500000) [memory,value,products,inputValue,weightValue,
          he,ha,one,skipped,TileShape.axisDim,hbase,
          State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
          TileShape.dropInsertedIndex,Region.cast,xoff,woff,yoff,Nat.add_assoc,Nat.add_mul]
        try rfl
        try rw [State.masked_scatter_eq_filter,active_lanes_fin_zero]
        try rw [State.masked_scatter_eq_filter,active_lanes_zero]
        try simp [State.write]
        try unfold products FP.Structural.bop
        try simp [inputValue,weightValue,he,ha,skipped,hbase,xoff,woff,yoff,State.write,
          Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,Nat.add_assoc,Nat.add_mul]
        try rfl

#axiomsClean source_complete
end
end VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.Actual
