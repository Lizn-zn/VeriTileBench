import bench.tritonbench_g.chunked_cumsum_fwd.FPEquiv
import bench.tritonbench_g.chunked_cumsum_fwd.Proofs.LegacyFPEquiv
import bench.tritonbench_g.chunked_cumsum_fwd.Proofs.AccessSafety
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.StrictLaunches

/-! Reuse the source execution, address and safety lemmas with the actual typed
scan callback, including the untagged scan slot and the actual masked load and
store cast/literal slots. No assumption that the rounded reduction plan is the
legacy native prefix plan is used. -/

namespace VeriTile.Bench.Repairs.ChunkedCumsumFwd.Actual
open VeriTile Triton FP.Structural RoundedExt
open Kernel Kernel.Math Kernel.Scalar
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

structure Primitives (α : Type) (c : Geometry) where
  model : Algebra α
  lessEqual : α → α → Bool
  minimum : α → α → α
  scanOp : Values α .real [c.BH,c.BC] → Values α .real [c.BH,c.BC]
  le_support : ∀ p d, model.compareLe p d=some lessEqual
  minimum_support : ∀ p d,model.minimum p d=some minimum
  scan_support : ∀ x : Values α .real [c.BH,c.BC],
    model.scan none (shape := [c.BH,c.BC]) .sum (1 : Fin 2) .forward x = some (scanOp x)

def sourceRun {α : Type} [Inhabited α] (c : Geometry) (p : Primitives α c)
    (hasBias useSoftplus : Bool) (lower upper : α) (l : Launch) (s : State α) :
    {v : State α // FP.Structural.exec p.model (kernel c hasBias useSoftplus)
      (tileState l (bindBounds s lower upper)) = some v} := by
  cases hasBias <;> cases useSoftplus
  all_goals
    refine ⟨?_,?_⟩
    swap
    simp (maxSteps := 1200000) [FP.Structural.exec,kernel,_chunk_cumsum_fwd_kernel,
      ComputeKernel.surfaceBody,run,step,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,store,
      Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,natLe,numericLt,numericLe,tileState,bindBounds,ofFloat,toFloat,
      integralMod,IntegerExpr.same_left,IntegerExpr.same_right,Op.natToUnsigned,
      TileShape.axisDim,Region.cast,State.setReg,Geometry.layout,scatter_regs,
      p.le_support,p.minimum_support,p.scan_support]
    try rfl

def prepare {α : Type} (c : Geometry) (p : Primitives α c)
    (hasBias useSoftplus : Bool) (lower upper : α)
    (active : Bool) (x bias : α) : α :=
  let m := p.model
  let x := m.cast (some .fp32) .fp32 .real x
  let bias := m.cast (some .fp32) .fp32 .real bias
  let x := if hasBias then m.binary (some .fp32) .real .add x bias else x
  let x := if useSoftplus then
    if p.lessEqual x (m.literal (some .fp32) .real 20.0) then
      m.unary (some .fp32) .log (m.binary (some .fp32) .real .add
        (m.literal (some .fp32) .real 1.0) (m.unary (some .fp32) .exp x)) else x
    else x
  let x := m.binary (some .fp32) .real .max x lower
  let x := p.minimum x upper
  if active then x else m.literal (some .fp32) .real 0.0

def dtRaw {α : Type} [Inhabited α] (c : Geometry) (p : Primitives α c)
    (l : Launch) (s : State α) (i j : Nat) : α :=
  if activeInput c.layout l i j then (s.mem "dt" (dtAddress c.layout l i j)).read .fp32
  else p.model.cast none .real .fp32 (p.model.literal none .real 0.0)

def biasRaw {α : Type} [Inhabited α] (c : Geometry) (p : Primitives α c)
    (l : Launch) (s : State α) (i : Nat) : α :=
  if head c.layout l i < c.heads then (s.mem "bias" (head c.layout l i*c.biasHead)).read .fp32
  else p.model.cast none .real .fp32 (p.model.literal none .real 0.0)

def preparedTile {α : Type} [Inhabited α] (c : Geometry) (p : Primitives α c)
    (hasBias useSoftplus : Bool) (lower upper : α)
    (l : Launch) (s : State α) (i : TileIndex [c.BH,c.BC]) : α :=
  prepare c p hasBias useSoftplus lower upper (decide (activeInput c.layout l i.1.val i.2.1.val))
    (dtRaw c p l s i.1.val i.2.1.val) (biasRaw c p l s i.1.val)

def rateRaw {α : Type} [Inhabited α] (c : Geometry) (p : Primitives α c)
    (l : Launch) (mem : RegionName → Nat → Cell α) (i : Nat) : α :=
  p.model.cast (some .fp32) .fp32 .real
    (if head c.layout l i < c.heads then (mem "rate" (head c.layout l i*c.rateHead)).read .fp32
     else p.model.cast none .real .fp32 (p.model.literal none .real 0.0))

def tileMemory {α : Type} [Inhabited α] (c : Geometry) (p : Primitives α c)
    (hasBias useSoftplus : Bool) (lower upper : α)
    (l : Launch) (s : State α) : RegionName → Nat → Cell α :=
  let prepared := preparedTile c p hasBias useSoftplus lower upper l s
  let middle := scatter c l "out" (fun i => p.model.cast none .real .fp32 (prepared i)) s.mem
  let scaled := fun i : TileIndex [c.BH,c.BC] => p.model.binary (some .fp32) .real .mul
    (prepared i) (rateRaw c p l middle i.1.val)
  let scanned := p.scanOp scaled
  scatter c l "sum" (fun i => p.model.cast none .real .fp32 (scanned i)) middle

theorem sourceRun_mem {α : Type} [Inhabited α] (c : Geometry) (p : Primitives α c)
    (sizes : Sizes c) (hasBias useSoftplus : Bool) (lower upper : α)
    (l : Launch) (hl : c.valid l) (s : State α) :
    (sourceRun c p hasBias useSoftplus lower upper l s).val.mem =
      tileMemory c p hasBias useSoftplus lower upper l s := by
  obtain ⟨hn,hh,hc,hb,hk,hhead⟩ := scalar_mods c sizes l hl
  simp only [Nat.reducePow] at hn hh hc hb hk hhead
  have hrow (i : Fin c.BH) : i.val % 18446744073709551616 = i.val := row_mod c i
  have hcol (j : Fin c.BC) : j.val % 18446744073709551616 = j.val := column_mod c sizes j
  have hone : (1.0 : ℝ) = 1 := by norm_num
  cases hasBias <;> cases useSoftplus
  all_goals simp only [sourceRun,store,scatter_mem]
  all_goals simp [tileMemory,scatter,preparedTile,prepare,dtRaw,biasRaw,rateRaw,activeInput,activeOutput,
    dtAddress,outAddress,head,Geometry.layout,bop,Broadcast.leftIndex,Broadcast.rightIndex,
    TileShape.dropInsertedIndex,tileState,bindBounds,State.setReg,decide_eq_true_eq,limit_eq,
    integralMod,IntegerExpr.same_left,IntegerExpr.same_right,
    hn,hh,hc,hb,hk,hhead,hrow,hcol,hone,Nat.add_assoc]
  all_goals try rfl

theorem source_traceSafe {α : Type} [Inhabited α]
    (c : Geometry) (p : Primitives α c) (sizes : Sizes c)
    (hasBias useSoftplus : Bool) (lower upper : α)
    (l : Launch) (hl : c.valid l) (s : State α) (bounds : RegionName → Nat)
    (hdt : ∀ (i : Fin c.BH) (j : Fin c.BC), activeInput c.layout l i.val j.val →
      dtAddress c.layout l i.val j.val < bounds "dt")
    (hbias : hasBias = Bool.true → ∀ i : Fin c.BH, head c.layout l i.val < c.heads →
      head c.layout l i.val * c.biasHead < bounds "bias")
    (hrate : ∀ i : Fin c.BH, head c.layout l i.val < c.heads →
      head c.layout l i.val * c.rateHead < bounds "rate")
    (hout : ∀ (i : Fin c.BH) (j : Fin c.BC), activeOutput c.layout l i.val j.val →
      outAddress c.layout l i.val j.val < bounds "out")
    (hsum : ∀ (i : Fin c.BH) (j : Fin c.BC), activeOutput c.layout l i.val j.val →
      outAddress c.layout l i.val j.val < bounds "sum") :
    FP.Structural.TraceSafe p.model bounds (kernel c hasBias useSoftplus)
      (tileState l (bindBounds s lower upper)) := by
  obtain ⟨hn, hh, hc, hb, hk, hhead⟩ := scalar_mods c sizes l hl
  simp only [Nat.reducePow] at hn hh hc hb hk hhead
  have hrow (i : Fin c.BH) : i.val % 18446744073709551616 = i.val := row_mod c i
  have hcol (j : Fin c.BC) : j.val % 18446744073709551616 = j.val := column_mod c sizes j
  cases hasBias <;> cases useSoftplus
  all_goals
    simp (maxSteps := 1500000) [FP.Structural.TraceSafe, kernel, _chunk_cumsum_fwd_kernel,
      ComputeKernel.surfaceBody, Safety.traceSafeList_unfold, Safety.stepSafe_unfold,
      Safety.safeExpr_unfold, Safety.safeCompute_unfold, Safety.safeOp_unfold,
      Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
      Safety.maskActive_unfold, run, step, FP.Structural.evalExpr, evalComputeOp,
      evalOp_unfold, store, Option.bind,  ComputeDType.eraseDType, numeric, bop, natLt, natLe,
      numericLt, numericLe, tileState, bindBounds, ofFloat, toFloat, integralMod,
      IntegerExpr.same_left, IntegerExpr.same_right, Op.natToUnsigned,
      TileShape.axisDim, Region.cast, State.setReg, Geometry.layout, scatter_regs,
      p.le_support, p.minimum_support, p.scan_support, hn, hh, hc, hb, hk, hhead,
      hrow, hcol, limit_eq, Nat.add_assoc]
  all_goals
    simp only [activeInput, activeOutput, dtAddress, outAddress, head, Geometry.layout,
      Nat.add_assoc] at hdt hbias hrate hout hsum
  all_goals aesop


#axiomsClean sourceRun
#axiomsClean sourceRun_mem
#axiomsClean source_traceSafe
end
end VeriTile.Bench.Repairs.ChunkedCumsumFwd.Actual
