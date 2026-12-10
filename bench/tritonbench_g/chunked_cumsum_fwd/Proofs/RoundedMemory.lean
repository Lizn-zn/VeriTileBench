import bench.tritonbench_g.chunked_cumsum_fwd.Proofs.RoundedExecution
import bench.tritonbench_g.chunked_cumsum_fwd.Proofs.RoundedSourcePair

/-! Actual typed scan/reduction support and per-tile writeback, read stability,
consistent writers and exterior frame. The scan is the actual model operation;
it may use any permitted reduction plan. -/

namespace VeriTile.Bench.Repairs.ChunkedCumsumFwd.Actual
open VeriTile Triton FP.Structural RoundedExt Kernel Kernel.Math Kernel.Scalar
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def scanValue (M : Algebra Ext) (c : Geometry) (x : FP.Structural.Values Ext .real [c.BH,c.BC]) :=
  (M.scan none (shape:=[c.BH,c.BC]) .sum (1:Fin 2) .forward x).getD (fun _=>Ext.fin 0)

structure Good (M : Algebra Ext) : Prop where
  le : ∀ p d,M.compareLe p d=some Ext.le
  minimum : ∀ p d,M.minimum p d=some Ext.minNum
  scan : ∀ c x,M.scan none (shape:=[c.BH,c.BC]) .sum (1:Fin 2) .forward x=some (scanValue M c x)
  mul : RoundedSourcePair.MulComm M

theorem good_rounded (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) :=
  ⟨fun _ _=>rfl,fun _ _=>rfl,fun _ _=>rfl,RoundedSourcePair.rounded_mul_comm r plans⟩

def ports (M : Algebra Ext) (good : Good M) (c : Geometry) : Actual.Primitives Ext c :=
  ⟨M,Ext.le,Ext.minNum,scanValue M c,good.le,good.minimum,good.scan c⟩

def outputValues (c : Geometry) (p : Actual.Primitives Ext c) (bias soft : Bool)
    (lower upper : Ext) (l : Launch) (s : State Ext) : FP.Structural.Values Ext .real [c.BH,c.BC] :=
  fun i=>p.model.cast none .real .fp32 (preparedTile c p bias soft lower upper l s i)

def sumValues (c : Geometry) (p : Actual.Primitives Ext c) (bias soft : Bool)
    (lower upper : Ext) (l : Launch) (s : State Ext) : FP.Structural.Values Ext .real [c.BH,c.BC] :=
  fun i=>p.model.cast none .real .fp32 (p.scanOp
    (fun j=>p.model.binary (some .fp32) .real .mul
      (preparedTile c p bias soft lower upper l s j) (rateRaw c p l s.mem j.1.val)) i)

theorem tileMemory_eq (c : Geometry) (p : Actual.Primitives Ext c) (bias soft : Bool)
    (lower upper : Ext) (l : Launch) (s : State Ext) :
    tileMemory c p bias soft lower upper l s =
      scatter c l "sum" (sumValues c p bias soft lower upper l s)
        (scatter c l "out" (outputValues c p bias soft lower upper l s) s.mem) := by
  have rate (i : Nat) :
    rateRaw c p l (scatter c l "out" (outputValues c p bias soft lower upper l s) s.mem) i=
      rateRaw c p l s.mem i := by
    unfold rateRaw
    split_ifs
    · rw [scatter_frame _ _ _ _ _ _ _ (.inl (by decide))]
    · rfl
  unfold tileMemory sumValues outputValues
  dsimp only
  unfold outputValues at rate
  simp only [rate]

theorem output_congr (c : Geometry) (p : Actual.Primitives Ext c) (bias soft : Bool)
    (lower upper : Ext) (l : Launch) (s a : State Ext) (same : InputEq s a) :
    outputValues c p bias soft lower upper l s=outputValues c p bias soft lower upper l a ∧
    sumValues c p bias soft lower upper l s=sumValues c p bias soft lower upper l a := by
  have prep : preparedTile c p bias soft lower upper l s=preparedTile c p bias soft lower upper l a := by
    funext i; simp [preparedTile,dtRaw,biasRaw,same.1,same.2.1]
  have rates : ∀ i,rateRaw c p l s.mem i=rateRaw c p l a.mem i := by intro i; simp [rateRaw,same.2.2]
  constructor
  · funext i
    unfold outputValues
    rw [prep]
  · funext i
    unfold sumValues
    simp only [prep,rates]

theorem tile_frame (c : Geometry) (p : Actual.Primitives Ext c) (sizes : Sizes c)
    (bias soft : Bool) (lower upper : Ext) (l : Launch) (hl : c.valid l)
    (s : State Ext) (r : RegionName) (o : Nat) (outside : ¬tileFootprint c l (r,o)) :
    (sourceRun c p bias soft lower upper l s).val.mem r o=s.mem r o := by
  have ho : r≠"out" ∨ ∀ i : TileIndex [c.BH,c.BC],
      activeOutput c.layout l i.1.val i.2.1.val → o≠outAddress c.layout l i.1.val i.2.1.val := by
    by_cases eq : r="out"
    · exact .inr (fun i hi e=>outside (.inl ⟨eq,i.1,i.2.1,hi,e⟩))
    · exact .inl eq
  have hs : r≠"sum" ∨ ∀ i : TileIndex [c.BH,c.BC],
      activeOutput c.layout l i.1.val i.2.1.val → o≠outAddress c.layout l i.1.val i.2.1.val := by
    by_cases eq : r="sum"
    · exact .inr (fun i hi e=>outside (.inr ⟨eq,i.1,i.2.1,hi,e⟩))
    · exact .inl eq
  rw [sourceRun_mem c p sizes bias soft lower upper l hl,tileMemory_eq,
      scatter_frame _ _ _ _ _ _ _ hs,scatter_frame _ _ _ _ _ _ _ ho]

theorem output_mem_congr (c : Geometry) (p : Actual.Primitives Ext c) (bias soft : Bool)
    (lower upper : Ext) (l : Launch) (hl : c.valid l) (s a : State Ext) (same : InputEq s a)
    (r : RegionName) (o : Nat) (hit : tileFootprint c l (r,o)) :
    tileMemory c p bias soft lower upper l s r o=tileMemory c p bias soft lower upper l a r o := by
  have values := output_congr c p bias soft lower upper l s a same
  rw [tileMemory_eq,tileMemory_eq,values.1,values.2]
  rcases hit with ⟨hr,i,j,h,e⟩|⟨hr,i,j,h,e⟩
  · change r = _ at hr
    change o = _ at e
    subst r; subst o
    let t : TileIndex [c.BH,c.BC] := (i,j,())
    have active : activeOutput c.layout l t.1.val t.2.1.val := h
    rw [scatter_frame c l "sum" _ _ "out" _ (.inl (by decide)),scatter_frame c l "sum" _ _ "out" _ (.inl (by decide))]
    rw [scatter_readback c l hl _ _ _ t active,scatter_readback c l hl _ _ _ t active]
  · change r = _ at hr
    change o = _ at e
    subst r; subst o
    let t : TileIndex [c.BH,c.BC] := (i,j,())
    have active : activeOutput c.layout l t.1.val t.2.1.val := h
    rw [scatter_readback c l hl _ _ _ t active,scatter_readback c l hl _ _ _ t active]

#axiomsClean good_rounded
#axiomsClean tile_frame
#axiomsClean output_mem_congr
end
end VeriTile.Bench.Repairs.ChunkedCumsumFwd.Actual
