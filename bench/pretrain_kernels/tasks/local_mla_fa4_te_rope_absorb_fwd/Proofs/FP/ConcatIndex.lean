import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Meta.StatementAudit
import bench.pretrain_kernels.tasks.local_mla_fa4_te_rope_absorb_fwd.Kernels

namespace VeriTile.Bench.PretrainKernels.local_mla_fa4_te_rope_absorb_fwd.ConcatIndex

open VeriTile Triton FP.Structural

noncomputable section

inductive Offset where
  | lane
  | combine (a b : Offset)
  | subtract (a : Offset) (n : Nat)
  | scale (a : Offset) (n : Nat)
  | divide (a : Offset) (n : Nat)
  | modulo (a : Offset) (n : Nat)

def Offset.atLane : Offset → Nat → Nat
  | .lane, i => i
  | .combine a b, i => a.atLane i + b.atLane i
  | .subtract a n, i => a.atLane i - n
  | .scale a n, i => a.atLane i * n
  | .divide a n, i => a.atLane i / n
  | .modulo a n, i => a.atLane i % n

def Offset.expression (rows : Nat) (index : RegName) : Offset → Op .nat [rows]
  | .lane => .ref .nat [rows] index
  | .combine a b => .add .nat (.consSame .nil) (a.expression rows index) (b.expression rows index)
  | .subtract a n => .sub .nat .scalarR (a.expression rows index) (.constNat n)
  | .scale a n => .mul .nat .scalarR (a.expression rows index) (.constNat n)
  | .divide a n => .div .nat .scalarR (a.expression rows index) (.constNat n)
  | .modulo a n => .mod .nat .scalarR (a.expression rows index) (.constNat n)

private theorem const_eval {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (s : State α) (n : Nat) :
    FP.Structural.evalOp M p (.constNat n) s = some (fun _ => n) := by rw [evalOp_unfold]

theorem offset_eval {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (index : RegName) (s : State α) (coordinates : Values α .nat [rows])
    (indexed : s.regs .nat [rows] index = some coordinates) (address : Offset) :
    FP.Structural.evalOp M p (address.expression rows index) s =
      some (fun i => address.atLane (coordinates i)) := by
  induction address with
  | lane =>
    rw [Offset.expression, evalOp_unfold]
    exact indexed
  | combine a b ha hb =>
    rw [Offset.expression, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.expression rows index) s
      let bv ← FP.Structural.evalOp M p (b.expression rows index) s
      pure (bop (numeric M p .add .nat) (.consSame .nil) av bv)) = _
    rw [ha, hb]
    rfl
  | subtract a n ha =>
    rw [Offset.expression, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.expression rows index) s
      let bv ← FP.Structural.evalOp M p (.constNat n) s
      pure (bop (numeric M p .sub .nat) .scalarR av bv)) = _
    rw [ha, const_eval]
    rfl
  | scale a n ha =>
    rw [Offset.expression, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.expression rows index) s
      let bv ← FP.Structural.evalOp M p (.constNat n) s
      pure (bop (numeric M p .mul .nat) .scalarR av bv)) = _
    rw [ha, const_eval]
    rfl
  | divide a n ha =>
    rw [Offset.expression, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.expression rows index) s
      let bv ← FP.Structural.evalOp M p (.constNat n) s
      pure (bop (numeric M p .div .nat) .scalarR av bv)) = _
    rw [ha, const_eval]
    rfl
  | modulo a n ha =>
    rw [Offset.expression, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.expression rows index) s
      let bv ← FP.Structural.evalOp M p (.constNat n) s
      pure (bop (integralMod .nat) .scalarR av bv)) = _
    rw [ha, const_eval]
    rfl

private theorem const_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (s : State α) (bounds : RegionName → Nat) (n : Nat) :
    Safety.safeOp M p bounds s (.constNat n) := by rw [Safety.safeOp.eq_def]; trivial

theorem offset_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (index : RegName) (s : State α) (bounds : RegionName → Nat) (address : Offset) :
    Safety.safeOp M p bounds s (address.expression rows index) := by
  induction address with
  | lane => rw [Offset.expression, Safety.safeOp.eq_def]; trivial
  | combine _ _ a b => rw [Offset.expression, Safety.safeOp.eq_def]; exact ⟨a,b⟩
  | subtract _ _ a => rw [Offset.expression, Safety.safeOp.eq_def]; exact ⟨a,const_safe _ _ _ _ _⟩
  | scale _ _ a => rw [Offset.expression, Safety.safeOp.eq_def]; exact ⟨a,const_safe _ _ _ _ _⟩
  | divide _ _ a => rw [Offset.expression, Safety.safeOp.eq_def]; exact ⟨a,const_safe _ _ _ _ _⟩
  | modulo _ _ a => rw [Offset.expression, Safety.safeOp.eq_def]; exact ⟨a,const_safe _ _ _ _ _⟩

def load (rows : Nat) (index : RegName) {d : TileDType} (region : Region d) (address : Offset) :
    Op d [rows] := .load d (.region region (address.expression rows index)) .none

theorem load_eval {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (index : RegName) (s : State α) (coordinates : Values α .nat [rows])
    (indexed : s.regs .nat [rows] index = some coordinates) {d : TileDType}
    (region : Region d) (address : Offset) :
    FP.Structural.evalOp M p (load rows index region address) s =
      some (fun i => (s.mem (Region.cast region) (address.atLane (coordinates i))).read d) := by
  rw [load, evalOp_unfold]
  change (do
    let addresses : TileIndex [rows] → RegionName × Nat ←
      (FP.Structural.evalOp M p (address.expression rows index) s).map
        (fun (offsets : Values α .nat [rows]) i => (Region.cast region, offsets i))
    pure (fun i => (s.mem (addresses i).1 (addresses i).2).read d)) = _
  rw [offset_eval M p rows index s coordinates indexed address]
  rfl

theorem load_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (index : RegName) (s : State α) (coordinates : Values α .nat [rows])
    (indexed : s.regs .nat [rows] index = some coordinates) {d : TileDType}
    (region : Region d) (address : Offset) (bounds : RegionName → Nat)
    (bounded : ∀ i, address.atLane (coordinates i) < bounds (Region.cast region)) :
    Safety.safeOp M p bounds s (load rows index region address) := by
  rw [load, Safety.safeOp.eq_def]
  refine ⟨offset_safe M p rows index s bounds address, trivial, ?_⟩
  rw [Safety.addressSafe, offset_eval M p rows index s coordinates indexed address]
  intro offsets result i _
  cases result
  exact bounded i

private def rotaryLane : Offset := .modulo .lane 192

private def guard (rows : Nat) (index : RegName) : Op .bool [rows] :=
  .lt .nat .scalarR (rotaryLane.expression rows index) (.constNat 128)

private theorem guard_eval {α : Type} [Inhabited α] (M : Algebra α)
    (rows : Nat) (index : RegName) (s : State α)
    (indexReady : s.regs .nat [rows] index = some (fun i => i.1.val)) :
    FP.Structural.evalOp M none (guard rows index) s =
      some (fun i => decide (i.1.val % 192 < 128)) := by
  rw [guard, evalOp_unfold]
  change (do
    let v ← FP.Structural.evalOp M none (rotaryLane.expression rows index) s
    let n ← FP.Structural.evalOp M none (.constNat 128) s
    pure (bop (fun x y : Nat => decide (x < y)) .scalarR v n)) = _
  rw [offset_eval M none rows index s _ indexReady rotaryLane, const_eval]
  rfl

def choose (rows : Nat) (index : RegName) (a b : Region .bf16) (left right : Offset) :
    ComputeExpr .bf16 [rows] :=
  .alg (.where (guard rows index) (load rows index a left) (load rows index b right))

theorem choose_eval {α : Type} [Inhabited α] (M : Algebra α) (rows : Nat) (index : RegName)
    (s : State α) (indexReady : s.regs .nat [rows] index = some (fun i => i.1.val))
    (a b : Region .bf16) (left right : Offset) :
    evalExpr M (choose rows index a b left right) s =
      some (fun i => if i.1.val % 192 < 128
        then (s.mem (Region.cast a) (left.atLane i.1.val)).read .bf16
        else (s.mem (Region.cast b) (right.atLane i.1.val)).read .bf16) := by
  rw [choose, evalExpr, evalOp_unfold]
  change (do
    let active ← FP.Structural.evalOp M none (guard rows index) s
    let first ← FP.Structural.evalOp M none (load rows index a left) s
    let second ← FP.Structural.evalOp M none (load rows index b right) s
    pure (fun i => if active i then first i else second i)) = _
  rw [guard_eval M rows index s indexReady, load_eval M none rows index s _ indexReady a left,
    load_eval M none rows index s _ indexReady b right]
  simp [decide_eq_true_eq]

theorem choose_safe {α : Type} [Inhabited α] (M : Algebra α) (rows : Nat) (index : RegName)
    (s : State α) (indexReady : s.regs .nat [rows] index = some (fun i => i.1.val))
    (a b : Region .bf16) (left right : Offset) (limits : RegionName → Nat)
    (leftFits : ∀ i : Fin rows, left.atLane i.val < limits (Region.cast a))
    (rightFits : ∀ i : Fin rows, right.atLane i.val < limits (Region.cast b)) :
    Safety.safeExpr M limits s (choose rows index a b left right) := by
  rw [choose, Safety.safeExpr, Safety.safeOp.eq_def]
  refine ⟨?_, load_safe M none rows index s _ indexReady a left limits (fun i => leftFits i.1),
    load_safe M none rows index s _ indexReady b right limits (fun i => rightFits i.1)⟩
  rw [guard, Safety.safeOp.eq_def]
  exact ⟨offset_safe M none rows index s limits rotaryLane, const_safe M none s limits 128⟩

private def component (divisor count stride : Nat) : Offset :=
  .scale (.modulo (.divide .lane divisor) count) stride

def headOffset (batchStride rowStride headStride : Nat) : Offset :=
  let plane := Offset.combine
    (.combine (.combine (component 196608 2 batchStride) (component 192 128 rowStride))
      (component 24576 8 headStride))
    (.subtract rotaryLane 0)
  .combine
    (.combine (.scale (.modulo (.divide plane batchStride) 2) batchStride)
      (.scale (.modulo (.divide plane rowStride) 128) rowStride))
    (.modulo plane rowStride)

def queryRotary : Offset :=
  .combine
    (.combine (.combine (component 196608 2 65536) (component 24576 8 8192))
      (component 192 128 64))
    (.modulo (.subtract rotaryLane 128) 64)

def keyRotary : Offset :=
  .combine (.combine (component 196608 2 8192) (component 192 128 64))
    (.modulo (.subtract rotaryLane 128) 64)

theorem query_head_bound (i : Nat) : (headOffset 196608 1536 192).atLane i < 393216 := by
  simp only [headOffset, Offset.atLane]
  omega

theorem key_head_bound (i : Nat) : (headOffset 262144 2048 256).atLane i < 524288 := by
  simp only [headOffset, Offset.atLane]
  omega

theorem query_rotary_bound (i : Nat) : queryRotary.atLane i < 131072 := by
  simp only [queryRotary, rotaryLane, component, Offset.atLane]
  omega

theorem key_rotary_bound (i : Nat) : keyRotary.atLane i < 16384 := by
  simp only [keyRotary, rotaryLane, component, Offset.atLane]
  omega

theorem query_source :
    ((Kernels.original.surfaceBody.drop 343).take 1) =
      [.assign .bf16 [393216] "r66_value"
        (choose 393216 "r66_z" ⟨"vmm_1"⟩ ⟨"vcat_2"⟩ (headOffset 196608 1536 192) queryRotary)] := rfl

theorem key_source :
    ((Kernels.original.surfaceBody.drop 348).take 1) =
      [.assign .bf16 [393216] "r67_value"
        (choose 393216 "r67_z" ⟨"vmm_3"⟩ ⟨"vcat_3"⟩ (headOffset 262144 2048 256) keyRotary)] := rfl


#axiomsClean choose_eval
#axiomsClean choose_safe
#axiomsClean query_source
#axiomsClean key_source

end
end VeriTile.Bench.PretrainKernels.local_mla_fa4_te_rope_absorb_fwd.ConcatIndex
