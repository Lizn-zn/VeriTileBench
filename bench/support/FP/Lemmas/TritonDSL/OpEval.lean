import VeriTile.Triton.Semantics.Step

/-! One-step evaluation equations for Triton DSL operations and statements. -/
namespace VeriTile.Bench.Lemmas.TritonDSL

open VeriTile.Triton in
theorem evalOp_decodeFloat8E5 (bytes : Op .int shape) (s : BlockState) :
    @evalOp .real shape (.decodeFloat8E5 .real bytes) s =
      (evalOp bytes s).bind (Float8E5Bits.decodeTile .real) := by
  rw [evalOp.eq_def]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_expandDim_zero_ref_nat {D : Nat} (name : RegName) (s : BlockState) :
    @evalOp .nat [1, D] (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] name)) s =
      (s.regs .nat [D] name).bind (fun v =>
        some ({ data := fun i : TileIndex [1, D] => v.data (i.2.1, PUnit.unit) }
          : Tile .nat [1, D])) := by
  unfold evalOp; simp [Tile.expandDim]; rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_mul_of_eval {dtype : TileDType} (h : NumericDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (t : BlockState)
    (vx : Tile dtype a) (vy : Tile dtype b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.mul h bc x y) t = some (Tile.bop h.mul bc vx vy) := by
  rw [evalOp_mul, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_add_of_eval {dtype : TileDType} (h : NumericDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (t : BlockState)
    (vx : Tile dtype a) (vy : Tile dtype b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.add h bc x y) t = some (Tile.bop h.add bc vx vy) := by
  rw [evalOp_add, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_sub_of_eval {dtype : TileDType} (h : NumericDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (t : BlockState)
    (vx : Tile dtype a) (vy : Tile dtype b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.sub h bc x y) t = some (Tile.bop h.sub bc vx vy) := by
  rw [evalOp_sub, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_div_of_eval {dtype : TileDType} (h : NumericDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (t : BlockState)
    (vx : Tile dtype a) (vy : Tile dtype b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.div h bc x y) t = some (Tile.bop h.div bc vx vy) := by
  rw [evalOp_div, hx, hy]
  rfl

open VeriTile.Triton in
set_option maxRecDepth 20000 in
set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem evalOp_mul_constNat (s : BlockState) (name : RegName) (val c : Nat)
    (hr : s.regs .nat [] name = some (Tile.scalar val)) :
    evalOp (Op.mul .nat Broadcast.nil (Op.ref .nat [] name) (Op.constNat c)) s
      = some (Tile.scalar (val * c)) := by
  rw [evalOp_mul]
  simp only [evalOp_ref, evalOp_constNat, hr, Option.bind_eq_bind, Option.bind_some]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_floorDiv_nat {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .nat a) (y : Op .nat b) (t : BlockState)
    (vx : Tile .nat a) (vy : Tile .nat b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.floorDiv IntegralDType.nat bc x y) t
      = some (Tile.bop (IntegralDType.floorDiv IntegralDType.nat) bc vx vy) := by
  simp only [evalOp, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_load_ptr {dtype : TileDType} {sh : TileShape}
    (nm : RegName) (t : BlockState) (pt : Tile .ptr sh)
    (hp : t.regs .ptr sh nm = some pt) :
    evalOp (Op.load dtype (MemAccess.ptr (Op.ref .ptr sh nm)) MaskOpt.none) t
      = some (⟨fun i => t.readMemValue dtype (pt.data i).1 (pt.data i).2⟩
          : Tile dtype sh) := by
  simp only [evalOp, evalOp_ref, hp]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_lt_of_eval {dtype : TileDType} (h : ComparableDType dtype)
    {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op dtype a) (y : Op dtype b) (t : BlockState)
    (vx : Tile dtype a) (vy : Tile dtype b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.lt h bc x y) t = some (Tile.cop h.lt bc vx vy) := by
  rw [evalOp_lt, hx, hy]
  rfl

open VeriTile.Triton in
theorem evalOp_load_ptr_mask_other_real {sh : TileShape}
    (nm : RegName) (t : BlockState) (pt : Tile .ptr sh)
    (mk : Op .bool sh) (ot : Op .real sh) (mv : Tile .bool sh) (ov : Tile .real sh)
    (hp : t.regs .ptr sh nm = some pt)
    (hm : evalOp mk t = some mv) (ho : evalOp ot t = some ov) :
    evalOp (Op.load .real (MemAccess.ptr (Op.ref .ptr sh nm))
        (MaskOpt.maskOther mk ot)) t
      = some (⟨fun i => if mv.data i then
            t.readMemValue .real (pt.data i).1 (pt.data i).2 else ov.data i⟩ :
          Tile .real sh) := by
  simp only [evalOp, evalOp_ref, hp, hm, ho]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_load_ptr_mask_other {dtype : TileDType} {sh : TileShape}
    (nm : RegName) (maskOp : Op .bool sh) (otherOp : Op dtype sh)
    (t : BlockState) (pt : Tile .ptr sh) (masks : Tile .bool sh)
    (others : Tile dtype sh)
    (hp : t.regs .ptr sh nm = some pt)
    (hm : evalOp maskOp t = some masks)
    (ho : evalOp otherOp t = some others) :
    evalOp (Op.load dtype (MemAccess.ptr (Op.ref .ptr sh nm))
        (MaskOpt.maskOther maskOp otherOp)) t
      = some (⟨fun i => if masks.data i
            then t.readMemValue dtype (pt.data i).1 (pt.data i).2
            else others.data i⟩ : Tile dtype sh) := by
  simp only [evalOp, evalOp_ref, hp, hm, ho]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_sub_scalar_nat (x y : Op .nat []) (t : BlockState) (u v : Nat)
    (hx : evalOp x t = some (Tile.scalar u))
    (hy : evalOp y t = some (Tile.scalar v)) :
    evalOp (Op.sub .nat Broadcast.nil x y) t = some (Tile.scalar (u - v)) := by
  rw [evalOp_sub, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_ge {dtype a b shape} (h : ComparableDType dtype)
    (bc : Broadcast a b shape) (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.ge h bc x y) s = (do
      let vx ← evalOp x s; let vy ← evalOp y s; some (Tile.cop h.ge bc vx vy)) := by
  simp [evalOp]

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_mul_scalar_nat (x y : Op .nat []) (t : BlockState) (u v : Nat)
    (hx : evalOp x t = some (Tile.scalar u))
    (hy : evalOp y t = some (Tile.scalar v)) :
    evalOp (Op.mul .nat Broadcast.nil x y) t = some (Tile.scalar (u * v)) := by
  rw [evalOp_mul, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_mod_nat {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .nat a) (y : Op .nat b) (t : BlockState)
    (vx : Tile .nat a) (vy : Tile .nat b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.mod IntegralDType.nat bc x y) t
      = some (Tile.bop (IntegralDType.mod IntegralDType.nat) bc vx vy) := by
  simp only [evalOp, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_ptrAdd_ref {a b : TileShape} {out : TileShape}
    (bc : Broadcast a b out)
    (pnm : RegName) (t : BlockState) (pt : Tile .ptr a) (off : Op .nat b)
    (ov : Tile .nat b)
    (hp : t.regs .ptr a pnm = some pt) (ho : evalOp off t = some ov) :
    evalOp (Op.ptrAdd bc (Op.ref .ptr a pnm) off) t
      = some (Tile.ptrAdd bc pt ov) := by
  simp only [evalOp, evalOp_ref, hp, ho]
  rfl

open VeriTile.Triton in
set_option maxRecDepth 20000 in
set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem evalOp_where_of_eval {dtype : TileDType} {sh : TileShape}
    (c : Op .bool sh) (x y : Op dtype sh) (t : BlockState)
    (vc : Tile .bool sh) (vx vy : Tile dtype sh)
    (hc : evalOp c t = some vc) (hx : evalOp x t = some vx)
    (hy : evalOp y t = some vy) :
    evalOp (Op.where c x y) t = some (Tile.select vc vx vy) := by
  rw [evalOp_where, hc, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_expandDim_of_eval {dtype : TileDType} {sh : TileShape}
    (ax : Fin (sh.length + 1)) (x : Op dtype sh) (t : BlockState)
    (v : Tile dtype sh) (hv : evalOp x t = some v) :
    evalOp (Op.expandDim ax x) t = some (Tile.expandDim ax v) := by
  rw [evalOp_expandDim, hv]
  rfl

open VeriTile.Triton in
set_option maxRecDepth 20000 in
set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem stepStmt_ifThen (cond : Op .bool []) (body : List Stmt)
    (t : BlockState) :
    stepStmt (Stmt.ifThen cond body) t
      = (evalOp cond t).bind
          (fun c => if c.data PUnit.unit then stepStmts body t else some t) := by
  unfold stepStmt
  cases evalOp cond t <;> rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_dotInt_of_eval {M K N : Nat} (x : Op .int [M, K])
    (y : Op .int [K, N]) (t : BlockState)
    (vx : Tile .int [M, K]) (vy : Tile .int [K, N])
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.dotInt (batch := []) x y) t = some (Tile.dotInt [] vx vy) := by
  erw [evalOp_dotInt, hx, hy]
  rfl

open VeriTile.Triton in
theorem evalOp_boolNot_constBool (flag : Bool) (t : BlockState) :
    evalOp (Op.boolNot (Op.constBool flag)) t = some (Tile.scalar (!flag)) := by
  simp only [evalOp]
  rfl

open VeriTile.Triton in
theorem evalOp_natToReal {sh : TileShape} (x : Op .nat sh)
    (t : BlockState) (vx : Tile .nat sh) (hx : evalOp x t = some vx) :
    evalOp (Op.natToReal x) t = some (Tile.natToReal vx) := by
  simp only [evalOp, hx]
  rfl

open VeriTile.Triton in
theorem evalOp_remap {dtype : TileDType} {inS outS : TileShape}
    (map : TileIndex outS → TileIndex inS) (x : Op dtype inS) (t : BlockState)
    (vx : Tile dtype inS) (hx : evalOp x t = some vx) :
    evalOp (Op.remap outS map x) t = some (Tile.remap map vx) := by
  simp only [evalOp, hx]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_ptrAdd_base {d : TileDType} {b out : TileShape}
    (bc : Broadcast [] b out) (rg : Region d) (t : BlockState)
    (off : Op .nat b) (ov : Tile .nat b) (ho : evalOp off t = some ov) :
    evalOp (Op.ptrAdd bc (Op.ptrBase rg) off) t
      = some (Tile.ptrAdd bc (Tile.scalar ((Region.cast rg : RegionName), 0)) ov) := by
  simp only [evalOp, ho]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_boolAnd {a b out : TileShape} (bc : Broadcast a b out)
    (x : Op .bool a) (y : Op .bool b) (t : BlockState)
    (vx : Tile .bool a) (vy : Tile .bool b)
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.boolAnd bc x y) t
      = some (Tile.bop (fun u v : Bool => u && v) bc vx vy) := by
  simp only [evalOp, hx, hy]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_intToReal {sh : TileShape} (x : Op .int sh)
    (t : BlockState) (vx : Tile .int sh) (hx : evalOp x t = some vx) :
    evalOp (Op.intToReal x) t = some (Tile.intToReal vx) := by
  simp only [evalOp, hx]
  rfl

open VeriTile.Triton in
theorem evalOp_dot_of_eval {M K N : Nat} (x : Op .real [M, K]) (y : Op .real [K, N])
    (t : BlockState) (vx : Tile .real [M, K]) (vy : Tile .real [K, N])
    (hx : evalOp x t = some vx) (hy : evalOp y t = some vy) :
    evalOp (Op.dot (batch := []) x y) t = some (Tile.dot [] vx vy) := by
  erw [evalOp_dot, hx, hy]
  rfl

open VeriTile.Triton in
theorem evalOp_constBool (flag : Bool) (t : BlockState) :
    evalOp (Op.constBool flag) t = some (Tile.scalar flag) := by
  simp only [evalOp]

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem evalOp_constInt (n : Int) (t : BlockState) :
    evalOp (Op.constInt n) t = some (Tile.scalar n) := by
  simp [evalOp]

end VeriTile.Bench.Lemmas.TritonDSL
