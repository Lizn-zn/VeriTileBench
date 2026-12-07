import VeriTile.Triton.Semantics.Step

/-! Register-level steps of the online-softmax attention update (`qk`, `m_i`, `m_ij`, `l_i`, `l_ij`, `p`, `alpha`, `acc`). -/
namespace VeriTile.Bench.Lemmas.OnlineSoftmax

open VeriTile.Triton Math in
open scoped BigOperators in
set_option maxHeartbeats 1000000 in
set_option maxRecDepth 5000 in
theorem reduceMaxDrop_row {M N : Nat} (hN : 0 < N) (qk : Tile .real [M, N])
    (rmaxT : Tile .real [M]) (hrm : Tile.reduceMaxDrop (⟨1, by simp⟩ : Fin [M,N].length) qk = some rmaxT)
    (r : Fin M) (g : Fin N → WithBot ℝ) (hqk : ∀ jL : Fin N, qk.data (r, jL, PUnit.unit) = g jL) :
    rmaxT.data (r, PUnit.unit) = Finset.univ.sup g := by
  unfold Tile.reduceMaxDrop at hrm
  rw [dif_pos (show 0 < TileShape.axisDim [M,N] (⟨1, by simp⟩ : Fin [M,N].length) from hN)] at hrm
  rw [← Option.some.inj hrm]
  simp only [Finset.sup'_eq_sup]
  exact Finset.sup_congr rfl (fun jL _ => hqk jL)

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem acc_update_eval {BM BN D : Nat} (s : BlockState) (acc1tile : Tile .real [BM,D])
    (ptile : Tile .real [BM,BN]) (vtile : Tile .real [BN,D])
    (hp : s.regs .real [BM,BN] "p" = some ptile)
    (hv : s.regs .real [BN,D] "v" = some vtile)
    (hacc : s.regs .real [BM,D] "acc" = some acc1tile) :
    evalOp (Op.dotAcc .real .real .real (batch := [])
      (.ref .real [BM,BN] "p") (.ref .real [BN,D] "v") (.ref .real [BM,D] "acc")) s =
    some (Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame
      (Tile.dot [] ptile vtile) acc1tile) := by
  simp only [evalOp.eq_def, FloatDType.toTileDType, List.nil_append, hp, hv, hacc, Option.bind_eq_bind, Option.bind_some]
  rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem m_ij_eval {BM BN : Nat} (s : BlockState) (mtile rmaxT : Tile .real [BM])
    (qkfull : Tile .real [BM, BN])
    (hmi : s.regs .real [BM] "m_i" = some mtile)
    (hqk : s.regs .real [BM, BN] "qk" = some qkfull)
    (hrm : Tile.reduceMaxDrop (⟨1, by simp⟩ : Fin [BM, BN].length) qkfull = some rmaxT) :
    evalOp (Op.where
        (Op.gt .real Broadcast.nil.consSame (Op.ref .real [BM] "m_i")
          (Op.reduceMax ⟨1, by simp⟩ Bool.false (Op.ref .real [BM, BN] "qk")))
        (Op.ref .real [BM] "m_i")
        (Op.reduceMax ⟨1, by simp⟩ Bool.false (Op.ref .real [BM, BN] "qk"))) s
      = some (Tile.select (Tile.cop ComparableDType.real.gt Broadcast.nil.consSame mtile rmaxT) mtile rmaxT) := by
  have hrmaxN : evalOp (Op.reduceMax ⟨1, by simp⟩ Bool.false (Op.ref .real [BM, BN] "qk")) s = some rmaxT := by
    rw [evalOp_reduceMax]; simp only [evalOp_ref, hqk]; exact hrm
  have hrmax : @evalOp TileDType.real [BM]
      (Op.reduceMax ⟨1, by simp⟩ Bool.false (Op.ref .real [BM, BN] "qk")) s = some rmaxT := hrmaxN
  rw [evalOp_where]
  simp only [evalOp_gt, evalOp_ref, hmi, hrmax, Option.bind_eq_bind, Option.bind_some]

open VeriTile.Triton Math in
open scoped BigOperators in
set_option maxHeartbeats 1000000 in
set_option maxRecDepth 5000 in
theorem l_ij_eval {BM BN : Nat} (s : BlockState) (ptile : Tile .real [BM, BN])
    (hp : s.regs .real [BM, BN] "p" = some ptile) :
    evalOp (Op.reduceSum (⟨1, by simp⟩ : Fin [BM, BN].length) Bool.false (Op.ref .real [BM, BN] "p")) s
      = some (Tile.reduceSumDrop (⟨1, by simp⟩ : Fin [BM, BN].length) ptile) := by
  rw [evalOp_reduceSum]; simp only [evalOp_ref, hp, Option.bind_some]; rfl

open VeriTile.Triton Math in
open scoped BigOperators in
set_option maxHeartbeats 1000000 in
set_option maxRecDepth 5000 in
theorem qk_sub_m_ij_cell {BM BN : Nat} (qkT : Tile .real [BM, BN]) (mijT : Tile .real [BM])
    (i : Fin BM) (jL : Fin BN) (sc mij : ℝ)
    (hqk : qkT.data (i, jL, PUnit.unit) = some sc)
    (hmij : mijT.data (i, PUnit.unit) = some mij) :
    (Tile.bop NumericDType.real.sub Broadcast.nil.consR.consSame qkT
        (Tile.expandDim ⟨1, by simp⟩ mijT)).data (i, jL, PUnit.unit)
      = some (sc - mij) := by
  simp only [Tile.bop_data, Broadcast.leftIndex, Broadcast.rightIndex, Tile.expandDim_data,
    TileShape.dropInsertedIndex, TileShape.insertAxisIndex, hqk, hmij,
    NumericDType.sub, WithBot.realSub, Option.map₂, Option.bind, Option.map]

open VeriTile.Triton Math in
open scoped BigOperators in
set_option maxHeartbeats 1000000 in
set_option maxRecDepth 5000 in
theorem select_gt_max_cell {M : Nat} (m_i rmaxT : Tile .real [M]) (r : Fin M)
    (a b : WithBot ℝ) (hmi : m_i.data (r, PUnit.unit) = a) (hrm : rmaxT.data (r, PUnit.unit) = b) :
    (Tile.select (Tile.cop ComparableDType.real.gt Broadcast.nil.consSame m_i rmaxT) m_i rmaxT).data
        (r, PUnit.unit) = max a b := by
  rw [Tile.select_data, Tile.cop_data]
  simp only [Broadcast.leftIndex, Broadcast.rightIndex, ComparableDType.gt, hmi, hrm]
  by_cases h : a ≤ b
  · rw [if_neg (by simp [not_lt.mpr h]), max_eq_right h]
  · rw [if_pos (by simpa using not_le.mp h), max_eq_left (le_of_lt (not_le.mp h))]

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem l_i_update_eval {BM : Nat} (s : BlockState) (li alpha lij : Tile .real [BM])
    (hli : s.regs .real [BM] "l_i" = some li) (ha : s.regs .real [BM] "alpha" = some alpha)
    (hlij : s.regs .real [BM] "l_ij" = some lij) :
    evalOp (Op.add .real Broadcast.nil.consSame
        (Op.mul .real Broadcast.nil.consSame (Op.ref .real [BM] "l_i") (Op.ref .real [BM] "alpha"))
        (Op.ref .real [BM] "l_ij")) s
      = some (Tile.bop NumericDType.real.add Broadcast.nil.consSame
          (Tile.bop NumericDType.real.mul Broadcast.nil.consSame li alpha) lij) := by
  rw [evalOp_add]; simp [evalOp_mul, hli, ha, hlij]

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem alpha_eval {BM : Nat} (s : BlockState) (mi mij : Tile .real [BM])
    (hmi : s.regs .real [BM] "m_i" = some mi) (hmij : s.regs .real [BM] "m_ij" = some mij) :
    evalOp (Op.exp2 (Op.sub .real Broadcast.nil.consSame (Op.ref .real [BM] "m_i") (Op.ref .real [BM] "m_ij"))) s
      = some (Tile.uop WithBot.realExp2 (Tile.bop NumericDType.real.sub Broadcast.nil.consSame mi mij)) := by
  rw [evalOp]; simp [evalOp_sub, hmi, hmij]

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem qk_dot_eval {BM BN D : Nat} (s : BlockState) (qtile : Tile .real [BM, D]) (ktile : Tile .real [D, BN])
    (hq : s.regs .real [BM, D] "q" = some qtile) (hk : s.regs .real [D, BN] "k" = some ktile) :
    evalOp (Op.dot (batch := []) (Op.ref .real [BM, D] "q") (Op.ref .real [D, BN] "k")) s
      = some (Tile.dot [] qtile ktile) := by
  rw [evalOp_dot]; simp [hq, hk]

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem p_exp2_eval {BM BN : Nat} (s : BlockState) (qk2tile : Tile .real [BM, BN])
    (hqk : s.regs .real [BM, BN] "qk" = some qk2tile) :
    evalOp (Op.exp2 (Op.ref .real [BM, BN] "qk")) s = some (Tile.uop WithBot.realExp2 qk2tile) := by
  rw [evalOp]; simp [hqk]

open VeriTile.Triton Math in
open scoped BigOperators in
set_option maxHeartbeats 1000000 in
set_option maxRecDepth 5000 in
theorem realExp2_eq_some_unbotD (z : WithBot ℝ) :
    WithBot.realExp2 z = some ((WithBot.realExp2 z).unbotD 0) := by
  cases z <;> rfl

end VeriTile.Bench.Lemmas.OnlineSoftmax
