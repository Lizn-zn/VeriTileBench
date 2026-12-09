import VeriTile.Triton.Semantics.Step

/-! Memory frame facts for register updates and (masked) store sequences. -/
namespace VeriTile.Bench.Lemmas.TritonDSL

open VeriTile.Triton in
set_option maxHeartbeats 5000000 in
set_option linter.unusedSimpArgs false in
set_option linter.unusedVariables false in
theorem readMemAs_real_of_cell {s : BlockState} {region : RegionName}
    {offset : Nat} {x : ℝ}
    (h : s.mem region offset
      = MemCell.of FloatDType.real.toTileDType (FloatDType.real.ofReal x)) :
    s.readMemAs .real region offset = FloatDType.real.ofReal x := by
  simp [BlockState.readMemAs, h, FloatDType.storeValue, FloatDType.ofReal]

open VeriTile.Triton in
set_option maxHeartbeats 5000000 in
set_option linter.unusedSimpArgs false in
set_option linter.unusedVariables false in
theorem foldl_masked_writeMem_preserve_cell {α : Type}
    {region : RegionName} (ofn : α → Nat) (vfn : α → ℝ) (mask : α → Bool)
    (r : RegionName) (oo : Nat) (l : List α) (s : BlockState)
    (hnot : ∀ k ∈ l, mask k → ¬(r = region ∧ oo = ofn k)) :
    (l.foldl (fun acc k =>
        if mask k then acc.writeMem region (ofn k) (vfn k) else acc) s).mem r oo
      = s.mem r oo := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
      rw [List.foldl_cons]
      cases hm : mask hd
      · simp only [hm, Bool.false_eq_true, if_false]
        exact ih _ fun k hk hmk => hnot k (List.mem_cons_of_mem hd hk) hmk
      · simp only [hm, if_true]
        rw [ih _ fun k hk hmk => hnot k (List.mem_cons_of_mem hd hk) hmk,
          BlockState.writeMem_mem]
        exact if_neg (hnot hd List.mem_cons_self (by rw [hm]))

open VeriTile.Triton in
set_option maxRecDepth 20000 in
set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem setReg_mem {dtype : TileDType} {sh : TileShape}
    (s : BlockState) (nm : RegName) (v : Tile dtype sh) :
    (s.setReg nm dtype sh v).mem = s.mem := rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem writeMemTyped_mem_other {dtype : TileDType} (s : BlockState)
    (rg : RegionName) (a : Nat) (v : TileCarrier dtype) (ρ : RegionName) (o : Nat)
    (h : ¬(rg = ρ ∧ a = o)) :
    (s.writeMemTyped dtype rg a v).mem ρ o = s.mem ρ o := by
  cases dtype <;>
    · show (if ρ = rg ∧ o = a then _ else s.mem ρ o) = s.mem ρ o
      rw [if_neg (fun hc => h ⟨hc.1.symm, hc.2.symm⟩)]

open VeriTile.Triton in
set_option maxHeartbeats 5000000 in
set_option linter.unusedSimpArgs false in
theorem foldl_writeMem_preserve_cell {α : Type} {region : RegionName}
    (offsetFn : α → Nat) (valueFn : α → ℝ)
    (r : RegionName) (o : Nat) (l : List α) (s : BlockState)
    (hnot : ∀ k ∈ l, ¬(region = r ∧ offsetFn k = o)) :
    (l.foldl (fun acc k => acc.writeMem region (offsetFn k) (valueFn k))
      s).mem r o = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
      rw [List.foldl_cons,
        ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk)),
        BlockState.writeMem_mem]
      exact if_neg (fun hc =>
        hnot hd List.mem_cons_self ⟨hc.1.symm, hc.2.symm⟩)

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem writeMemTyped_int_mem_self (s : BlockState)
    (rg : RegionName) (a : Nat) (v : Int) :
    (s.writeMemTyped .int rg a v).mem rg a = MemCell.of .int v := by
  show (if rg = rg ∧ a = a then MemCell.of .int v else s.mem rg a)
    = MemCell.of .int v
  rw [if_pos ⟨rfl, rfl⟩]

end VeriTile.Bench.Lemmas.TritonDSL
