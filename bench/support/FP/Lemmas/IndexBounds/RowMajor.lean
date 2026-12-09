import Mathlib.Tactic

/-! Row-major index bounds, ceiling-division coverage and index injectivity over `Nat`. -/
namespace VeriTile.Bench.Lemmas.IndexBounds

theorem adjacent_pair_swap (j : Nat) (o : Bool) :
    (2*j+(if o then 1 else 0))+(((2*j+(if o then 1 else 0))+1)%2)*2-1=
      2*j+(if o then 0 else 1) := by
  cases o <;> simp <;> omega

set_option maxRecDepth 24000 in
theorem row_major3_injective (rows heads dims row row' head head' dim dim' : Nat)
    (hr : row < rows) (hr' : row' < rows) (hh : head < heads) (hh' : head' < heads)
    (hd : dim < dims) (hd' : dim' < dims)
    (eq : row*(heads*dims)+head*dims+dim=row'*(heads*dims)+head'*dims+dim') :
    row=row' ∧ head=head' ∧ dim=dim' := by
  have hD : 0<dims := by omega
  have hH : 0<heads := by omega
  have form : row*(heads*dims)+head*dims+dim=(row*heads+head)*dims+dim := by ring
  have form' : row'*(heads*dims)+head'*dims+dim'=(row'*heads+head')*dims+dim' := by ring
  rw [form,form'] at eq
  have e : row*heads+head=row'*heads+head' := by
    have divided := congrArg (· / dims) eq
    simpa [Nat.add_div,hD,Nat.ne_of_gt hD,Nat.div_eq_of_lt hd,Nat.div_eq_of_lt hd',
      Nat.mod_eq_of_lt hd,Nat.mod_eq_of_lt hd',Nat.not_le.mpr hd,Nat.not_le.mpr hd'] using divided
  have d : dim=dim' := by
    have reduced := congrArg (· % dims) eq
    simpa [Nat.add_mod,Nat.mod_eq_of_lt hd,Nat.mod_eq_of_lt hd'] using reduced
  have he : head=head' := by
    have reduced := congrArg (· % heads) e
    simpa [Nat.add_mod,Nat.mod_eq_of_lt hh,Nat.mod_eq_of_lt hh'] using reduced
  have rr : row=row' := by
    have divided := congrArg (· / heads) e
    simpa [Nat.add_div,hH,Nat.ne_of_gt hH,Nat.div_eq_of_lt hh,Nat.div_eq_of_lt hh',
      Nat.mod_eq_of_lt hh,Nat.mod_eq_of_lt hh',Nat.not_le.mpr hh,Nat.not_le.mpr hh'] using divided
  exact ⟨rr,he,d⟩

theorem adjacent_pair_div_two (j : Nat) (o : Bool) : (2*j+(if o then 1 else 0))/2=j := by
  cases o <;> simp <;> omega

theorem lt_pow63_of_lt_capacity (off extent : Nat) (ho : off < extent)
    (he : extent ≤ 2^63) : off < 2^63 := lt_of_lt_of_le ho he

set_option maxHeartbeats 4000000 in
theorem byte_offset_lt_pow63 (n : Nat) (h : n<2^31) (i : Fin 4) : 4*n+i.val<2^63 := by omega

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
theorem div16_coverage (D : Nat) (d : Fin D) :
    d.val/16<(D+15)/16 ∧ d.val/16*16+d.val%16=d.val := by omega

theorem loop_lane_lt_padded_128 (N start n : Nat) (hs : start<N) (hn : n<128) :
    start+n<N+128 ∧ start+64<N+128 := by omega

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
theorem div8_coverage_128 (d : Fin 128) : d.val/8<16 ∧ d.val/8*8+d.val%8=d.val := by omega

theorem block_lane_lt_padded_128 (N pid r : Nat) (hp : pid<(N+127)/128) (hr : r<128) :
    pid*128+r<N+128 := by omega

set_option maxHeartbeats 5000000 in
theorem lane_lt_sub_step_mul_64_iff (K step lane : Nat) :
    lane<K-step*64 ↔ step*64+lane<K := by omega

open VeriTile in
theorem block_lane_lt_padded_of_pos (N block pid lane : Nat) (hb : 0<block)
    (hp : pid<(N+block-1)/block) (hl : lane<block) : pid*block+lane<N+block := by
  have hprod:=Nat.mul_le_mul_right block (show pid+1≤(N+block-1)/block by omega)
  have hdiv:=Nat.div_mul_le_self (N+block-1) block
  rw [Nat.add_mul,Nat.one_mul] at hprod
  omega

theorem block8_lane_unique (d block lane : Nat) (hl : lane<8) (he : block*8+lane=d) :
    block=d/8 ∧ lane=d%8 := by omega

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
theorem div16_coverage_64 (d : Fin 64) : d.val/16<4 ∧ d.val/16*16+d.val%16=d.val := by omega

theorem div8_owner (D d : Nat) (hd : d<D) :
    d/8 ∈ List.range ((D+7)/8) ∧ d%8<8 ∧ d/8*8+d%8=d := by
  refine ⟨List.mem_range.mpr ?_, Nat.mod_lt _ (by decide), by simpa [Nat.mul_comm] using Nat.div_add_mod d 8⟩
  omega

open VeriTile in
theorem le_ceil_div_mul (N block : Nat) (hb : 0<block) :
    N≤(N+block-1)/block*block := by
  have rem:=Nat.mod_lt (N+block-1) hb
  have eqn:=Nat.div_add_mod (N+block-1) block
  rw [Nat.mul_comm block] at eqn
  omega

theorem eq_ceil_div_mul_of_mod_eq_zero (K B : Nat) (hB : 0<B) (he : K%B=0) :
    K=((K+B-1)/B)*B := by
  have hq := Nat.div_add_mod K B
  have hc := Nat.div_add_mod (K+B-1) B
  have hr := Nat.mod_lt (K+B-1) hB
  rw [Nat.mul_comm B, he] at hq
  have hk : K=K/B*B := by omega
  have hd : (K+B-1)/B=K/B := by
    apply Nat.div_eq_of_lt_le
    · omega
    · rw [Nat.add_mul, Nat.one_mul]
      omega
  rw [hd]
  exact hk

set_option maxHeartbeats 3000000 in
set_option linter.unusedSimpArgs false in
theorem block_lane_lt_padded (n b pid lane : Nat) (hp : pid < (n+b-1)/b) (hi : lane < b) :
    pid*b+lane < n+b := by
  have hdiv := Nat.div_mul_le_self (n+b-1) b
  have hmul := Nat.mul_le_mul_right b (Nat.succ_le_of_lt hp)
  simp only [Nat.succ_mul] at hmul
  omega

set_option maxHeartbeats 1000000 in
theorem row_major_injective {n a b x y : Nat} (hx : x < n) (hy : y < n)
    (he : a * n + x = b * n + y) : a = b ∧ x = y := by
  have hn : 0 < n := Nat.zero_lt_of_lt hx
  have hm := congrArg (· % n) he
  simp [Nat.add_mod, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] at hm
  have hd' : a = b := by nlinarith
  exact ⟨hd', hm⟩

set_option maxHeartbeats 4000000 in
theorem mul_add_div_eq (a b c : Nat) (hb : 0<b) (hc : c<b) : (a*b+c)/b=a := by
  apply Nat.div_eq_of_lt_le <;> nlinarith

set_option maxHeartbeats 2000000 in
theorem row_major_lt {a b n m : Nat} (ha : a < n) (hb : b < m) : a*m+b < n*m := by
  have h := Nat.mul_le_mul_right m (Nat.succ_le_of_lt ha)
  nlinarith

theorem div_lt_ceil_div {x n b : Nat} (hx : x < n) (hb : 0 < b) :
    x / b < (n+b-1)/b := by
  have hm := Nat.mod_lt (n+b-1) hb
  have hd := Nat.mod_add_div (n+b-1) b
  have hs : n+b-1+1 = n+b := by omega
  apply (Nat.div_lt_iff_lt_mul hb).2
  nlinarith

end VeriTile.Bench.Lemmas.IndexBounds
