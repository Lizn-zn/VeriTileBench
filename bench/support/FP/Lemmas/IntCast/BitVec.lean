import Mathlib.Tactic

/-! Signed and unsigned readings of 32- and 64-bit machine words. -/
namespace VeriTile.Bench.Lemmas.IntCast

set_option maxHeartbeats 3000000 in
theorem ofNat64_toInt_of_lt_pow63 (n : Nat) (bound : n<2^63) : (BitVec.ofNat 64 n).toInt=(n : Int) :=
  BitVec.toInt_ofInt_eq_self (w:=64) (n:=(n : Int)) (by decide) (by omega) (by norm_num;omega)

open VeriTile in
set_option maxHeartbeats 4000000 in
theorem ofInt32_toInt_natCast (n : Nat) (h : n<2147483648) :
    (BitVec.ofInt 32 (n : Int)).toInt=(n : Int) := by
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> norm_num <;> omega

open VeriTile in
set_option maxHeartbeats 4000000 in
theorem ofInt64_toInt_natCast (n : Nat) (h : n<9223372036854775808) :
    (BitVec.ofInt 64 (n : Int)).toInt=(n : Int) := by
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> norm_num <;> omega

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 24000 in
set_option linter.unusedSimpArgs false in
theorem ofNat32_toInt_of_lt_pow31 (n : Nat) (bound : n<2^31) : (BitVec.ofNat 32 n).toInt=(n : Int) := by
  exact BitVec.toInt_ofInt_eq_self (w:=32) (n:=(n : Int))
    (by decide) (by omega) (by norm_num; omega)

theorem ofNat64_toInt_of_lt_pow31 (n : Nat) (bound : n<2^31) : (BitVec.ofNat 64 n).toInt=(n : Int) := by
  have word : (BitVec.ofNat 64 n).toNat=n := by
    simp only [BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (by omega)
  rw [BitVec.toInt_eq_toNat_of_lt,word]
  rw [word]
  norm_num
  omega

set_option maxHeartbeats 4000000 in
theorem append_toNat (a : BitVec m) (b : BitVec n) : (a++b).toNat=a.toNat*2^n+b.toNat := by
  rw [BitVec.toNat_append,←Nat.shiftLeft_add_eq_or_of_lt b.isLt,Nat.shiftLeft_eq]

theorem toInt64_eq_toNat_of_lt_pow31 (w : BitVec 64) (h : w.toNat<2^31) : w.toInt=(w.toNat : Int) :=
  BitVec.toInt_eq_toNat_of_lt (by omega)

theorem pointer_word_toNat (base offset : Nat) (bound : base+4*offset<2^64) :
    (BitVec.ofNat 64 base+BitVec.ofNat 64 offset*BitVec.ofNat 64 4).toNat=base+4*offset := by
  rw [←BitVec.ofNat_mul,←BitVec.ofNat_add]
  simp only [BitVec.toNat_ofNat,Nat.mul_comm offset 4]
  exact Nat.mod_eq_of_lt bound

theorem toInt32_eq_toNat_of_lt_pow31 (w : BitVec 32) (h : w.toNat<2^31) : w.toInt=(w.toNat : Int) :=
  BitVec.toInt_eq_toNat_of_lt (by omega)

theorem ofNat64_toInt_of_lt_int64Max (n : Nat) (hn : n<9223372036854775808) :
    (BitVec.ofNat 64 n).toInt=n := by
  have hn' : (BitVec.ofNat 64 n).toNat=n := by
    simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  rw [BitVec.toInt_eq_toNat_of_lt, hn']
  rw [hn']; norm_num; omega

set_option maxHeartbeats 4000000 in
theorem mul_65536_32768_toInt32_wraps :
    ((BitVec.ofNat 32 65536)*(BitVec.ofNat 32 32768)).toInt= -2147483648 := by decide

set_option maxHeartbeats 4000000 in
theorem and15_eq_mod16 (n : Nat) : n &&& 15=n%16 := by
  simpa using Nat.and_two_pow_sub_one_eq_mod n 4

set_option maxHeartbeats 4000000 in
theorem mul_65536_32768_toInt64 :
    ((BitVec.ofNat 64 65536)*(BitVec.ofNat 64 32768)).toInt=2147483648 := by decide

set_option maxHeartbeats 4000000 in
theorem and15_toInt_bounds (word : BitVec 32) :
    0 ≤ (word &&& (15 : BitVec 32)).toInt ∧ (word &&& (15 : BitVec 32)).toInt ≤ 15 := by
  have hn : (word &&& (15 : BitVec 32)).toNat ≤ 15 := by
    simpa only [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.reduceMod] using
      (Nat.and_le_right (n := word.toNat) (m := 15))
  rw [BitVec.toInt_eq_toNat_of_lt (by omega)]
  omega

open VeriTile in
theorem ofNat64_one_toInt : (BitVec.ofNat 64 1).toInt=(1 : Int) := by decide

end VeriTile.Bench.Lemmas.IntCast
