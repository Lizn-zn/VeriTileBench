import Mathlib.Tactic

/-! Casts between `Nat` and `Int` as they appear in lowered signed index arithmetic. -/
namespace VeriTile.Bench.Lemmas.IntCast

theorem ceil_div_int_eq_nat (n b : Nat) :
    (if (n : Int) + ((b : Int)-1) < 0 then
      -((1-(b : Int)+ -(n : Int))/(b : Int))
    else ((n : Int)+((b : Int)-1))/(b : Int)) = (((n+b-1)/b : Nat) : Int) := by
  by_cases hb : b=0
  · simp [hb]
  · have h : 1≤n+b := by omega
    have nonnegative : ¬ (n : Int)+((b : Int)-1)<0 := by omega
    rw [if_neg nonnegative]
    have numerator : (n : Int)+((b : Int)-1)=((n+b-1 : Nat) : Int) := by omega
    rw [numerator]
    exact (Int.natCast_ediv _ _).symm

set_option maxHeartbeats 300000 in
set_option maxRecDepth 30000 in
set_option linter.unusedSimpArgs false in
theorem mul_add_lt_iff (k b j d : Nat) :
    ((k : Int)*(b : Int)+(j : Int) < (d : Int)) ↔ k*b+j<d := by norm_cast

theorem natCast_mul (a b : Nat) : (a : Int)*(b : Int)=((a*b : Nat) : Int) := by exact_mod_cast rfl

set_option maxHeartbeats 1000000 in
set_option linter.unusedSimpArgs false in
theorem base_lane_start_toNat (base lane start B : Nat) :
    ((base:Int)+((lane:Int)+(start:Int)*(B:Int))).toNat = base+start*B+lane := by
  norm_cast <;> omega

set_option maxRecDepth 16000 in
set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem signed_div_eq_nat (x b : Nat) :
    (if (x : Int)<0 then -(-(x : Int)/(b : Int)) else (x : Int)/(b : Int))=(x/b : Nat) := by
  simp only [not_lt.mpr (Int.natCast_nonneg x),↓reduceIte,Int.natCast_ediv]

set_option maxRecDepth 16000 in
set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem signed_mod_eq_nat (x b : Nat) :
    (x : Int)-(if (x : Int)<0 then -((b : Int)*(-(x : Int)/(b : Int)))
      else (b : Int)*((x : Int)/(b : Int)))=(x%b : Nat) := by
  simp only [not_lt.mpr (Int.natCast_nonneg x),↓reduceIte]
  rw [←Int.emod_def,←Int.natCast_emod]

set_option maxHeartbeats 12000000 in
set_option maxRecDepth 32000 in
set_option linter.unusedSimpArgs false in
theorem sub_natCast_mul_div_eq_mod (x b : Nat) :
    (x : Int)-((b*(x/b) : Nat) : Int)=((x%b : Nat) : Int) := by
  simp only [Int.natCast_mul,Int.natCast_div]
  rw [←Int.emod_def,←Int.natCast_mod]

open VeriTile in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 24000 in
set_option linter.unusedSimpArgs false in
theorem mul128_add_lt_iff (pm lane context : Nat) :
    ((pm : Int)*128+(lane : Int)<(context : Int)) ↔ pm*128+lane<context := by
  omega

theorem natCast_add (a b : Nat) : (a : Int)+(b : Int)=((a+b : Nat) : Int) := by omega

set_option maxHeartbeats 40000000 in
set_option maxRecDepth 64000 in
set_option linter.unusedSimpArgs false in
theorem natCast_mul_ofNat (a b : Nat) :
    (a : Int) * (OfNat.ofNat b : Int) = ((a * b : Nat) : Int) := by rfl

set_option maxHeartbeats 10000000 in
set_option maxRecDepth 32000 in
set_option linter.unusedSimpArgs false in
theorem natCast_div_two (a : Nat) : (a : Int)/2 = ((a/2 : Nat) : Int) :=
  (Int.natCast_ediv a 2).symm

set_option maxRecDepth 16000 in
set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem signed_min_eq_nat (x y : Nat) :
    (if (x : Int)<(y : Int) then (x : Int) else (y : Int))=(min x y : Nat) := by
  split_ifs with h
  · rw [Nat.min_eq_left (by omega)]
  · rw [Nat.min_eq_right (by omega)]

theorem natCast_mul_two (a : Nat) : (a : Int)*2=((a*2 : Nat) : Int) := by omega

theorem natCast_lt_iff (a b : Nat) : (a : Int)<(b : Int) ↔ a<b := by omega

set_option maxHeartbeats 40000000 in
set_option maxRecDepth 64000 in
set_option linter.unusedSimpArgs false in
theorem ofNat_mul_natCast (a b : Nat) :
    (OfNat.ofNat a : Int) * (b : Int) = ((a * b : Nat) : Int) := by rfl

set_option linter.unusedSimpArgs false in
theorem lt_sub_iff (i K used : Nat) :
    (i : Int)<(K : Int)-(used : Int) ↔ i<K-used := by omega

set_option maxHeartbeats 300000 in
set_option maxRecDepth 30000 in
set_option linter.unusedSimpArgs false in
theorem mul_add_add_mul_toNat (k b j d r : Nat) :
    ((k : Int)*(b : Int)+(j : Int)+(d : Int)*(r : Int)).toNat = k*b+j+d*r := by
  simp only [←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast]

set_option maxHeartbeats 3000000 in
set_option maxRecDepth 4000 in
set_option linter.unusedSimpArgs false in
theorem index3_toNat (a b c d e f : Nat) :
    Int.toNat ((a : Int) * (b * c) + d * e + f) = a * (b * c) + d * e + f := by
  simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]

theorem sub_mul_div_eq_mod (a b : Nat) :
    (a : Int) - (b : Int) * ((a : Int) / b) = (a % b : Nat) := by
  rw [← Int.emod_def, Int.natCast_emod]

open VeriTile in
set_option maxRecDepth 30000 in
set_option maxHeartbeats 8000000 in
set_option linter.unusedSimpArgs false in
theorem mul_add_toNat (row block lane : Nat) :
    ((row : Int)*(block : Int)+(lane : Int)).toNat=row*block+lane := by
  rw [←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast]

theorem tdiv_eq_nat_div (a b : Nat) : (a:Int).tdiv (b:Int)=((a/b:Nat):Int) := by
  rw [Int.tdiv_eq_ediv_of_nonneg (Int.natCast_nonneg a)]
  rfl

open VeriTile in
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 24000 in
set_option linter.unusedSimpArgs false in
theorem head_offset_toNat (pid heads batch head row rowStride dim dimStride : Nat) :
    ((pid : Int)/(heads : Int)*(batch : Int) +
      ((pid : Int)-(heads : Int)*((pid : Int)/(heads : Int)))*(head : Int) +
      (row : Int)*(rowStride : Int)+(dim : Int)*(dimStride : Int)).toNat =
      pid/heads*batch+pid%heads*head+row*rowStride+dim*dimStride := by
  rw [←Int.emod_def]
  simp only [←Int.natCast_ediv,←Int.natCast_emod,←Int.natCast_mul,
    ←Int.natCast_add,Int.toNat_natCast]

set_option maxHeartbeats 12000000 in
set_option maxRecDepth 30000 in
set_option linter.unusedSimpArgs false in
theorem ite_lt_eq_min (a b : Nat) : (if a<b then a else b)=min a b := by
  by_cases h : a<b
  · rw [if_pos h,Nat.min_eq_left (Nat.le_of_lt h)]
  · rw [if_neg h,Nat.min_eq_right (by omega)]

set_option maxHeartbeats 40000000 in
set_option maxRecDepth 64000 in
set_option linter.unusedSimpArgs false in
theorem natCast_add_ofNat (a b : Nat) :
    (a : Int) + (OfNat.ofNat b : Int) = ((a + b : Nat) : Int) := by rfl

theorem add_lt_iff (row lane stop : Nat) :
    ((row:Int)+(lane:Int)<(stop:Int)) ↔ row+lane<stop := by omega

set_option maxHeartbeats 1100000 in
set_option maxRecDepth 5000 in
set_option linter.unusedSimpArgs false in
theorem shifted_row_address_toNat (row headStride dimStride head d j : Nat) (start sn : Int)
    (h : 0 ≤ start+sn) :
    j*row+head*headStride+d*dimStride+((start+sn)*row).toNat =
      ((start+sn+j)*row+head*headStride+d*dimStride).toNat := by
  have hn : 0 ≤ (start+sn)*(row : Int) := mul_nonneg h (Int.natCast_nonneg _)
  have hc : (((start+sn)*row).toNat : Int) = (start+sn)*row := by omega
  have he : ((j*row+head*headStride+d*dimStride+((start+sn)*row).toNat : Nat) : Int) =
      (start+sn+j)*row+head*headStride+d*dimStride := by
    simp only [Nat.cast_add,Nat.cast_mul,hc]
    ring
  simpa only [Int.toNat_natCast] using congrArg Int.toNat he

end VeriTile.Bench.Lemmas.IntCast
