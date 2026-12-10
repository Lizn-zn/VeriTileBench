import bench.tritonbench_g.int8_quantization.Proofs.RoundedHalfSigns
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 28000

private theorem near_small (r : Rounding) (x y : ℝ) (h : r.round none (some .fp32) .real x=.fin y)
    (bound : |x| ≤ 128) : |y-x|≤ 1/100 := by
  have hn:=r.near none (some .fp32) .real x y h
  norm_num [slack,roundoff,tiny,format] at hn
  linarith

def GridValue (r : Rounding) (v : Ext) : Prop :=
  ∀ x, v=.fin x → x∈r.grid (some .fp32) .real

theorem apply_grid (r : Rounding) (k : Kind) (v : Ext) :
    GridValue r (r.apply k (some .fp32) .real v) := by
  intro x h
  cases v <;> simp [Rounding.apply] at h
  exact r.into _ _ _ _ _ h

theorem exact_grid (r : Rounding) (v : Ext) (g : GridValue r v) :
    r.apply none (some .fp32) .real v=v := by
  cases v
  · exact r.exactOn _ _ _ (g _ rfl)
  all_goals rfl

theorem normalized_grid (r : Rounding) (plans : Plans) (p : Parameters)
    (positive : 0 < p.width) (s : State Ext) (i : Lane p) :
    GridValue r (normalized (model r plans) (ops r plans) p positive s i) := by
  unfold normalized
  split
  · change GridValue r (r.apply (some .divFull) (some .fp32) .real _)
    exact apply_grid r _ _
  · change GridValue r (r.apply none (some .fp32) .real (.fin 0.0))
    exact apply_grid r _ _

private theorem max_grid (r : Rounding) (a b : Ext) (ga : GridValue r a) (gb : GridValue r b) :
    GridValue r (a.maxNum b) := by
  cases a <;> cases b <;> simp [Ext.maxNum,Ext.lt] <;> try assumption
  split <;> assumption

/-- Actual max then minimum of any reached normalized value, not a
hypothesis on its finiteness or quotient. Rounding max preserves its
finite grid operands. NaN/infinity cases retain the exact primitive semantics. -/
theorem clip_small (r : Rounding) (plans : Plans) (p : Parameters)
    (positive : 0 < p.width) (s : State Ext) (i : Lane p) :
    ∃ x,clipped (model r plans) (ops r plans) p positive s i=.fin x ∧ |x|≤ 127+1/100 := by
  obtain ⟨h,hh⟩:=literal_finite r 127 (by norm_num [safeMax,format])
  have hnear:=near_small r 127 h hh (by norm_num)
  have hp : 0 < h := by
    have := (abs_le.mp hnear).1; linarith
  have lower : r.round none (some .fp32) .real (-127) = .fin (-h) := by rw [r.odd,hh];rfl
  let z := normalized (model r plans) (ops r plans) p positive s i
  have gz : GridValue r z := normalized_grid r plans p positive s i
  have gl : GridValue r (.fin (-h)) := by
    intro x hx
    cases hx
    exact r.into _ _ _ _ _ lower
  have mx := exact_grid r (z.maxNum (.fin (-h))) (max_grid r z _ gz gl)
  unfold clipped
  dsimp only
  change ∃ x,(r.apply none (some .fp32) .real (z.maxNum (r.round none (some .fp32) .real (-127.0)))).minNum
    (r.round none (some .fp32) .real 127.0)=.fin x ∧ |x|≤ 127+1/100
  norm_num only [show (127.0:ℝ)=127 by norm_num]
  rw [lower,hh,mx]
  have hb : h≤ (12701:ℝ)/100 := by linarith [(abs_le.mp hnear).2]
  cases z with
  | nan => exact ⟨-h,by simp [Ext.maxNum,Ext.minNum,Ext.lt,show ¬h < -h by linarith],by simpa [abs_of_pos hp,abs_neg] using hb⟩
  | negInf => exact ⟨-h,by simp [Ext.maxNum,Ext.minNum,Ext.lt,show ¬h < -h by linarith],by simpa [abs_of_pos hp,abs_neg] using hb⟩
  | posInf => exact ⟨h,by simp [Ext.maxNum,Ext.minNum,Ext.lt],by simpa [abs_of_pos hp] using hb⟩
  | fin z =>
    by_cases hl : z < -h
    · refine ⟨-h,?_,by simpa [abs_neg,abs_of_pos hp] using hb⟩
      simp [Ext.maxNum,Ext.minNum,Ext.lt,hl,show ¬h < -h by linarith]
    · by_cases hhi : h < z
      · exact ⟨h,by simp [Ext.maxNum,Ext.minNum,Ext.lt,hl,hhi],by simpa [abs_of_pos hp] using hb⟩
      · refine ⟨z,by simp [Ext.maxNum,Ext.minNum,Ext.lt,hl,hhi],abs_le.mpr ⟨?_,?_⟩⟩
        · linarith
        · linarith

theorem biased_small (r : Rounding) (admitted : AdmitsTable r) (plans : Plans) (p : Parameters)
    (positive : 0 < p.width) (s : State Ext) (i : Lane p) :
    ∃ z,biased (model r plans) (ops r plans) p positive s i=.fin z ∧ |z|< 128 := by
  obtain ⟨x,hx,hsmall⟩:=clip_small r plans p positive s i
  obtain ⟨a,ha⟩:=literal_finite r 0.5 (by norm_num [safeMax,format])
  have anear:=near_small r 0.5 a ha (by norm_num)
  have abound : |a|≤ 0.5+1/100 := by
    apply abs_le.mpr
    have h:=abs_le.mp anear
    constructor <;> linarith
  have negA : r.round none (some .fp32) .real (-0.5)=.fin (-a) := by rw [r.odd,ha];rfl
  have signs:=half_signs r admitted plans
  unfold biased
  dsimp only
  rw [hx]
  split
  · rw [signs.1]
    change ∃ z,r.apply none (some .fp32) .real ((Ext.fin x).add (r.round none (some .fp32) .real 0.5))=.fin z ∧ |z|< 128
    rw [ha]
    have hb : |x+a|≤ 128-1/4 := (abs_add_le x a).trans (by linarith)
    obtain ⟨y,hy⟩:=literal_finite r (x+a) (by norm_num [safeMax,format];linarith)
    have hn:=near_small r (x+a) y hy (by linarith)
    refine ⟨y,hy,?_⟩
    have hh := abs_add_le (y-(x+a)) (x+a)
    simpa only [sub_add_cancel] using (lt_of_le_of_lt hh (by linarith))
  · rw [signs.2]
    change ∃ z,r.apply none (some .fp32) .real ((Ext.fin x).add (r.round none (some .fp32) .real (-0.5)))=.fin z ∧ |z|< 128
    rw [negA]
    have hb : |x+ -a|≤ 128-1/4 := (abs_add_le x (-a)).trans (by rw [abs_neg];linarith)
    obtain ⟨y,hy⟩:=literal_finite r (x+ -a) (by norm_num [safeMax,format];linarith)
    have hn:=near_small r (x+ -a) y hy (by linarith)
    refine ⟨y,hy,?_⟩
    have hh := abs_add_le (y-(x+ -a)) (x+ -a)
    simpa only [sub_add_cancel] using (lt_of_le_of_lt hh (by linarith))

theorem trunc8_defined (r : Rounding) (plans : Plans) (x : ℝ) (bound : |x|< 128) :
    ∃ z, ((model r plans).floatToInt (some .fp32) .real 8).getD (fun _=>none) (.fin x)=some z := by
  have lower : -128<x := (abs_lt.mp bound).1
  have upper : x< 128 := (abs_lt.mp bound).2
  change ∃ z,(if -(2:ℤ)^(8-1) ≤ (if 0 ≤ x then ⌊x⌋ else ⌈x⌉) ∧
    (if 0 ≤ x then ⌊x⌋ else ⌈x⌉)<(2:ℤ)^(8-1) then some (if 0 ≤ x then ⌊x⌋ else ⌈x⌉) else none)=some z
  by_cases hx : 0 ≤ x
  · have lo : 0 ≤ ⌊x⌋ := Int.floor_nonneg.mpr hx
    have hi : ⌊x⌋ < 128 := Int.floor_lt.mpr (by exact_mod_cast upper)
    refine ⟨⌊x⌋,?_⟩
    simp only [hx,if_true]
    have lo' : -128 ≤ ⌊x⌋ := by omega
    norm_num only [show (2:ℤ)^(8-1)=128 by decide]
    rw [if_pos ⟨lo',hi⟩]
  · have lo : -128 ≤ ⌈x⌉ := Int.le_ceil_iff.mpr (by norm_num; linarith)
    have hi : ⌈x⌉ ≤ 0 := Int.ceil_le.mpr (by exact_mod_cast (le_of_not_ge hx))
    refine ⟨⌈x⌉,?_⟩
    simp only [hx,if_false]
    have hi' : ⌈x⌉ < 128 := by omega
    norm_num only [show (2:ℤ)^(8-1)=128 by decide]
    rw [if_pos ⟨lo,hi'⟩]

#axiomsClean clip_small
#axiomsClean biased_small
#axiomsClean trunc8_defined
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
