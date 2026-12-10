import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalPrecast
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def rounded (r : Rounding) (x : ℝ) := r.round none (some .fp32) .real x

def clamp (r : Rounding) (lo hi : ℝ) (v : Ext) : Ext :=
  (r.apply none (some .fp32) .real (v.maxNum (rounded r lo))).minNum (rounded r hi)

theorem safe_real (x : ℝ) (h : |x|≤(2:ℝ)^65) : |x| ≤ safeMax (some .fp32) .real := by
  norm_num [safeMax,format] at *
  linarith

theorem rounded_finite (r : Rounding) (x : ℝ) (h : |x|≤(2:ℝ)^65) : ∃ z,rounded r x=.fin z :=
  r.finite _ _ _ _ (safe_real x h)

theorem near32 (r : Rounding) (x y : ℝ) (h : rounded r x=.fin y) :
    |y-x|≤|x|/16777216+1/2^150 := by
  have hn:=r.near none (some .fp32) .real x y h
  norm_num [slack,roundoff,tiny,format] at hn ⊢
  linarith

theorem load_small (r : Rounding) (plans : Plans) (x : ℝ) (h : |x|≤32768) :
    ∃ y,(GModel r plans).fp32Load (.fin x)=.fin y ∧ |y|≤32769 := by
  obtain ⟨y,hy⟩:=r.finite none (some .fp32) .fp32 x (by norm_num [safeMax,format];linarith)
  refine ⟨y,hy,?_⟩
  have hn:=r.near none (some .fp32) .fp32 x y hy
  norm_num [slack,roundoff,tiny,format] at hn
  have he:=abs_add_le (y-x) x
  rw [sub_add_cancel] at he
  linarith

/-- Exact lower and upper literal channels and max rounding. No assumption
that tagged load storage and rounded compute slots have the same grid. -/
theorem clamp_bounds (r : Rounding) (x lo hi l u : ℝ)
    (hlo : rounded r lo=.fin l) (hhi : rounded r hi=.fin u) (bounds : lo≤hi)
    (hx : |x|≤32769) (hl : |l|≤(2:ℝ)^65) :
    ∃ z,clamp r lo hi (.fin x)=.fin z ∧ l≤z ∧ z≤u ∧
      (l≤0 → u≥0 → |z|≤32770) := by
  have lu : l≤u:=r.mono _ _ _ _ _ _ bounds hlo hhi
  have exactL : rounded r l=.fin l:=r.exactOn _ _ _ (r.into _ _ _ _ _ hlo)
  unfold clamp
  rw [hlo,hhi]
  by_cases h : x<l
  · have e : r.round none (some .fp32) .real l=.fin l := exactL
    simp [Ext.maxNum,Ext.lt,h,Rounding.apply,e,Ext.minNum,not_lt_of_ge lu]
    refine ⟨lu,?_⟩
    intro hn hp
    have hxl : -32769 ≤ x := (abs_le.mp hx).1
    rw [abs_of_nonpos hn]
    linarith
  · have bl : l≤x:=le_of_not_gt h
    obtain ⟨y,hy⟩:=rounded_finite r x (by norm_num;linarith)
    have ly : l≤y := r.mono _ _ _ _ _ _ bl exactL hy
    have hn:=near32 r x y hy
    have smallY : |y|≤32770 := by
      have he:=abs_add_le (y-x) x
      rw [sub_add_cancel] at he
      linarith
    have actual : (r.apply none (some .fp32) .real ((Ext.fin x).maxNum (.fin l))).minNum (.fin u)=
        (Ext.fin y).minNum (.fin u) := by
      simp [Ext.maxNum,Ext.lt,h,Rounding.apply,show r.round none (some .fp32) .real x=.fin y from hy]
    rw [actual]
    by_cases hmin : u<y
    · refine ⟨u,by simp [Ext.minNum,Ext.lt,hmin],lu,le_rfl,?_⟩
      intro hl0 hu0
      rw [abs_of_nonneg hu0]
      linarith [(abs_le.mp smallY).2]
    · exact ⟨y,by simp [Ext.minNum,Ext.lt,hmin],ly,le_of_not_gt hmin,fun _ _=>smallY⟩

#axiomsClean load_small
#axiomsClean clamp_bounds
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
