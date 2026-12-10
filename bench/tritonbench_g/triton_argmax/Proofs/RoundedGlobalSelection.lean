import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionStep
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section

theorem int_argmax_lt {n : Nat} (positive : 0<n) (v : Fin n→Int) :
    TileShape.leftmostIntArgMax v<n := by
  rw [TileShape.leftmostIntArgMax,dif_pos positive]
  exact Fin.isLt _

theorem selected_lt {n : Nat} (positive : 0<n) (v : Fin n→Ext) :
    Dim.selected positive v<n := by
  unfold Dim.selected
  split
  · exact int_argmax_lt positive _
  · dsimp only
    generalize h : ((List.finRange n).map (Dim.clean v)).findIdx?
      (fun z=>z.eq (pickFold Ext.maxNum .nan ((List.finRange n).map (Dim.clean v)))) = ans
    cases ans with
    | none=>exact positive
    | some j=>
      obtain ⟨hj,_,_⟩:=List.findIdx?_eq_some_iff_getElem.mp h
      simpa using hj

def FiniteOrPad (x : Ext) : Prop := (∃ a : ℝ,x=.fin a) ∨ x=.negInf
private theorem eq_self (x : Ext) (h : FiniteOrPad x) : x.eq x=Bool.true := by
  rcases h with ⟨a,rfl⟩|rfl <;> simp [Ext.eq]

private theorem max_mem (a b : Ext) : a.maxNum b=a ∨ a.maxNum b=b := by
  cases a <;> cases b <;> simp only [Ext.maxNum,Ext.lt]
  all_goals first | exact Or.inl True.intro | exact Or.inr True.intro | exact Or.inl rfl | exact Or.inr rfl | (split <;> first | exact Or.inl rfl | exact Or.inr rfl)

private theorem max_finite (a b : Ext) (ha : FiniteOrPad a) (hb : FiniteOrPad b)
    (hf : (∃ x,a=.fin x) ∨ (∃ x,b=.fin x)) : ∃ x,a.maxNum b=.fin x := by
  rcases ha with ⟨u,rfl⟩|rfl <;> rcases hb with ⟨v,rfl⟩|rfl
  · by_cases h : u<v
    · exact ⟨v,by simp [Ext.maxNum,Ext.lt,h]⟩
    · exact ⟨u,by simp [Ext.maxNum,Ext.lt,h]⟩
  · exact ⟨u,by simp [Ext.maxNum,Ext.lt]⟩
  · exact ⟨v,by simp [Ext.maxNum,Ext.lt]⟩
  · exfalso
    simpa using hf

private theorem fold_mem (a : Ext) (xs : List Ext) :
    xs.foldl Ext.maxNum a = a ∨ xs.foldl Ext.maxNum a∈xs := by
  induction xs generalizing a with
  | nil=>simp
  | cons b bs ih=>
    rw [List.foldl_cons]
    rcases ih (a.maxNum b) with h|h
    · rcases max_mem a b with e|e
      · exact Or.inl (h.trans e)
      · rw [e] at h
        exact Or.inr (by rw [e,h]; simp)
    · exact Or.inr (List.mem_cons_of_mem _ h)

private theorem fold_finite (a : Ext) (xs : List Ext) (ha : FiniteOrPad a)
    (hxs : ∀ v∈xs,FiniteOrPad v)
    (hf : (∃ x,a=.fin x) ∨ ∃ x : ℝ,.fin x ∈ xs) : ∃ x,xs.foldl Ext.maxNum a=.fin x := by
  induction xs generalizing a with
  | nil=>
    rcases hf with h|⟨x,h⟩
    · exact h
    · simp at h
  | cons b bs ih=>
    have hb:=hxs b (by simp)
    have hmax : FiniteOrPad (a.maxNum b) := by
      rcases max_mem a b with e|e
      · rw [e];exact ha
      · rw [e];exact hb
    have hnext : (∃ x,a.maxNum b=.fin x) ∨ ∃ x : ℝ,.fin x∈bs := by
      rcases hf with h|⟨x,h⟩
      · exact Or.inl (max_finite a b ha hb (Or.inl h))
      · rcases List.mem_cons.mp h with eq|mem
        · exact Or.inl (max_finite a b ha hb (Or.inr ⟨x,eq.symm⟩))
        · exact Or.inr ⟨x,mem⟩
    exact ih _ hmax (fun x hx=>hxs x (by simp [hx])) hnext

theorem selected_finite {n : Nat} (positive : 0<n) (v : Fin n→Ext)
    (all : ∀ i,FiniteOrPad (v i)) (has : ∃ i x,v i=.fin x) :
    ∃ h : Dim.selected positive v<n,∃ x,v ⟨Dim.selected positive v,h⟩=.fin x := by
  have flags : Dim.flag v=(fun _=>0):=by funext i; simp [Dim.flag,eq_self _ (all i)]
  have clean : Dim.clean v=v:=by funext i;simp [Dim.clean,eq_self _ (all i)]
  let xs:=(List.finRange n).map v
  obtain ⟨i,x,hx⟩:=has
  have member : .fin x∈xs := List.mem_map.mpr ⟨i,List.mem_finRange _,hx⟩
  have support : ∀ a∈xs,FiniteOrPad a := by
    intro a ha
    obtain ⟨j,_,rfl⟩:=List.mem_map.mp ha
    exact all j
  obtain ⟨y,hy⟩ : ∃ y,pickFold Ext.maxNum .nan xs=.fin y := by
    cases h : xs with
    | nil=>simp [h] at member
    | cons a rest=>
      rw [h] at member
      have ha : FiniteOrPad a:=support _ (by simp [h])
      have hf : (∃ z,a=.fin z) ∨ ∃ z : ℝ,.fin z∈rest := by
        rcases List.mem_cons.mp member with eq|mem
        · exact Or.inl ⟨x,eq.symm⟩
        · exact Or.inr ⟨x,mem⟩
      exact fold_finite a rest ha (fun z hz=>support z (by simp [h,hz])) hf
  have bestMember : .fin y∈xs := by
    cases h : xs with
    | nil=>simp [pickFold,h] at hy
    | cons a rest=>
      rw [h,pickFold] at hy
      rcases fold_mem a rest with e|e
      · simp [h,←hy, e]
      · simp [h,←hy,e]
  have sel : Dim.selected positive v = (xs.findIdx? (fun z=>z.eq (.fin y))).getD 0 := by
    unfold Dim.selected
    rw [flags,clean]
    simp [Finset.sup'_const,hy,xs]
  have findSome : ∃ idx,xs.findIdx? (fun z=>z.eq (.fin y))=some idx := by
    cases h : xs.findIdx? (fun z=>z.eq (.fin y)) with
    | none=>
      have no:=List.findIdx?_eq_none_iff.mp h (.fin y) bestMember
      simp [Ext.eq] at no
    | some idx=>exact ⟨idx,rfl⟩
  obtain ⟨idx,find⟩:=findSome
  have selIdx : Dim.selected positive v=idx:=by rw [sel,find];rfl
  obtain ⟨bound,hbest,_⟩:=List.findIdx?_eq_some_iff_getElem.mp find
  have hidx : idx<n := by simpa [xs] using bound
  refine ⟨selected_lt positive v,y,?_⟩
  have same : xs[idx]=v ⟨idx,hidx⟩ := by simp [xs]
  rw [same] at hbest
  have hv : v ⟨idx,hidx⟩=.fin y := by
    cases h : v ⟨idx,hidx⟩ <;> simp [h,Ext.eq] at hbest
    all_goals simp_all
  simpa only [selIdx] using hv

#axiomsClean selected_lt
#axiomsClean selected_finite
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
