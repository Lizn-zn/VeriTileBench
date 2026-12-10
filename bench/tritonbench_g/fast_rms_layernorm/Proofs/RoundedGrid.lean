import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedGridCompare
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 30000

private theorem len_bound {n m : Nat} (inside : ∀ i : Fin n, i.val < m) : n ≤ m := by
  by_contra outside
  have h:=inside ⟨m,by omega⟩
  change m < m at h
  omega

private theorem capacity (h : Call) (backward : Bool) (vals : (IO.FP.io h backward).Inputs)
    (bounds : RegionName→Nat) (bounded : (IO.FP.io h backward).InBounds bounds vals) :
    IOBounds.Capacity h backward bounds := by
  refine ⟨len_bound ?_,len_bound ?_,len_bound ?_,len_bound ?_,?_⟩
  · intro i
    exact bounded.2.1 (0:Fin 5) (i,()) (Or.inl (by show 0 < 2; decide))
  · intro i
    exact bounded.2.1 (1:Fin 5) (i,()) (Or.inl (by show 1 < 2; decide))
  · intro i
    cases backward
    · exact bounded.2.2.1 (1:Fin 2) (i,()) trivial
    · exact bounded.2.1 (2:Fin 5) (i,()) (Or.inr ⟨rfl,Or.inl (by show 2 < 4; decide)⟩)
  · intro i
    cases backward <;> exact bounded.2.2.1 (0:Fin 2) (i,()) trivial
  · intro enabled
    subst backward
    exact len_bound (fun i=>bounded.2.2.1 (1:Fin 2) (i,()) trivial)

private theorem forward_frame (h : Call) (vals : (IO.FP.io h Bool.false).Inputs) (s t : State Ext)
    (frame : ∀ addr,(∀ row,¬RuntimeForward.Grid.writes h row addr)→heap t addr=heap s addr) :
    (IO.FP.io h Bool.false).Frame vals s t := by
  intro r off outside
  apply frame (r,off)
  intro row hw
  rcases hw with ⟨j,eq⟩|eq
  · have hr : r="y":=congrArg Prod.fst eq
    have ho : off=row.val*h.cols+j.val:=congrArg Prod.snd eq
    let i : Fin h.cells:=⟨_,Native.offset_bound h _ _ row.isLt j.isLt⟩
    have miss:=outside.1 (0:Fin 2) (i,()) trivial
    exact miss.elim (fun ne=>ne hr) (fun ne=>ne ho)
  · have hr : r="r":=congrArg Prod.fst eq
    have ho : off=row.val:=congrArg Prod.snd eq
    have miss:=outside.1 (1:Fin 2) (row,()) trivial
    exact miss.elim (fun ne=>ne hr) (fun ne=>ne ho)

private theorem backward_frame (h : Call) (vals : (IO.FP.io h Bool.true).Inputs) (s mid t : State Ext)
    (fw : ∀ addr,(∀ row,¬FPGridWeight.writes h row addr)→heap mid addr=heap s addr)
    (fi : ∀ addr,(∀ row,¬FPGridBackward.writes h row addr)→heap t addr=heap mid addr) :
    (IO.FP.io h Bool.true).Frame vals s t := by
  intro r off outside
  have hi : ∀ row,¬FPGridBackward.writes h row (r,off) := by
    rintro row ⟨j,eq⟩
    have hr : r="dx":=congrArg Prod.fst eq
    have ho : off=row.val*h.cols+j.val:=congrArg Prod.snd eq
    let i : Fin h.cells:=⟨_,Native.offset_bound h _ _ row.isLt j.isLt⟩
    have miss:=outside.1 (0:Fin 2) (i,()) trivial
    exact miss.elim (fun ne=>ne hr) (fun ne=>ne ho)
  have hw : ∀ row,¬FPGridWeight.writes h row (r,off) := by
    rintro row ⟨j,eq⟩
    have hr : r="dw":=congrArg Prod.fst eq
    have ho : off=Geometry.column row.val j.val:=congrArg Prod.snd eq
    let i : Fin h.cols:=⟨_,j.property⟩
    have miss:=outside.1 (1:Fin 2) (i,()) trivial
    exact miss.elim (fun ne=>ne hr) (fun ne=>ne ho)
  exact (fi (r,off) hi).trans (fw (r,off) hw)

private theorem run_serial (r : Rounding) (plans : Plans) (k : ComputeKernel) (count : Nat)
    (args : List (RegisterBinding Ext)) (ids : List (Fin count)) :
    runs (ids.map (fun i=>(k,prg count args i))) r plans = ids.map (inv (model r plans) k count args) := by
  simp [runs_eq_runsOn,runsOn,List.map_map,Function.comp_def,inv]

private theorem same_cell {h : Call} {backward : Bool} (vals : (IO.FP.io h backward).Inputs) (a b : State Ext)
    (eq : heap a=heap b) : ∀ o j, (IO.FP.io h backward).outputMask o vals j →
      outputCell (IO.FP.io h backward) vals o j a=outputCell (IO.FP.io h backward) vals o j b := by
  intro o j _
  unfold outputCell
  exact congrArg (mapCell ((IO.FP.io h backward).observe o j)) (congrFun eq ((IO.FP.io h backward).outputs[o].buf, (IO.FP.io h backward).write o vals j))

theorem complete (h : Call) (backward : Bool) (eps : Ext) (R : Rules) :
    original h backward eps ≡[R] candidate h backward eps := by
  apply RoundedKernelPair.of_equivalent R (p:=original h backward eps) (q:=candidate h backward eps) rfl
  intro r ok plans vals adm std bounds inb s cells xs hx ys hy
  let M:=model r plans
  cases backward
  · have cap:=capacity h Bool.false vals bounds inb
    obtain ⟨as,ap,ae⟩:=serial (Kernels.forwardRuntime h) h.rows (epsBinding eps) xs hx
    obtain ⟨bs,bp,be⟩:=serial (Kernels.forwardRuntimeIndexCommuted h) h.rows (epsBinding eps) ys hy
    rw [ae,be,run_serial,run_serial]
    obtain ⟨a,ar,ao,af⟩:=forward_phase r plans h eps as ap s
    obtain ⟨b,br,bo,bf⟩:=forward_phase r plans h eps bs bp s
    have peer:=source_same M h Bool.false bs (epsBinding eps) s
    exact ⟨map_safe as _ bounds (row_safe r plans h eps bounds cap) s,
      (peer.2 bounds).mp (map_safe bs _ bounds (row_safe r plans h eps bounds cap) s),
      a,b,ar,peer.1.symm.trans br,same_cell vals a b (forward_equal r plans h eps s a b ao bo af bf),
      forward_frame h vals s a af,forward_frame h vals s b bf⟩
  · by_cases empty : h.rows=0
    · have ex : xs=[] := (serialization_nil_iff _).mp (by simpa [original,launches,empty] using hx)
      have ey : ys=[] := (serialization_nil_iff _).mp (by simpa [candidate,launches,empty] using hy)
      subst xs
      subst ys
      exact ⟨trivial,trivial,s,s,rfl,rfl,fun _ _ _=>rfl,fun _ _ _=>rfl,fun _ _ _=>rfl⟩
    · have cap:=capacity h Bool.true vals bounds inb
      have hx' : Serialization [rows (Kernels.weightBackward h 256) (Geometry.featureCount h),rows (Kernels.backward h) h.rows] xs := by
        simpa [original,launches,empty] using hx
      have hy' : Serialization [rows (Kernels.weightBackward h 256) (Geometry.featureCount h),rows (Kernels.backwardIndexCommuted h) h.rows] ys := by
        simpa [candidate,launches,empty] using hy
      obtain ⟨aws,ais,awp,aip,ae⟩:=serial_backward (Kernels.backward h) (Kernels.weightBackward h 256) h xs hx'
      obtain ⟨bws,bis,bwp,bip,be⟩:=serial_backward (Kernels.backwardIndexCommuted h) (Kernels.weightBackward h 256) h ys hy'
      rw [ae,be,runs_append,runs_append]
      simp only [run_serial,runSchedule_append,scheduleSafe_append]
      obtain ⟨am,amr,amo,amf⟩:=weight_phase r plans h aws awp s
      obtain ⟨bm,bmr,bmo,bmf⟩:=weight_phase r plans h bws bwp s
      obtain ⟨a,ar,ao,af⟩:=input_phase r plans h ais aip am
      obtain ⟨b,br,bo,bf⟩:=input_phase r plans h bis bip bm
      have eqm:=weight_equal r plans h s am bm amo bmo amf bmf
      have eq:=input_equal r plans h am bm a b eqm ao bo af bf
      have peer:=source_same M h Bool.true bis [] bm
      refine ⟨⟨map_safe aws _ bounds (weight_safe r plans h bounds cap) s,
          fun t _=>map_safe ais _ bounds (input_safe r plans h bounds cap) t⟩,
        ⟨map_safe bws _ bounds (weight_safe r plans h bounds cap) s,
          fun t _=>(source_same M h Bool.true bis [] t).2 bounds |>.mp (map_safe bis _ bounds (input_safe r plans h bounds cap) t)⟩,
        a,b,?_,?_,same_cell vals a b eq,backward_frame h vals s am a amf af,backward_frame h vals s bm b bmf bf⟩
      · rw [amr]; exact ar
      · rw [bmr]; exact peer.1.symm.trans br

#axiomsClean complete
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
