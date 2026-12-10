import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedPhases
import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedRowSafety
import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedWeightSafety
import bench.tritonbench_g.fast_rms_layernorm.Proofs.IOSafety
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open FPGridForward (Address Heap)
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000

private theorem phase_equal {W : Type} (I : W→Type) (address : (w : W)→I w→Address)
    (writes : W→Address→Prop) (cover : ∀ w q,writes w q→∃ i,q=address w i)
    (expected : Heap Ext→(w : W)→I w→Cell Ext) (s t a b : State Ext) (initial : heap s=heap t)
    (ha : ∀ w i,heap a (address w i)=expected (heap s) w i)
    (hb : ∀ w i,heap b (address w i)=expected (heap t) w i)
    (fa : ∀ q,(∀ w,¬writes w q)→heap a q=heap s q)
    (fb : ∀ q,(∀ w,¬writes w q)→heap b q=heap t q) : heap a=heap b := by
  classical
  funext q
  by_cases h : ∃ w,writes w q
  · obtain ⟨w,hw⟩:=h
    obtain ⟨i,rfl⟩:=cover w q hw
    rw [ha,hb,initial]
  · have hn : ∀ w,¬writes w q := fun w hw=>h ⟨w,hw⟩
    rw [fa q hn,fb q hn,initial]

theorem forward_equal (r : Rounding) (plans : Plans) (h : Call) (eps : Ext)
    (s : State Ext) (a b : State Ext)
    (ha : ∀ row i,heap a (RuntimeForward.Grid.address h row i)=RuntimeForward.Grid.expected (model r plans) h eps (heap s) row i)
    (hb : ∀ row i,heap b (RuntimeForward.Grid.address h row i)=RuntimeForward.Grid.expected (model r plans) h eps (heap s) row i)
    (fa : ∀ addr,(∀ row,¬RuntimeForward.Grid.writes h row addr)→heap a addr=heap s addr)
    (fb : ∀ addr,(∀ row,¬RuntimeForward.Grid.writes h row addr)→heap b addr=heap s addr) : heap a=heap b := by
  apply phase_equal (fun _=>RuntimeForward.Grid.Output h) (RuntimeForward.Grid.address h) (RuntimeForward.Grid.writes h)
    _ (RuntimeForward.Grid.expected (model r plans) h eps) s s a b rfl ha hb fa fb
  rintro row q (⟨j,rfl⟩|rfl)
  · exact ⟨.inl j,rfl⟩
  · exact ⟨.inr (),rfl⟩

theorem weight_equal (r : Rounding) (plans : Plans) (h : Call) (s a b : State Ext)
    (ha : ∀ row i,heap a (FPGridWeight.address h row i)=FPGridWeight.expected (model r plans) h (heap s) row i)
    (hb : ∀ row i,heap b (FPGridWeight.address h row i)=FPGridWeight.expected (model r plans) h (heap s) row i)
    (fa : ∀ addr,(∀ row,¬FPGridWeight.writes h row addr)→heap a addr=heap s addr)
    (fb : ∀ addr,(∀ row,¬FPGridWeight.writes h row addr)→heap b addr=heap s addr) : heap a=heap b :=
  phase_equal (FPGridWeight.Output h) (FPGridWeight.address h) (FPGridWeight.writes h)
    (fun _ _ hw=>hw) (FPGridWeight.expected (model r plans) h) s s a b rfl ha hb fa fb

theorem input_equal (r : Rounding) (plans : Plans) (h : Call) (s t a b : State Ext)
    (initial : heap s=heap t)
    (ha : ∀ row i,heap a (FPGridBackward.address h row i)=FPGridBackward.expected (model r plans) h (heap s) row i)
    (hb : ∀ row i,heap b (FPGridBackward.address h row i)=FPGridBackward.expected (model r plans) h (heap t) row i)
    (fa : ∀ addr,(∀ row,¬FPGridBackward.writes h row addr)→heap a addr=heap s addr)
    (fb : ∀ addr,(∀ row,¬FPGridBackward.writes h row addr)→heap b addr=heap t addr) : heap a=heap b :=
  phase_equal (fun _ => Fin h.cols) (FPGridBackward.address h) (FPGridBackward.writes h)
    (fun _ _ hw=>hw) (FPGridBackward.expected (model r plans) h) s t a b initial ha hb fa fb

theorem serial (k : ComputeKernel) (count : Nat) (args : List (RegisterBinding Ext))
    (xs : List (ComputeKernel×LaunchProgram)) (hs : Serialization [rows k count args] xs) :
    ∃ ids : List (Fin count),ids.Perm (List.finRange count) ∧ xs=ids.map (fun i=>(k,prg count args i)) := by
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hs
  change ps.Perm ((List.finRange count).map (prg count args)) at perm
  have h : (fun x y=>x.Perm (List.map (prg count args) y)) ps (List.finRange count) := perm
  rw [←List.eq_map_comp_perm] at h
  obtain ⟨work,he,hp⟩:=h
  refine ⟨work,hp,?_⟩
  rw [eq,he,List.map_map]
  rfl

theorem serial_backward (k w : ComputeKernel) (h : Call) (xs : List (ComputeKernel×LaunchProgram))
    (hs : Serialization [rows w (Geometry.featureCount h),rows k h.rows] xs) :
    ∃ ids : List (Fin (Geometry.featureCount h)), ∃ js : List (Fin h.rows),
      ids.Perm (List.finRange (Geometry.featureCount h)) ∧ js.Perm (List.finRange h.rows) ∧
        xs=ids.map (fun i=>(w,prg (Geometry.featureCount h) [] i)) ++ js.map (fun i=>(k,prg h.rows [] i)) := by
  obtain ⟨ps,tail,hp,ht,eq⟩ := (serialization_cons_iff _ _ _).mp hs
  have first : Serialization [rows w (Geometry.featureCount h)] (ps.map fun g=>(w,g)) :=
    (serialization_launch _ _).mpr ⟨ps,hp,rfl⟩
  obtain ⟨ids,hi,hei⟩:=serial w (Geometry.featureCount h) [] _ first
  obtain ⟨js,hj,hej⟩:=serial k h.rows [] _ ht
  change xs=ps.map (fun g=>(w,g)) ++ tail at eq
  exact ⟨ids,js,hi,hj,by rw [eq,hei,hej]⟩

theorem source_same (M : Algebra Ext) (h : Call) (backward : Bool)
    (ids : List (Fin h.rows)) (args : List (RegisterBinding Ext)) (s : State Ext) :
    runSchedule (ids.map (inv M (SourcePair.source Bool.false h backward) h.rows args)) s =
      runSchedule (ids.map (inv M (SourcePair.source Bool.true h backward) h.rows args)) s ∧
    ∀ bounds, ScheduleSafe bounds (ids.map (inv M (SourcePair.source Bool.false h backward) h.rows args)) s ↔
      ScheduleSafe bounds (ids.map (inv M (SourcePair.source Bool.true h backward) h.rows args)) s :=
  schedule_congruence (inv M _ h.rows args) (inv M _ h.rows args)
    (fun i t=>SourcePair.source_exec M ((inv M _ h.rows args i).initial t) h backward)
    (fun i t b=>SourcePair.source_safe M ((inv M _ h.rows args i).initial t) b h backward) ids s

private theorem offset_bound (h : Call) (row : Fin h.rows) (j : Fin h.block) (hj : j.val<h.cols) :
    row.val*h.cols+j.val<h.cells := Native.offset_bound h _ _ row.isLt hj

theorem row_safe (r : Rounding) (plans : Plans) (h : Call) (eps : Ext) (bounds : RegionName→Nat)
    (cap : IOBounds.Capacity h Bool.false bounds) (i : Fin h.rows) (s : State Ext) :
    (inv (model r plans) (Kernels.forwardRuntime h) h.rows (epsBinding eps) i).Safe bounds s := by
  apply actual_forward_safe (model r plans) h eps
  · intro j hj; exact (offset_bound h i j hj).trans_le cap.x
  · intro j hj; exact hj.trans_le cap.w
  · intro j hj; exact (offset_bound h i j hj).trans_le cap.row
  · exact i.isLt.trans_le cap.r

theorem input_safe (r : Rounding) (plans : Plans) (h : Call) (bounds : RegionName→Nat)
    (cap : IOBounds.Capacity h Bool.true bounds) (i : Fin h.rows) (s : State Ext) :
    (inv (model r plans) (Kernels.backward h) h.rows [] i).Safe bounds s := by
  apply actual_backward_safe (model r plans) h
  · intro j hj; exact (offset_bound h i j hj).trans_le cap.row
  · intro j hj; exact (offset_bound h i j hj).trans_le cap.x
  · intro j hj; exact hj.trans_le cap.w
  · exact i.isLt.trans_le cap.r

theorem weight_safe (r : Rounding) (plans : Plans) (h : Call) (bounds : RegionName→Nat)
    (cap : IOBounds.Capacity h Bool.true bounds) (i : Fin (Geometry.featureCount h)) (s : State Ext) :
    (inv (model r plans) (Kernels.weightBackward h 256) (Geometry.featureCount h) [] i).Safe bounds s := by
  apply actual_weight_safe
  exact IOSafety.weight_bounds h bounds cap i.val

theorem map_safe {ι : Type} (ids : List ι) (job : ι→Invocation Ext) (bounds : RegionName→Nat)
    (hs : ∀ i s,(job i).Safe bounds s) (s : State Ext) : ScheduleSafe bounds (ids.map job) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons i rest ih=>exact ⟨hs i s,fun t _=>ih t⟩
#axiomsClean forward_equal
#axiomsClean weight_equal
#axiomsClean input_equal
#axiomsClean serial_backward
#axiomsClean source_same
#axiomsClean row_safe
#axiomsClean input_safe
#axiomsClean weight_safe
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
