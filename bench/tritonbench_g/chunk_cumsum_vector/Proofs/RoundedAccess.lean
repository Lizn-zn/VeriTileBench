import bench.tritonbench_g.chunk_cumsum_vector.Proofs.RoundedInit
namespace VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
open VeriTile Triton FP.Structural RoundedExt IndexProgram FPProgram FPValues
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
theorem prefix_safe (r : Rounding) (p : Plans) (bounds : RegionBounds)
    (h : Call) (c : Config) (feature row q : Nat)
    (acc : Values Ext .real [BS]) (u : State Ext)
    (ht : u.regs .int [] "i_t"=some (fun _ => (q:Int)))
    (hb : u.regs .int [] "i_b"=some (fun _ => (row/h.H:Int)))
    (hh : u.regs .int [] "i_h"=some (fun _ => (row%h.H:Int)))
    (hs : u.regs .bool [BS] "active_s"=some (axisMask h.S BS (feature*BS)))
    (hj : u.regs .int [BS] "columns"=some (coordinate h.S BS (feature*BS)))
    (hm : u.regs .real [c.BT,c.BT] "m_s"=some (triangles (model r p) c))
    (ha : u.regs .real [BS] "b_z"=some acc)
    (boundedIn : ∀ i : TileIndex [c.BT,BS], Geometry.active h c feature q i.1.val i.2.1.val →
      h.inputStrides.address h.H row (Geometry.time h c q i.1.val)
        (Geometry.column h feature i.2.1.val) < bounds h.input)
    (boundedOut : ∀ i : TileIndex [c.BT,BS], Geometry.active h c feature q i.1.val i.2.1.val →
      h.outputStrides.address h.H row (Geometry.time h c q i.1.val)
        (Geometry.column h feature i.2.1.val) < bounds h.output)
    (tail : List ComputeStmt) (tailSafe : ∀ v, Safety.traceSafeList (model r p) bounds tail v) :
    Safety.traceSafeList (model r p) bounds (FPAccess.prefixCode h c ++ tail) u := by
  let M := model r p
  simp only [FPAccess.prefixCode, FPProgram.loopBody, List.take, List.cons_append, List.nil_append]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_ (timeStart_eval (model r p) c q u ht) ?_
  · simp [Safety.safeOp_unfold, timeStartOp, startOp]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_
    (show FP.Structural.evalOp (model r p) none (.castNatToInt (.arange c.BT)) _ = some (lanes c.BT) from rfl) ?_
  · simp [Safety.safeOp_unfold]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_
    (active_eval (model r p) h.T c.BT (q*c.BT) "lanes_t" "start_t" _ (by simp) (by simp)) ?_
  · simp [Safety.safeOp_unfold, activeOp]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_
    (coordinate_eval (model r p) h.T c.BT (q*c.BT) "start_t" "active_t" "lanes_t" _
      (by simp) (by simp) (by simp)) ?_
  · simp [Safety.safeOp_unfold, coordinateOp]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_
    (mask_eval (model r p) h c feature q _ (by simp) (by simp [hs])) ?_
  · simp [Safety.safeOp_unfold, maskOp]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_
    (pointer_eval (model r p) h c feature row q h.input h.inputStrides _
      (by simp [hb]) (by simp [hh]) (by simp) (by simp [hj])) ?_
  · simp [Safety.safeOp_unfold, pointerOp]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_
    (pointer_eval (model r p) h c feature row q h.output h.outputStrides _
      (by simp [hb]) (by simp [hh]) (by simp) (by simp [hj])) ?_
  · simp [Safety.safeOp_unfold, pointerOp]
  refine FPAccess.assign_alg _ bounds _ _ _ _ _ _ _ ?_
    ((raw_eval M h c feature row q _ (by simp) (by simp)).trans (congrArg some (show raw M h c feature row q _=raw M h c feature row q u from rfl))) ?_
  · exact FPAccess.rawLoad_safe _ bounds h c feature row q _ (by simp) (by simp) boundedIn
  refine FPAccess.assign_compute _ bounds _ _ _ _ _ _ ?_
    (cast_eval M h c feature row q u _ (by simp)) ?_
  · simp [Safety.safeOp_unfold, FPProgram.castLoadOp]
  refine FPAccess.assign_compute _ bounds _ _ _ _ _ _ ?_
    (output_eval r p c (loadValue M h c feature row q u) acc _
      (by simp [ha]) (by simp [hm]) (by simp)) ?_
  · simp [Safety.safeOp_unfold, outputOp]
  apply Safety.traceSafeList_cons_intro
  · exact FPAccess.store_safe _ bounds h c feature row q _ (by simp) (by simp) boundedOut
  · intro v _
    exact tailSafe v

#axiomsClean prefix_safe
end
end VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
