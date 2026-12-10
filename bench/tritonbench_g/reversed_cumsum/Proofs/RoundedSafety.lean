import bench.tritonbench_g.reversed_cumsum.Proofs.RoundedStep
namespace VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPProgram IndexProgram
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
theorem iteration_safe (r : Rounding) (plans : Plans) (h : Call) (c : Config)
    (row f q : Nat) (s : State Ext) (acc : Values Ext .real [BS]) (tri : Values Ext .real [c.BT,c.BT])
    (hr : s.regs .int [] "i_bh"=some (fun _=>(row:Int)))
    (hf : s.regs .int [] "i_s"=some (fun _=>(f:Int)))
    (ha : s.regs .real [BS] "b_z"=some acc)
    (hm : s.regs .real [c.BT,c.BT] "m_s"=some tri)
    (start : q*c.BT<h.T) (bounds : RegionBounds)
    (read : ∀ t (j : Fin BS), t<h.T → f*BS+j.val<h.S → Geometry.address h row t (f*BS+j.val)<bounds h.input)
    (write : ∀ t (j : Fin BS), t<h.T → f*BS+j.val<h.S → Geometry.address h row t (f*BS+j.val)<bounds h.output) :
    Safety.traceSafeList (model r plans) bounds (loopBody h c) (s.setReg "__rev_i_t" .int [] (fun _=> -(q:Int))) := by
  simp [loopBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,Safety.precisionContext,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,bind,pure,Option.pure_def,hr,hf,ha,hm,
    indexOp,startTOp,startSOp,activeTOp,activeSOp,timeOp,featureOp,maskOp,pointerOp,
    inputLoadOp,loadOp,outputOp,storeOp,carryOp,nonnegativeOp,
    numeric,numericLt,numericLe,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,dot_actual,
    State.setReg,FP.Structural.store,State.masked_scatter_eq_filter,State.setReg_same,State.setReg_ne_name,
    ComputeDType.eraseDType]

  constructor
  all_goals
    intro i j ht hs
    have htime : q*c.BT+i.val<h.T := by
      have hti : (i.val:Int)<(h.T:Int)-(q:Int)*c.BT := ht
      have hh : (q:Int)*c.BT+(i.val:Int)<(h.T:Int) :=
        by linarith only [hti]
      exact Int.ofNat_lt.mp (by simpa only [Int.natCast_add,Int.natCast_mul] using hh)
    have hfeature : f*BS+j.val<h.S := by
      have hsi : (j.val:Int)<(h.S:Int)-(f:Int)*BS := hs
      have hh : (f:Int)*BS+(j.val:Int)<(h.S:Int) :=
        by linarith only [hsi]
      exact Int.ofNat_lt.mp (by simpa only [Int.natCast_add,Int.natCast_mul] using hh)
    rw [if_pos ht,if_pos hs]
    simp only [←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast]
  · exact read _ _ htime hfeature
  · exact write _ _ htime hfeature

#axiomsClean iteration_safe
end
end VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
