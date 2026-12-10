import bench.tritonbench_g.reversed_cumsum.FPEquiv
import bench.tritonbench_g.reversed_cumsum.Proofs.Rewrite
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPProgram IndexProgram
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def model := RoundedKernelPair.backend

def dots (r : Rounding) (p : Plans) (c : Config)
    (a : Values Ext .real [c.BT,c.BT]) (b : Values Ext .real [c.BT,BS]) :=
  dotValues r (some .fp32) ⟨id,none,none,.real⟩ p.dots [] a b none

theorem dot_actual (r : Rounding) (p : Plans) (c : Config)
    (a : Values Ext .real [c.BT,c.BT]) (b : Values Ext .real [c.BT,BS]) :
    (model r p).dotWithOptions (some .fp32) {allowTF32:=some Bool.false} (batch:=[]) a b=
      some (dots r p c a b) := rfl

def Frame (h : Call) (row f : Nat) (s t : State Ext) : Prop :=
  ∀ rg off, (rg≠h.output ∨ ∀ time (j : Fin BS), time<h.T → f*BS+j.val<h.S →
    off≠Geometry.address h row time (f*BS+j.val)) → s.mem rg off=t.mem rg off

theorem iteration (r : Rounding) (plans : Plans) (h : Call) (c : Config)
    (row f q : Nat) (s : State Ext) (acc : Values Ext .real [BS]) (tri : Values Ext .real [c.BT,c.BT])
    (hr : s.regs .int [] "i_bh"=some (fun _=>(row:Int)))
    (hf : s.regs .int [] "i_s"=some (fun _=>(f:Int)))
    (ha : s.regs .real [BS] "b_z"=some acc)
    (hm : s.regs .real [c.BT,c.BT] "m_s"=some tri)
    (start : q*c.BT<h.T) :
    ∃ t, run (model r plans) (loopBody h c) (s.setReg "__rev_i_t" .int [] (fun _=> -(q:Int)))=some t ∧
      t.regs .int [] "i_bh"=some (fun _=>(row:Int)) ∧ t.regs .int [] "i_s"=some (fun _=>(f:Int)) ∧
      t.regs .real [c.BT,c.BT] "m_s"=some tri ∧
      (∃ v, t.regs .real [BS] "b_z"=some v) ∧ Frame h row f s t := by
  simp [loopBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,bind,pure,Option.pure_def,hr,hf,ha,hm,
    indexOp,startTOp,startSOp,activeTOp,activeSOp,timeOp,featureOp,maskOp,pointerOp,
    inputLoadOp,loadOp,outputOp,storeOp,carryOp,nonnegativeOp,
    numeric,numericLt,numericLe,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,dot_actual,
    State.setReg,FP.Structural.store,State.masked_scatter_eq_filter,State.setReg_same,State.setReg_ne_name,
    ComputeDType.eraseDType]
  intro rg off outside
  symm
  apply State.scatter_frame
  rcases outside with different | outside
  · exact Or.inl different
  · right
    intro i hi
    simp only [List.mem_filter,Bool.and_eq_true,decide_eq_true_eq] at hi
    have htime : q*c.BT+i.1.val<h.T := by
      have hl : (i.1.val:Int)<(h.T:Int)-(q:Int)*c.BT := hi.2.1
      have e : (q:Int)*(c.BT:Int)=((q*c.BT:Nat):Int) := by norm_cast
      rw [e,←Int.natCast_sub (Nat.le_of_lt start)] at hl
      have hh : i.1.val<h.T-q*c.BT := by exact_mod_cast hl
      omega
    have hfeature : f*BS+i.2.1.val<h.S := by
      have hl : (i.2.1.val:Int)<(h.S:Int)-(f:Int)*BS := hi.2.2
      have e : (f:Int)*(BS:Int)=((f*BS:Nat):Int) := by norm_cast
      rw [e] at hl
      omega
    have ha : (i.1.val:Int)<(h.T:Int)-(q:Int)*c.BT := hi.2.1
    have hb : (i.2.1.val:Int)<(h.S:Int)-(f:Int)*BS := hi.2.2
    rw [if_pos ha, if_pos hb]
    simp only [←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast]
    exact outside (q*c.BT+i.1.val) i.2.1 htime hfeature

#axiomsClean iteration
end
end VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
