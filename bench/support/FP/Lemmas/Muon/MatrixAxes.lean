import bench.support.FP.Lemmas.Muon.RegisterTemplate
import bench.support.FP.Lemmas.StableTopK.Trace
namespace VeriTile.Bench.Lemmas.Muon.MatrixAxes

open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)

noncomputable section

def source (stem : String) (rows cols depth : Nat) : ComputeKernel :=
  muon_register_template ["axis_row" => stem ++ "_row",
    "axis_col" => stem ++ "_col", "axis_lane" => stem ++ "_lane"]
  (triton {
    axis_row = tl.arange($(rows))
    axis_col = tl.arange($(cols))
    axis_lane = tl.arange($(depth))
  })

def withAxes {α : Type} (stem : String) (rows cols depth : Nat) (s : State α) : State α :=
  ((s.setReg (stem ++ "_row") .nat [rows] (fun i => i.1.val)).setReg
     (stem ++ "_col") .nat [cols] (fun i => i.1.val)).setReg
     (stem ++ "_lane") .nat [depth] (fun i => i.1.val)

structure Ready {α : Type} (stem : String) (rows cols depth : Nat) (s : State α) : Prop where
  row : s.regs .nat [rows] (stem ++ "_row") = some (fun i => i.1.val)
  col : s.regs .nat [cols] (stem ++ "_col") = some (fun i => i.1.val)
  lane : s.regs .nat [depth] (stem ++ "_lane") = some (fun i => i.1.val)

def withGroup {α : Type} (stem : String) (g : Nat) (s : State α) : State α :=
  s.setReg (stem ++ "_group") .nat [] (fun _ => g)

theorem axes_ready {α : Type} (stem : String) (rows cols depth : Nat) (s : State α) :
    Ready stem rows cols depth (withAxes stem rows cols depth s) := by
  constructor <;> simp [withAxes,State.setReg]

theorem group_ready {α : Type} (stem : String) (g : Nat) (rows cols depth : Nat)
    (s : State α) (ready : Ready stem rows cols depth s) :
    Ready stem rows cols depth (withGroup stem g s) := by
  constructor <;> simp [withGroup,State.setReg,ready.row,ready.col,ready.lane]

theorem group_reg {α : Type} (stem : String) (g : Nat) (s : State α) :
    (withGroup stem g s).regs .nat [] (stem ++ "_group") = some (fun _ => g) := by
  simp [withGroup,State.setReg]

theorem axes_trace {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (stem : String) (rows cols depth : Nat) (s : State α) :
    Trace M bounds (source stem rows cols depth).surfaceBody s (withAxes stem rows cols depth s) := by
  constructor
  · simp [source,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      State.setReg,withAxes,Option.bind]
  · simp [source,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,Option.bind]

#axiomsClean axes_ready
#axiomsClean group_ready
#axiomsClean group_reg
#axiomsClean axes_trace

end
end VeriTile.Bench.Lemmas.Muon.MatrixAxes
