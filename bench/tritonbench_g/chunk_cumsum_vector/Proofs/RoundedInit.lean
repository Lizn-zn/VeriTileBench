import bench.tritonbench_g.chunk_cumsum_vector.Proofs.RoundedStep
namespace VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
open VeriTile Triton FP.Structural RoundedExt IndexProgram FPProgram FPValues
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
def initial (M : Algebra Ext) (h : Call) (c : Config) (p : Geometry.Program h) (u : State Ext) : State Ext :=
  let u1 := u.setReg "i_s" .int [] (fun _ => (p.feature:Int))
  let u2 := u1.setReg "i_bh" .int [] (fun _ => (p.row:Int))
  let u3 := u2.setReg "i_b" .int [] (fun _ => (p.row/h.H:Int))
  let u4 := u3.setReg "i_h" .int [] (fun _ => (p.row%h.H:Int))
  let u5 := u4.setReg "o_i" .nat [c.BT] (naturalLanes c.BT)
  let u6 := u5.setReg "m_s" .real [c.BT,c.BT] (triangles M c)
  let u7 := u6.setReg "b_z" .real [BS] (fun _ => M.literal (some .fp32) .real 0)
  let u8 := u7.setReg "start_s" .int [] (fun _ => (p.feature*BS:Int))
  let u9 := u8.setReg "lanes_s" .int [BS] (lanes BS)
  let u10 := u9.setReg "active_s" .bool [BS] (axisMask h.S BS (p.feature*BS))
  u10.setReg "columns" .int [BS] (coordinate h.S BS (p.feature*BS))

theorem init_executes (M : Algebra Ext) (h : Call) (c : Config)
    (p : Geometry.Program h) (u : State Ext) (hf : u.pids 0=p.feature) (hr : u.pids 1=p.row) :
    run M (initCode h c) u=some (initial M h c p u) := by
  unfold initCode
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (show FP.Structural.evalOp M none
    (.castNatToInt (.programId 0)) u=some (fun _ => (p.feature:Int)) from by simp [FP.Structural.evalOp,hf])]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (show FP.Structural.evalOp M none
    (.castNatToInt (.programId 1)) _=some (fun _ => (p.row:Int)) from by simp [FP.Structural.evalOp,hr])]
  rw [FPExecution.inline_tuple]
  simp only [List.cons_append,List.nil_append]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (rowDiv_eval M p.row h.H _ (by simp))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (rowMod_eval M p.row h.H _ (by simp))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (show FP.Structural.evalOp M none
    (.arange c.BT) _=some (naturalLanes c.BT) from rfl)]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (triangle_eval M c _ (by simp))]
  rw [run,step]
  simp only [FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp,Option.bind_some]
  change run M
    [.assign .int [] "start_s" (.alg (startOp "i_s" BS)),
      .assign .int [BS] "lanes_s" (.alg (.castNatToInt (.arange BS))),
      .assign .bool [BS] "active_s" (.alg (activeOp h.S BS "lanes_s" "start_s")),
      .assign .int [BS] "columns" (.alg (coordinateOp BS "start_s" "active_s" "lanes_s"))] _=_
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (start_eval M "i_s" BS p.feature _ (by simp))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (show FP.Structural.evalOp M none
    (.castNatToInt (.arange BS)) _=some (lanes BS) from rfl)]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (active_eval M h.S BS (p.feature*BS)
    "lanes_s" "start_s" _ (by simp) (by simp))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (coordinate_eval M h.S BS (p.feature*BS)
    "start_s" "active_s" "lanes_s" _ (by simp) (by simp) (by simp))]
  rw [run]
  rfl

#axiomsClean init_executes
end
end VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
