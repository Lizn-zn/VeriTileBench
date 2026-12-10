import bench.tritonbench_g.chunk_cumsum_vector.Proofs.RoundedPrimitives
namespace VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
open VeriTile Triton FP.Structural RoundedExt IndexProgram FPProgram FPValues
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def code (h : Call) (c : Config) (cand : Bool) :=
  FPAccess.prefixCode h c ++ [.ifThen (.ge .int .nil (.ref .int [] "i_t") (.constInt 0))
    [.assign .real [BS] "b_z" (.compute (.alg .fp32 (if cand then CandidateProgram.sumLeftCarryOp c else carryOp c)))]]

theorem original_body (h : Call) (c : Config) : code h c Bool.false=FPProgram.loopBody h c := rfl
theorem rewritten_body (h : Call) (c : Config) : code h c Bool.true=CandidateProgram.loopBody h c := rfl

def beforeStore (r : Rounding) (p : Plans) (h : Call) (c : Config) (feature row q : Nat)
    (acc : Values Ext .real [BS]) (u : State Ext) : State Ext :=
  let M:=model r p
  let u1 := u.setReg "start_t" .int [] (fun _ => (q*c.BT:Int))
  let u2 := u1.setReg "lanes_t" .int [c.BT] (lanes c.BT)
  let u3 := u2.setReg "active_t" .bool [c.BT] (axisMask h.T c.BT (q*c.BT))
  let u4 := u3.setReg "times" .int [c.BT] (coordinate h.T c.BT (q*c.BT))
  let u5 := u4.setReg "active" .bool [c.BT,BS] (mask h c feature q)
  let u6 := u5.setReg "p_s" .ptr [c.BT,BS] (pointer h c feature row q h.input h.inputStrides)
  let u7 := u6.setReg "p_z" .ptr [c.BT,BS] (pointer h c feature row q h.output h.outputStrides)
  let rawState := u7.setReg "__veritile_load_0" h.inputDType.toTileDType [c.BT,BS] (raw M h c feature row q u)
  let u8 := rawState.setReg "b_s" .real [c.BT,BS] (loadValue M h c feature row q u)
  u8.setReg "b_c" .real [c.BT,BS] (outValue r p c (loadValue M h c feature row q u) acc)

def result (r : Rounding) (p : Plans) (h : Call) (c : Config) (feature row q : Nat)
    (acc : Values Ext .real [BS]) (u : State Ext) : State Ext :=
  (scatter (model r p) h c feature row q (outValue r p c (loadValue (model r p) h c feature row q u) acc)
    (beforeStore r p h c feature row q acc u)).setReg "b_z" .real [BS]
    (updated (model r p) c (loadValue (model r p) h c feature row q u) acc)

theorem executes (r : Rounding) (p : Plans) (h : Call) (c : Config) (feature row q : Nat)
    (acc : Values Ext .real [BS]) (u : State Ext) (cand : Bool)
    (ht : u.regs .int [] "i_t"=some (fun _ => (q:Int)))
    (hb : u.regs .int [] "i_b"=some (fun _ => (row/h.H:Int)))
    (hh : u.regs .int [] "i_h"=some (fun _ => (row%h.H:Int)))
    (hs : u.regs .bool [BS] "active_s"=some (axisMask h.S BS (feature*BS)))
    (hj : u.regs .int [BS] "columns"=some (coordinate h.S BS (feature*BS)))
    (hm : u.regs .real [c.BT,c.BT] "m_s"=some (triangles (model r p) c))
    (ha : u.regs .real [BS] "b_z"=some acc) :
    run (model r p) (code h c cand) u=some (result r p h c feature row q acc u) := by
  let M:=model r p
  simp only [code,FPAccess.prefixCode,FPProgram.loopBody,List.take,List.cons_append,List.nil_append]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (timeStart_eval M c q u ht)]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (show evalOp M none (.castNatToInt (.arange c.BT)) _=some (lanes c.BT) from rfl)]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (active_eval M h.T c.BT (q*c.BT) "lanes_t" "start_t" _ (by simp) (by simp))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (coordinate_eval M h.T c.BT (q*c.BT) "start_t" "active_t" "lanes_t" _ (by simp) (by simp) (by simp))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (mask_eval M h c feature q _ (by simp) (by simp [hs]))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (pointer_eval M h c feature row q h.input h.inputStrides _ (by simp [hb]) (by simp [hh]) (by simp) (by simp [hj]))]
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ (pointer_eval M h c feature row q h.output h.outputStrides _ (by simp [hb]) (by simp [hh]) (by simp) (by simp [hj]))]
  let u1 := u.setReg "start_t" .int [] (fun _=>(q*c.BT:Int))
  let u2 := u1.setReg "lanes_t" .int [c.BT] (lanes c.BT)
  let u3 := u2.setReg "active_t" .bool [c.BT] (axisMask h.T c.BT (q*c.BT))
  let u4 := u3.setReg "times" .int [c.BT] (coordinate h.T c.BT (q*c.BT))
  let u5 := u4.setReg "active" .bool [c.BT,BS] (mask h c feature q)
  let u6 := u5.setReg "p_s" .ptr [c.BT,BS] (pointer h c feature row q h.input h.inputStrides)
  let pre := u6.setReg "p_z" .ptr [c.BT,BS] (pointer h c feature row q h.output h.outputStrides)
  have rawRun : evalOp M none (FPProgram.rawLoadOp h c) pre=some (raw M h c feature row q u) := by
    exact raw_eval M h c feature row q pre (by simp [pre,u6,u5,u4,u3,u2,u1]) (by simp [pre,u6,u5,u4,u3,u2,u1])
  rw [FPStep.assign_alg _ _ _ _ _ _ _ _ rawRun]
  erw [FPStep.assign_compute _ _ _ _ _ _ _ (cast_eval M h c feature row q u _ (by simp))]
  erw [FPStep.assign_compute _ _ _ _ _ _ _ (output_eval r p c (loadValue M h c feature row q u) acc _ (by simp [pre,u6,u5,u4,u3,u2,u1,ha]) (by simp [pre,u6,u5,u4,u3,u2,u1,hm]) (by simp))]
  rw [run,actual_store M h c feature row q (outValue r p c (loadValue M h c feature row q u) acc) _ (by simp [pre,u6,u5,u4,u3,u2,u1]) (by simp [pre,u6,u5,u4,u3,u2,u1]) (by simp)]
  change run M [.ifThen _ _]
    (scatter M h c feature row q (outValue r p c (loadValue M h c feature row q u) acc) (beforeStore r p h c feature row q acc u))=_
  have guard : evalOp M none (.ge .int .nil (.ref .int [] "i_t") (.constInt 0))
      (scatter M h c feature row q (outValue r p c (loadValue M h c feature row q u) acc) (beforeStore r p h c feature row q acc u))=some (fun _=>Bool.true) := by
    simp [evalOp_unfold,scatter,beforeStore,State.masked_scatter_eq_filter,ht,natLe,numericLe,bop,Broadcast.leftIndex,Broadcast.rightIndex]
    rfl
  rw [run,step,guard]
  let mid := scatter M h c feature row q (outValue r p c (loadValue M h c feature row q u) acc) (beforeStore r p h c feature row q acc u)
  change (run (model r p) [.assign .real [BS] "b_z" (.compute (.alg .fp32 (if cand then CandidateProgram.sumLeftCarryOp c else carryOp c)))] mid).bind (run (model r p) [])=_
  have e := carry_eval r p c (loadValue M h c feature row q u) acc mid
    (by simp [mid,scatter,beforeStore,State.masked_scatter_eq_filter,ha])
    (by simp [mid,scatter,beforeStore,State.masked_scatter_eq_filter,M]) cand
  have runOne := FPStep.assign_compute (model r p) [BS] "b_z" _ _ [] mid e
  apply Eq.trans (congrArg (fun x => x.bind (run (model r p) [])) runOne)
  simp only [run,Option.bind_some]
  rfl

#axiomsClean executes
end
end VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
