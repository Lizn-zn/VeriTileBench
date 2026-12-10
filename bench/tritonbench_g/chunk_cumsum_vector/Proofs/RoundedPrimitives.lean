import bench.tritonbench_g.chunk_cumsum_vector.FPEquiv
import bench.tritonbench_g.chunk_cumsum_vector.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
open VeriTile Triton FP.Structural RoundedExt IndexProgram FPProgram FPValues
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
abbrev model (r : Rounding) (p : Plans) := RoundedKernelPair.backend r p

def triangles (M : Algebra Ext) (c : Config) : Values Ext .real [c.BT,c.BT] :=
  fun i=>if i.2.1 ≤ i.1 then M.literal none .real 1.0 else M.literal none .real 0.0

theorem triangle_eval (M : Algebra Ext) (c : Config) (u : State Ext)
    (ho : u.regs .nat [c.BT] "o_i"=some (naturalLanes c.BT)) :
    evalOp M none (triangularOp c) u=some (triangles M c) := by
  simp only [triangularOp,evalOp_unfold,ho]
  apply congrArg some
  funext i
  simp [triangles,naturalLanes,natLe,bop,TileShape.dropInsertedIndex,Broadcast.leftIndex,Broadcast.rightIndex]

def raw (M : Algebra Ext) (h : Call) (c : Config) (feature row q : Nat) (s : State Ext) : Values Ext h.inputDType.toTileDType [c.BT,BS] :=
  fun i=>if Geometry.active h c feature q i.1.val i.2.1.val then
    (s.mem h.input (h.inputStrides.address h.H row (Geometry.time h c q i.1.val) (Geometry.column h feature i.2.1.val))).read h.inputDType.toTileDType
  else ofFloat h.inputDType (M.cast none .real h.inputDType (M.literal none .real 0))

def loadValue (M : Algebra Ext) (h : Call) (c : Config) (feature row q : Nat) (s : State Ext) : Values Ext .real [c.BT,BS] :=
  fun i=>M.cast (some .fp32) h.inputDType .real (toFloat h.inputDType (raw M h c feature row q s i))

theorem raw_eval (M : Algebra Ext) (h : Call) (c : Config) (feature row q : Nat) (s : State Ext)
    (hp : s.regs .ptr [c.BT,BS] "p_s"=some (pointer h c feature row q h.input h.inputStrides))
    (hm : s.regs .bool [c.BT,BS] "active"=some (mask h c feature q)) :
    evalOp M none (FPProgram.rawLoadOp h c) s=some (raw M h c feature row q s) := by
  simp only [FPProgram.rawLoadOp,evalOp_unfold,hp,hm]
  apply congrArg some
  funext i
  by_cases ha : Geometry.active h c feature q i.1.val i.2.1.val
  all_goals simp [pointer,mask,ha,raw]
  all_goals cases h.inputDType <;> rfl

theorem cast_eval (M : Algebra Ext) (h : Call) (c : Config) (feature row q : Nat) (before s : State Ext)
    (hr : s.regs h.inputDType.toTileDType [c.BT,BS] "__veritile_load_0"=some (raw M h c feature row q before)) :
    evalOp M (some .fp32) (FPProgram.castLoadOp h c) s=some (loadValue M h c feature row q before) := by
  simp only [FPProgram.castLoadOp,evalOp_unfold,hr]
  rfl

def dots (r : Rounding) (p : Plans) : DotBackend Ext :=
  fun pr opts {_} {_} {_} {_} a b=>((model r p).dotWithOptions pr opts a b).getD (fun _=>.fin 0)

theorem dot_actual (r : Rounding) (p : Plans) (pr : Option ComputeDType) {batch : TileShape} {m k n : Nat}
    (a : Values Ext .real (batch++[m,k])) (b : Values Ext .real (batch++[k,n])) :
    (model r p).dotWithOptions pr {allowTF32:=some Bool.false} a b=
      some (dots r p pr {allowTF32:=some Bool.false} a b) := by
  simp [dots,model,RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,dotSpec]
  split <;> simp

def outValue (r : Rounding) (p : Plans) (c : Config) (input : Values Ext .real [c.BT,BS]) (acc : Values Ext .real [BS]) : Values Ext .real [c.BT,BS] :=
  fun i=>(model r p).binary (some .fp32) .real .add (acc (i.2.1,()))
    (dots r p (some .fp32) {allowTF32:=some Bool.false} (batch:=[]) (triangles (model r p) c) input i)

theorem output_eval (r : Rounding) (p : Plans) (c : Config) (input : Values Ext .real [c.BT,BS]) (acc : Values Ext .real [BS])
    (s : State Ext) (hz : s.regs .real [BS] "b_z"=some acc)
    (hm : s.regs .real [c.BT,c.BT] "m_s"=some (triangles (model r p) c))
    (hs : s.regs .real [c.BT,BS] "b_s"=some input) :
    evalOp (model r p) (some .fp32) (outputOp c) s=some (outValue r p c input acc) := by
  simp [outputOp,evalOp_unfold,hz,hm,hs,Option.bind,dot_actual]
  rfl

def stored (M : Algebra Ext) (h : Call) (v : Ext) : Cell Ext :=
  .mk h.outputDType.toTileDType (ofFloat h.outputDType (M.cast none .real h.outputDType v))
def scatter (M : Algebra Ext) (h : Call) (c : Config) (feature row q : Nat)
    (values : Values Ext .real [c.BT,BS]) (u : State Ext) : State Ext :=
  (TileShape.allIndices [c.BT,BS]).foldl (fun st idx =>
    if Geometry.active h c feature q idx.1.val idx.2.1.val then
      st.write h.output (h.outputStrides.address h.H row (Geometry.time h c q idx.1.val)
        (Geometry.column h feature idx.2.1.val)) (stored M h (values idx)) else st) u

theorem actual_store (M : Algebra Ext) (h : Call) (c : Config) (feature row q : Nat)
    (values : Values Ext .real [c.BT,BS]) (u : State Ext)
    (hp : u.regs .ptr [c.BT,BS] "p_z"=some (pointer h c feature row q h.output h.outputStrides))
    (hm : u.regs .bool [c.BT,BS] "active"=some (mask h c feature q))
    (hv : u.regs .real [c.BT,BS] "b_c"=some values) :
    step M (FPProgram.storeOp h c) u=some (scatter M h c feature row q values u) := by
  simp [FPProgram.storeOp,step,evalExpr,evalOp_unfold,hp,hm,hv,store,scatter,pointer,mask,stored,Option.bind,Region.cast]
  all_goals rfl

theorem add_commute (r : Rounding) (p : Plans) (x y : Ext) :
    (model r p).binary (some .fp32) .real .add x y=(model r p).binary (some .fp32) .real .add y x := by
  change r.apply _ _ _ (x.add y)=r.apply _ _ _ (y.add x)
  congr 1
  cases x <;> cases y <;> simp [Ext.add,add_comm]

theorem carry_eval (r : Rounding) (p : Plans) (c : Config) (input : Values Ext .real [c.BT,BS]) (acc : Values Ext .real [BS])
    (s : State Ext) (hz : s.regs .real [BS] "b_z"=some acc)
    (hs : s.regs .real [c.BT,BS] "b_s"=some input) (cand : Bool) :
    evalOp (model r p) (some .fp32) (if cand then CandidateProgram.sumLeftCarryOp c else carryOp c) s=
      some (updated (model r p) c input acc) := by
  cases cand
  · simp [carryOp,evalOp_unfold,hz,hs,updated,bop,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind]
    rfl
  · simp [CandidateProgram.sumLeftCarryOp,evalOp_unfold,hz,hs,updated,bop,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind]
    funext i;apply add_commute
#axiomsClean triangle_eval
#axiomsClean raw_eval
#axiomsClean output_eval
#axiomsClean actual_store
#axiomsClean carry_eval
end
end VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
