import bench.tritonbench_g.kv_cache_filling.FPEquiv
import bench.tritonbench_g.kv_cache_filling.Proofs.CopyExecution
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.Exact
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.KvCacheFilling.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 24000

def request : Request := ⟨1,1,1,2,1,1,1,1,1,.copy,fun _=>0,fun _=>1,fun _=>1,fun _ _=>0⟩
def selected : Job := ⟨0,0,0⟩
abbrev sampleIO := IO.FP.io request selected 0
theorem request_domain : Domain request := by
  constructor
  · decide
  · decide
  · decide
  · decide
  · decide
  · decide
  · intro b hb
    exact ⟨by simp [request],by simp [request],by simp [request]⟩
  · intro b t hb ht
    have ht' : t<1 := ht
    have h0 : t=0 := by omega
    subst t
    exact ⟨by simp [request,Request.history],by simp [request,Request.history]⟩
  · intro b t b' t' hb ht hb' ht' he
    change b<1 at hb
    change b'<1 at hb'
    change t<1 at ht
    change t'<1 at ht'
    omega

def initial : State Ext where
  mem := fun rg _ =>
    if rg="src" then .mk .int 0
    else if rg="dst" then .mk .int 1
    else if rg="key" ∨ rg="value" then .mk .real (.fin 1)
    else .mk .real (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

def vals : sampleIO.Inputs := fun k j =>
  (initial.mem sampleIO.inputs[k].buf (sampleIO.read k (fun i _=>defaultValue sampleIO.inputs[i].dtype) j)).read sampleIO.inputs[k].dtype

def bounds (rg : RegionName) := if rg∈sampleIO.buffers then 2 else 0

theorem legal : IO.FP.admissible request selected 0 vals ∧ StandardInputs sampleIO vals ∧
    sampleIO.InBounds bounds vals ∧ sampleIO.InputCells vals initial := by
  refine ⟨⟨request_domain,by decide⟩,?_,?_,?_⟩
  · intro k j active
    change Fin 4 at k
    fin_cases k <;> simp [StandardInputs,vals,sampleIO,IO.FP.io,windows,Interface.programIO,Interface.memory,
      Interface.inputs,Interface.inputAddress,request,initial,Cell.read,standardBound]
    all_goals first | trivial | exact ⟨1,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act
      change Fin 4 at k
      fin_cases k <;> simp [bounds,sampleIO,IO.FP.io,windows,Interface.programIO,Interface.memory,Interface.inputs,
        Interface.inputAddress,request,selected,sourceRow]
    · intro k j act
      change Fin 4 at k
      fin_cases k <;> simp [bounds,sampleIO,IO.FP.io,windows,Interface.programIO,Interface.memory,Interface.outputs,Interface.outputAddress,
        Interface.outputMask,Interface.cacheDType,request,selected,Request.ck,Request.cv,Request.factor,destinationToken,destinationRow,Request.history] at act ⊢
    · intro k;exact k.elim0
  · intro k j active
    change Fin 4 at k
    fin_cases k <;> rfl

theorem outside : sampleIO.Outside vals "keyCache" 1 := by
  refine ⟨?_,?_⟩
  · intro k j act
    change Fin 4 at k
    fin_cases k <;> simp [sampleIO,IO.FP.io,windows,Interface.programIO,Interface.memory,Interface.outputs,Interface.outputAddress,
      Interface.outputMask,Interface.cacheDType,request,selected,Request.ck,Request.cv,Request.factor,destinationToken,destinationRow,Request.history] at act ⊢
  · intro k; exact k.elim0

def g : LaunchProgram := {pids:=fun _=>0,setPids:=fun ax=>ax=0}
def model := RoundedKernelPair.backend exact Exact.plans
def entered : State Ext := (g.on (Shared.kernel Bool.false request) model).initial initial

theorem actual_write (cand : Bool) : ∃ t,
    FP.Structural.exec model (Shared.kernel cand request) entered=some t ∧
      t.mem "keyCache" 1=FP.Structural.Cell.mk .real (.fin 1) := by
  let p := Shared.parameters request
  have ran := CopyExecution.execute model p entered 0 1 (by rfl) (by rfl) cand
  have cell := CopyExecution.result_read model p entered 0 1 (by intro k; cases k <;> decide)
      (by intro k;cases k <;> apply SharedTarget.block_covers) Bool.true 0 (by decide)
  refine ⟨_,ran,?_⟩
  exact cell

/-- The rounded public admissibility admits destination metadata unrelated to
the selected job. Both actual copy kernels write outside the advertised window.
This denies complete pair correctness and is not a strong output refutation. -/
theorem public_frame_failure : ¬ ((original request selected 0).pair (candidate request selected 0)).Equivalent := by
  intro eq
  have xs : Serialization ((original request selected 0).launches vals) [(Shared.kernel Bool.false request,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  have ys : Serialization ((candidate request selected 0).launches vals) [(Shared.kernel Bool.true request,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,_,u,v,runu,_,_,frame,_⟩ := eq exact exact_admitsTable Exact.plans vals legal.1 legal.2.1 bounds legal.2.2.1 initial legal.2.2.2 _ xs _ ys
  obtain ⟨t,ran,cell⟩ := actual_write Bool.false
  change (FP.Structural.exec model (Shared.kernel Bool.false request) entered).bind some=some u at runu
  rw [ran] at runu
  have h : t=u := Option.some.inj runu
  subst u
  have conflict := frame "keyCache" 1 outside
  rw [cell] at conflict
  change FP.Structural.Cell.mk (α:=Ext) .real (.fin 1) = FP.Structural.Cell.mk (α:=Ext) .real (.fin 0) at conflict
  have hreal := congrArg (fun c : FP.Structural.Cell Ext=>c.read .real) conflict
  change Ext.fin 1=Ext.fin 0 at hreal
  injection hreal with hz
  norm_num at hz

#axiomsClean legal
#axiomsClean actual_write
#axiomsClean public_frame_failure
end
end VeriTile.Bench.Repairs.KvCacheFilling.RoundedFP
