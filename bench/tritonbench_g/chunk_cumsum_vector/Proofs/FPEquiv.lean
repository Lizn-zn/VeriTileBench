import bench.tritonbench_g.chunk_cumsum_vector.Proofs.RoundedLoop
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
open VeriTile Triton FP.Structural RoundedExt IndexProgram FPProgram FPValues
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def sourceFor (cand : Bool) (h : Call) (c : Config) : ComputeKernel :=
  if cand then Kernels.chunk_global_cumsum_vector_kernel_sum_leftKernel h c
  else Kernels.chunk_global_cumsum_vector_kernel h c

theorem source_split (cand : Bool) (h : Call) (c : Config) :
    (sourceFor cand h c).surfaceBody=initCode h c++[.forRangeInt "i_t" (.constInt 0) (.castNatToInt (countOp h c)) (.constNat 1) (code h c cand)] := by
  cases cand <;> rfl

theorem kernel_complete (r : Rounding) (plans : Plans) (h : Call) (c : Config) (positive : 0<c.BT)
    (p : Geometry.Program h) (s : State Ext) (hf : s.pids 0=p.feature) (hr : s.pids 1=p.row)
    (bounds : RegionBounds) (hb : AccessBounds.Bounds h p bounds) :
    ∃ t, (∀ cand,FP.Structural.exec (model r plans) (sourceFor cand h c) s=some t) ∧
      (∀ cand,TraceSafe (model r plans) bounds (sourceFor cand h c) s) ∧ FPMemory.Frame h p s t := by
  let M:=model r plans
  let start := initial M h c p s
  have hinit : run M (initCode h c) s=some start := init_executes M h c p s hf hr
  obtain ⟨t,ran,safe,frame⟩:=loop_complete r plans h c positive p 0 start (init_ready M h c p s) bounds hb
  refine ⟨t,?_,?_,frame⟩
  · intro cand
    change run M (sourceFor cand h c).surfaceBody s=some t
    rw [source_split,run_append,hinit]
    simp only [Option.bind_some,run,step,evalOp_unfold,countOp,Geometry.chunks,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex]
    change (rangeInt M "i_t" 0 (Geometry.chunks h c:Int) 1 (code h c cand) start).bind some=_
    have er : rangeInt M "i_t" 0 (Geometry.chunks h c:Int) 1 (code h c cand) start=some t := ran cand
    rw [er];rfl
  · intro cand
    change Safety.traceSafeList M bounds (sourceFor cand h c).surfaceBody s
    rw [source_split,Safety.traceSafeList_append]
    refine ⟨FPAccess.init_safe M bounds h c s,?_⟩
    intro u ranU
    rw [hinit] at ranU
    cases ranU
    apply Safety.traceSafeList_cons_intro ?_ (fun _ _=>Safety.traceSafeList_nil _ _ _)
    simp only [Safety.stepSafe_unfold,Safety.safeOp_unfold,countOp,true_and,evalOp_unfold,
      numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind_some,Option.bind_eq_bind]
    exact safe cand

def prog {h : Call} (p : Geometry.Program h) : LaunchProgram :=
  { pids := fun ax=>if ax=0 then p.feature else if ax=1 then p.row else 0,
    setPids := fun ax=>decide (ax<2) }

specification equivalence (h : Call) (c : Config) (p : Geometry.Program h) (R : Rules) :
    original h c p ≡[R] candidate h c p := by
  apply RoundedKernelPair.of_equivalent R (p:=original h c p) (q:=candidate h c p) rfl
  intro r ok plans vals adm std b hb s cells xs hx ys hy
  have pos:0<c.BT := (Kernels.configurations_positive c adm.2).1
  have bounded : AccessBounds.Bounds h p b := by
    intro time j ht hj
    exact ⟨hb.2.1 (0:Fin 1) (⟨time,ht⟩,j,()) hj,hb.2.2.1 (0:Fin 1) (⟨time,ht⟩,j,()) hj⟩
  have lx : xs=[(sourceFor Bool.false h c,prog p)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(sourceFor Bool.true h c,prog p)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let i := ((prog p).on (sourceFor Bool.false h c) (model r plans)).initial s
  have hf : i.pids 0=p.feature := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters]
  have hr : i.pids 1=p.row := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters]
  obtain ⟨t,ran,safe,frame⟩:=kernel_complete r plans h c pos p i hf hr b bounded
  refine ⟨⟨safe Bool.false,fun _ _=>trivial⟩,⟨safe Bool.true,fun _ _=>trivial⟩,t,t,?_,?_,?_,?_,?_⟩
  · change ((FP.Structural.exec (model r plans) (sourceFor Bool.false h c) i).bind some)=some t
    rw [ran Bool.false];rfl
  · change ((FP.Structural.exec (model r plans) (sourceFor Bool.true h c) i).bind some)=some t
    rw [ran Bool.true];rfl
  · intro o j active;rfl
  all_goals
    intro rg off outside
    symm
    apply frame rg off
    rintro ⟨e,time,j,ht,hj,whereAt⟩
    have miss := outside.1 (0:Fin 1) (⟨time,ht⟩,j,()) hj
    exact miss.elim (fun no=>no e) (fun no=>no whereAt)

def witnessCall : Call := ⟨1,1,1,1,"s","z",⟨1,1,1,1⟩,⟨1,1,1,1⟩,.fp32,.fp32⟩
def witnessConfig : Config := ⟨16,2⟩
def witnessProgram : Geometry.Program witnessCall := ⟨0,0,by decide,by decide⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧
      ∃ vals : (IO.FP.io witnessCall witnessConfig witnessProgram).Inputs,
      IO.FP.admissible witnessCall witnessConfig witnessProgram vals ∧ StandardInputs (IO.FP.io witnessCall witnessConfig witnessProgram) vals ∧
      ∃ bounds s,(IO.FP.io witnessCall witnessConfig witnessProgram).InBounds bounds vals ∧
        (IO.FP.io witnessCall witnessConfig witnessProgram).InputCells vals s := by
  let io:=IO.FP.io witnessCall witnessConfig witnessProgram
  let vals:io.Inputs:=fun i _=>defaultValue io.inputs[i].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .fp32 (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,b,s,?_,?_⟩
  · refine ⟨⟨by decide,?_⟩,by decide⟩
    intro r u t v x y hr hu ht hv hx hy _
    simp [witnessCall] at hr hu ht hv hx hy
    omega
  · intro k j act;change Fin 1 at k;fin_cases k
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 1 at k;fin_cases k
      change Fin 1 × Fin BS × PUnit at j
      have h0 : j.1.val=0:=by omega
      change witnessProgram.feature*BS+j.2.1.val<witnessCall.S at act
      simp [witnessProgram,witnessCall] at act
      have h1 : j.2.1.val=0:=by omega
      simp [b,io,IO.FP.io,ofMemory,NativeIO.inputRead,NativeIO.outputWrite,witnessCall,witnessProgram,Strides.address,Strides.base,h0,h1]
    · intro k j act;change Fin 1 at k;fin_cases k
      change Fin 1 × Fin BS × PUnit at j
      have h0 : j.1.val=0:=by omega
      change witnessProgram.feature*BS+j.2.1.val<witnessCall.S at act
      simp [witnessProgram,witnessCall] at act
      have h1 : j.2.1.val=0:=by omega
      simp [b,io,IO.FP.io,ofMemory,NativeIO.inputRead,NativeIO.outputWrite,witnessCall,witnessProgram,Strides.address,Strides.base,h0,h1]
    · intro k;exact k.elim0
  · intro k j act;change Fin 1 at k;fin_cases k;rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
