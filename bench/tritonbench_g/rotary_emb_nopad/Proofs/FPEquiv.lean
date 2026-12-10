import bench.tritonbench_g.rotary_emb_nopad.Proofs.RoundedGeometry
import bench.tritonbench_g.rotary_emb_nopad.Proofs.RoundedSourcePair
import bench.support.FP.Rounded.Roundings
import VeriTile.Triton.Float.InputBindingIO
namespace VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelInterface RotationIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

private def ports (M : Algebra Ext) : Typed.Ops Ext :=
  ⟨M.binary (some .fp32) .real .mul,M.binary (some .fp32) .real .sub,M.binary (some .fp32) .real .add⟩

theorem uncached_equivalence (g : Geometry) (p q : Nat) (R : Rules) :
    original Bool.false g p q ≡[R] candidate Bool.false g p q := by
  apply RoundedKernelPair.of_equivalent R (p:=original Bool.false g p q) (q:=candidate Bool.false g p q) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a:=sourceOf Bool.false Bool.false g
  let z:=sourceOf Bool.false Bool.true g
  let launch:=programOf (job a p q)
  have lx : xs=[(a,launch)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,launch)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=RoundedKernelPair.backend r plans
  let i:State Ext:=(launch.on a M).initial s
  have sameStart : i=(uInvocation M (ports M) g p q).initial s := rfl
  have safe : TraceSafe M bounds a i := actual_u_safe M (ports M) g p q vals bounds hb s
  let u:=uncachedExecution M (Typed.uLayout g.request) i
  have frame : (IO.FP.io Bool.false g p q).Frame vals s u.val := by
    intro rg off outside
    rw [uncached_memory]
    exact actual_u_frame M (ports M) g p q vals s rg off outside
  refine ⟨⟨safe,fun _ _=>trivial⟩,⟨(actual_pair M Bool.false g i).2 bounds |>.mp safe,fun _ _=>trivial⟩,
    u.val,u.val,?_,?_,fun _ _ _=>rfl,frame,frame⟩
  · change (FP.Structural.exec M a i).bind some=some u.val
    exact congrArg (fun x : Option (State Ext)=>x.bind some) u.property
  · change (FP.Structural.exec M z i).bind some=some u.val
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ((actual_pair M Bool.false g i).1.symm.trans u.property)

theorem cached_equivalence (g : Geometry) (p q : Nat) (R : Rules) :
    original Bool.true g p q ≡[R] candidate Bool.true g p q := by
  apply RoundedKernelPair.of_equivalent R (p:=original Bool.true g p q) (q:=candidate Bool.true g p q) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a:=sourceOf Bool.true Bool.false g
  let z:=sourceOf Bool.true Bool.true g
  let launch:=programOf (job a p q)
  have lx : xs=[(a,launch)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,launch)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=RoundedKernelPair.backend r plans
  let i:State Ext:=(launch.on a M).initial s
  have sameStart : i=(cInvocation M (ports M) g p q).initial s := rfl
  have cells' : (RotationIO.cachedIO M (ports M) g p q).InputCells vals s := cells
  have inputs := cells'.toInputBinding
  have safe : TraceSafe M bounds a i := actual_c_safe M (ports M) g p q adm.1 vals bounds hb s inputs
  let u:=cachedExecution M (Typed.cLayout g.request) i
  have tok : i.pids 1<(Typed.cLayout g.request).q_total_tokens := adm.1
  have frame : (IO.FP.io Bool.true g p q).Frame vals s u.val := by
    intro rg off outside
    rw [cached_memory M _ _ tok]
    exact actual_c_frame M (ports M) g p q vals s inputs rg off outside
  refine ⟨⟨safe,fun _ _=>trivial⟩,⟨(actual_pair M Bool.true g i).2 bounds |>.mp safe,fun _ _=>trivial⟩,
    u.val,u.val,?_,?_,fun _ _ _=>rfl,frame,frame⟩
  · change (FP.Structural.exec M a i).bind some=some u.val
    exact congrArg (fun x : Option (State Ext)=>x.bind some) u.property
  · change (FP.Structural.exec M z i).bind some=some u.val
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ((actual_pair M Bool.true g i).1.symm.trans u.property)

specification equivalence (cached : Bool) (g : Geometry) (p q : Nat) (R : Rules) :
    original cached g p q ≡[R] candidate cached g p q := by
  cases cached
  · exact uncached_equivalence g p q R
  · exact cached_equivalence g p q R

theorem legal_inputs :
    let g:Geometry := ⟨1,1,1,1,1,1,1,1⟩
    let io:=IO.FP.io Bool.false g 0 0
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible Bool.false g 0 0 vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let g:Geometry:=⟨1,1,1,1,1,1,1,1⟩
  let io:=IO.FP.io Bool.false g 0 0
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 2 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,b,s,?_,?_⟩
  · intro key; cases key <;> decide
  · intro k j act;change Fin 6 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 6 at k;fin_cases k
      all_goals simp [b,io,g,IO.FP.io,ofMemory,uMemory,uInputs,uOffset,uCoefficient,
        uMask,uCoeffMask,uToken,Geometry.request,Request.width,Request.groups,Request.heads] at act ⊢
      all_goals omega
    · intro k j act;change Fin 4 at k;fin_cases k
      all_goals simp [b,io,g,IO.FP.io,ofMemory,uMemory,uOutputs,uInputs,uOffset,uMask,
        uCoeffMask,uToken,Geometry.request,Request.width,Request.groups,Request.heads] at act ⊢
      all_goals omega
    · intro k;exact k.elim0
  · intro k j act;change Fin 6 at k;fin_cases k <;> rfl

#axiomsClean legal_inputs
#axiomsClean uncached_equivalence
#axiomsClean cached_equivalence
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
