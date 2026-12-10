import bench.tritonbench_g.softmax_triton3.Proofs.LegacyFPEquiv
import bench.tritonbench_g.softmax_triton3.Proofs.RoundedMemory
import bench.tritonbench_g.softmax_triton3.Proofs.RoundedSafety
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.SoftmaxTriton2.GuardedReciprocal
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000

def prog (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool) (p : Nat) : LaunchProgram :=
  programOf (Pair.invocation Exact.back (sourceProgram out inp mask stride n B hasMask p))

specification equivalence (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool) (p : Nat) (R : Rules) :
    original out inp mask stride n B hasMask p ≡[R] candidate out inp mask stride n B hasMask p := by
  apply RoundedKernelPair.of_equivalent R (p:=original out inp mask stride n B hasMask p)
    (q:=candidate out inp mask stride n B hasMask p) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a:=softmax_kernel out inp mask stride n B hasMask
  let z:=guarded_reciprocal_kernel out inp mask stride n B hasMask
  let g:=prog out inp mask stride n B hasMask p
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=model r plans
  let i:= (g.on a M).initial s
  have hp : i.pids 0=p := by simp [i,g,prog,programOf,Pair.invocation,sourceProgram,LaunchProgram.on,Invocation.initial,bindRegisters]
  have readBounds (j : Fin B) (hj : j.val<n) : i.pids 0*stride+j.val<bounds inp := by
    rw [hp]
    exact hb.2.1 (0:Fin 2) (j,()) hj
  have maskBounds (hm : hasMask=Bool.true) (j : Fin B) (hj : j.val<n) : i.pids 0*stride+j.val<bounds mask := by
    rw [hp]
    exact hb.2.1 (1:Fin 2) (j,()) ⟨hj,hm⟩
  have writeBounds (j : Fin B) (hj : j.val<n) : i.pids 0*stride+j.val<bounds out := by
    rw [hp]
    exact hb.2.2.1 (0:Fin 1) (j,()) hj
  let u:=actualOriginal M out inp mask stride n B hasMask adm.1 i
  let v:=actualCandidate r plans out inp mask stride n B hasMask adm.1 i
  have same : u.val.mem=v.val.mem := row_memory r plans ok out inp mask stride n B hasMask adm.1 adm.2 i
  have frame : (IO.FP.io out inp mask stride n B hasMask p).Frame vals s u.val := by
    intro rg off outside
    apply original_frame M out inp mask stride n B hasMask adm.1 i rg off
    intro j hj hit
    rw [hp] at hit
    have miss := outside.1 (0:Fin 1) (j,()) hj
    exact miss.elim (fun no=>no hit.1.symm) (fun no=>no hit.2.symm)
  refine ⟨⟨original_safe M out inp mask stride n B hasMask adm.1 bounds i readBounds maskBounds writeBounds,fun _ _=>trivial⟩,
    ⟨candidate_safe r plans out inp mask stride n B hasMask adm.1 bounds i readBounds maskBounds writeBounds,fun _ _=>trivial⟩,
    u.val,v.val,?_,?_,?_,frame,?_⟩
  · change (FP.Structural.exec M a i).bind some=some u.val
    have e : FP.Structural.exec M a i=some u.val := u.property
    exact congrArg (fun x : Option (State Ext)=>x.bind some) e
  · change (FP.Structural.exec M z i).bind some=some v.val
    have e : FP.Structural.exec M z i=some v.val := v.property
    exact congrArg (fun x : Option (State Ext)=>x.bind some) e
  · intro o j active
    change mapCell id (u.val.mem _ _) = mapCell id (v.val.mem _ _)
    rw [same]
  · intro rg off outside
    rw [←same]
    exact frame rg off outside

theorem legal_inputs :
    let io:=IO.FP.io "Y" "X" "Mask" 1 1 1 Bool.true 0
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible "Y" "X" "Mask" 1 1 1 Bool.true 0 vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let io:=IO.FP.io "Y" "X" "Mask" 1 1 1 Bool.true 0
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨by decide,by decide⟩,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 2 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 2 at k;fin_cases k <;> change TileIndex [1] at j
      all_goals
        simpa [b,io,IO.FP.io,windows,Pair.sourceIO,sourceProgram,Fin.cases, Fin.induction, Fin.induction.go] using j.1.isLt
    · intro k j act;change Fin 1 at k;fin_cases k
      change TileIndex [1] at j
      simpa [b,io,IO.FP.io,windows,Pair.sourceIO,sourceProgram] using j.1.isLt
    · intro k;exact k.elim0
  · intro k j act;change Fin 2 at k;fin_cases k <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
