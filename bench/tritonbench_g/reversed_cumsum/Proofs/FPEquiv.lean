import bench.tritonbench_g.reversed_cumsum.Proofs.RoundedLoop
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

private theorem lane_div (h : Call) (t : Fin h.T) (j : Fin BS) :
    (Interface.lane h t j).val/BS=t.val := by
  simp only [Interface.lane]
  have hj:=j.isLt
  dsimp [BS] at *
  omega

private theorem lane_mod (h : Call) (t : Fin h.T) (j : Fin BS) :
    (Interface.lane h t j).val%BS=j.val := by
  simp [Interface.lane,Nat.add_mod,Nat.mod_eq_of_lt j.isLt]

specification equivalence (h : Call) (c : Config) (p : Geometry.Program h) (R : Rules) :
    original h c p ≡[R] candidate h c p := by
  apply RoundedKernelPair.of_equivalent R (p:=original h c p) (q:=candidate h c p) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a:=Kernels.chunk_global_reversed_cumsum_vector_kernel h c
  let z:=Kernels.chunk_global_reversed_cumsum_vector_kernel_compare_rightKernel h c
  let g : LaunchProgram := {pids:=fun ax=>if ax=0 then p.2.val else p.1.val,setPids:=fun ax=>decide (ax=0 ∨ ax=1)}
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=model r plans
  let i := (g.on a M).initial s
  have hr : i.pids 1=p.1.val := rfl
  have hf : i.pids 0=p.2.val := rfl
  have read (t : Nat) (j : Fin BS) (ht:t<h.T) (hs:p.2.val*BS+j.val<h.S) :
      Geometry.address h p.1.val t (p.2.val*BS+j.val)<bounds h.input := by
    have h' := hb.2.1 (0:Fin 1) (0,Interface.lane h ⟨t,ht⟩ j,()) (by
      change p.2.val*BS+(Interface.lane h ⟨t,ht⟩ j).val%BS<h.S
      rw [lane_mod];exact hs)
    change Geometry.address h p.1.val ((Interface.lane h ⟨t,ht⟩ j).val/BS)
      (p.2.val*BS+(Interface.lane h ⟨t,ht⟩ j).val%BS)<bounds h.input at h'
    simpa only [lane_div,lane_mod] using h'
  have write (t : Nat) (j : Fin BS) (ht:t<h.T) (hs:p.2.val*BS+j.val<h.S) :
      Geometry.address h p.1.val t (p.2.val*BS+j.val)<bounds h.output := by
    have h' := hb.2.2.1 (0:Fin 1) (0,Interface.lane h ⟨t,ht⟩ j,()) (by
      change p.2.val*BS+(Interface.lane h ⟨t,ht⟩ j).val%BS<h.S
      rw [lane_mod];exact hs)
    change Geometry.address h p.1.val ((Interface.lane h ⟨t,ht⟩ j).val/BS)
      (p.2.val*BS+(Interface.lane h ⟨t,ht⟩ j).val%BS)<bounds h.output at h'
    simpa only [lane_div,lane_mod] using h'
  obtain ⟨t,ran,safe,fr⟩:=kernel_complete r plans h c p.1.val p.2.val i hr hf bounds read write
  have frame : (IO.FP.io h c p).Frame vals s t := by
    intro rg off outside
    symm
    apply fr
    by_cases neq : rg≠h.output
    · exact Or.inl neq
    · right
      intro time j ht hs eq
      have h' := outside.1 (0:Fin 1) (0,Interface.lane h ⟨time,ht⟩ j,()) (by
        change p.2.val*BS+(Interface.lane h ⟨time,ht⟩ j).val%BS<h.S
        rw [lane_mod];exact hs)
      change rg≠h.output ∨ off≠Geometry.address h p.1.val ((Interface.lane h ⟨time,ht⟩ j).val/BS)
        (p.2.val*BS+(Interface.lane h ⟨time,ht⟩ j).val%BS) at h'
      rw [lane_div,lane_mod] at h'
      exact h'.elim neq (fun ne=>ne eq)
  refine ⟨⟨safe,fun _ _=>trivial⟩,
    ⟨(source_safe_pair M h c bounds i).mp safe,fun _ _=>trivial⟩,t,t,?_,?_,fun _ _ _=>rfl,frame,frame⟩
  · change (FP.Structural.exec M a i).bind some=some t
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ran
  · change (FP.Structural.exec M z i).bind some=some t
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ((Rewrite.whole_state M h c i).symm.trans ran)

theorem legal_inputs :
    let h:Call:=⟨1,1,1,1,"X","Y",.fp32,.fp32⟩
    let c:Config:=⟨16,2⟩
    let p:Geometry.Program h:=⟨⟨0,by decide⟩,⟨0,by decide⟩⟩
    let io:=IO.FP.io h c p
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible h c p vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let h:Call:=⟨1,1,1,1,"X","Y",.fp32,.fp32⟩
  let c:Config:=⟨16,2⟩
  let p:Geometry.Program h:=⟨⟨0,by decide⟩,⟨0,by decide⟩⟩
  let io:=IO.FP.io h c p
  let vals:io.Inputs:=fun i _=>defaultValue io.inputs[i].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .fp32 (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg:RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 1 at k;fin_cases k
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hk=>if_neg hk,?_,?_,?_⟩
    · intro k j act;change Fin 1 at k;fin_cases k
      change TileIndex [1,32] at j
      have hact : (0:Nat)*BS+j.2.1.val%BS<h.S := act
      have hgoal : Geometry.address h 0 (j.2.1.val/BS) (0*BS+j.2.1.val%BS)<1 := by
        have hj:=j.2.1.isLt
        simp [Geometry.address,h,BS] at *
        omega
      exact hgoal
    · intro k j act;change Fin 1 at k;fin_cases k
      change TileIndex [1,32] at j
      have hact : (0:Nat)*BS+j.2.1.val%BS<h.S := act
      have hgoal : Geometry.address h 0 (j.2.1.val/BS) (0*BS+j.2.1.val%BS)<1 := by
        have hj:=j.2.1.isLt
        simp [Geometry.address,h,BS] at *
        omega
      exact hgoal
    · intro k;exact k.elim0
  · intro k j act;change Fin 1 at k;fin_cases k;rfl

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
