import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.LegacyFPEquiv
import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.RoundedLoop
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

specification equivalence (h : Call) (c : Config) (row : Fin (h.B*h.H)) (R : Rules) :
    original h c row ≡[R] candidate h c row := by
  apply RoundedKernelPair.of_equivalent R (p:=original h c row) (q:=candidate h c row) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a := Kernels.chunk_global_reversed_cumsum_scalar_kernel h c
  let z := Kernels.chunk_global_reversed_cumsum_scalar_kernel_index_commutedKernel h c
  let g : LaunchProgram := {pids:=fun _=>row.val,setPids:=fun ax=>decide (ax=0)}
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=model r plans
  let i := (g.on a M).initial s
  have hr : i.pids 0=row.val := rfl
  have read (t : Nat) (ht : t<h.T) : h.inputStrides.address h.H row.val t<bounds h.input :=
    hb.2.1 (0:Fin 1) (0,⟨t,ht⟩,()) trivial
  have write (t : Nat) (ht : t<h.T) : h.outputStrides.address h.H row.val t<bounds h.output :=
    hb.2.2.1 (0:Fin 1) (0,⟨t,ht⟩,()) trivial
  obtain ⟨t,ran,safe,fr⟩:=kernel_complete r plans h c row.val i hr bounds read write
  have frame : (IO.FP.io h c row).Frame vals s t := by
    intro rg off outside
    symm
    apply fr
    rintro ⟨r',time,ht,eq⟩
    exact (outside.1 (0:Fin 1) (0,⟨time,ht⟩,()) trivial).elim (fun ne=>ne r') (fun ne=>ne eq)
  refine ⟨⟨safe,fun _ _=>trivial⟩,
    ⟨(source_safe_pair M h c bounds i).mp safe,fun _ _=>trivial⟩,t,t,?_,?_,fun _ _ _=>rfl,frame,frame⟩
  · change (FP.Structural.exec M a i).bind some=some t
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ran
  · change (FP.Structural.exec M z i).bind some=some t
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ((Rewrite.whole_state M h c i).symm.trans ran)

theorem legal_inputs :
    let h : Call := ⟨1,1,1,"X","Y",⟨1,1,1⟩,⟨1,1,1⟩,.fp32,.fp32⟩
    let c : Config := ⟨16,2⟩
    let row : Fin (h.B*h.H) := ⟨0,by decide⟩
    let io := IO.FP.io h c row
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible h c row vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let h : Call := ⟨1,1,1,"X","Y",⟨1,1,1⟩,⟨1,1,1⟩,.fp32,.fp32⟩
  let c : Config := ⟨16,2⟩
  let row : Fin (h.B*h.H) := ⟨0,by decide⟩
  let io:=IO.FP.io h c row
  let vals:io.Inputs:=fun i _=>defaultValue io.inputs[i].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .fp32 (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 1 at k;fin_cases k
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hk=>if_neg hk,?_,?_,?_⟩
    · intro k j act;change Fin 1 at k;fin_cases k
      change TileIndex [1,1] at j
      have j0 : j.2.1.val=0 := by omega
      change h.inputStrides.address h.H row.val j.2.1.val < b h.input
      rw [j0]
      decide
    · intro k j act;change Fin 1 at k;fin_cases k
      change TileIndex [1,1] at j
      have j0 : j.2.1.val=0 := by omega
      change h.outputStrides.address h.H row.val j.2.1.val < b h.output
      rw [j0]
      decide
    · intro k;exact k.elim0
  · intro k j act;change Fin 1 at k;fin_cases k;rfl

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
