import bench.tritonbench_g.fast_layernorm.Proofs.LegacyFPEquiv
import bench.tritonbench_g.fast_layernorm.Proofs.RoundedFrame
import bench.tritonbench_g.fast_layernorm.Proofs.RoundedRowSafety
import bench.tritonbench_g.fast_layernorm.Proofs.RoundedAffineCandidateSafety
import bench.tritonbench_g.fast_layernorm.Proofs.RoundedAffineOriginalSafety
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelOutputs Interface IOPair
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

def prog (k : ComputeKernel) (pid : Nat) : LaunchProgram :=
  programOf (Interface.invocation Exact.back k pid)

theorem forward_equivalence (R : Rules) (N B pid : Nat) (eps : ℝ) (bias : Bool) :
    original (.forward N B pid eps bias) ≡[R] candidate (.forward N B pid eps bias) := by
  apply RoundedKernelPair.of_equivalent R (p:=original (.forward N B pid eps bias)) (q:=candidate (.forward N B pid eps bias)) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a := SourcePair.forward Bool.false N B eps bias
  let z := SourcePair.forward Bool.true N B eps bias
  let g := prog a pid
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M := RoundedKernelPair.backend r plans
  let i := (g.on a M).initial s
  have hp : i.pids 0=pid := by simp [i,g,prog,programOf,Interface.invocation,LaunchProgram.on,Invocation.initial,bindRegisters]
  have rx (j : Fin B) (hj : j.val<N) : i.pids 0*N+j.val<bounds "x" := by rw [hp]; exact hb.2.1 (0:Fin 3) (j,()) hj
  have rw' (j : Fin B) (hj : j.val<N) : j.val<bounds "w" := hb.2.1 (1:Fin 3) (j,()) hj
  have rb (hh : bias=Bool.true) (j : Fin B) (hj : j.val<N) : j.val<bounds "b" := hb.2.1 (2:Fin 3) (j,()) ⟨hh,hj⟩
  have wy (j : Fin B) (hj : j.val<N) : i.pids 0*N+j.val<bounds "y" := by rw [hp]; exact hb.2.2.1 (0:Fin 3) (j,()) hj
  have wr : i.pids 0<bounds "r" := by rw [hp]; exact hb.2.2.1 (1:Fin 3) () trivial
  have wm : i.pids 0<bounds "mu" := by rw [hp]; exact hb.2.2.1 (2:Fin 3) () trivial
  have sa : TraceSafe M bounds a i := forward M N B eps bias i bounds rx rw' rb wy wr wm
  have sz := (SourcePair.forward_safe M i bounds N B eps bias).mp sa
  obtain ⟨u,ran,_,_,_,_,frame⟩ := forward_complete r plans N B eps bias i
  have rz := (SourcePair.forward_exec M i N B eps bias).symm.trans ran
  have frm : (IO.FP.io (.forward N B pid eps bias)).Frame vals s u := by
    intro rg off outside
    apply frame rg off
    rw [hp]
    intro hit
    rcases hit with ⟨rg',j,hj,hof⟩|⟨rg',hof⟩|⟨rg',hof⟩
    · exact (outside.1 (0:Fin 3) (j,()) hj).elim (fun no=>no rg') (fun no=>no hof)
    · exact (outside.1 (1:Fin 3) () trivial).elim (fun no=>no rg') (fun no=>no hof)
    · exact (outside.1 (2:Fin 3) () trivial).elim (fun no=>no rg') (fun no=>no hof)
  refine ⟨⟨sa,fun _ _=>trivial⟩,⟨sz,fun _ _=>trivial⟩,u,u,?_,?_,fun _ _ _=>rfl,frm,frm⟩
  · change (FP.Structural.exec M a i).bind some=some u
    rw [show FP.Structural.exec M a i=some u from ran]; rfl
  · change (FP.Structural.exec M z i).bind some=some u
    rw [rz]; rfl

theorem backward_equivalence (R : Rules) (N B pid : Nat) :
    original (.backward N B pid) ≡[R] candidate (.backward N B pid) := by
  apply RoundedKernelPair.of_equivalent R (p:=original (.backward N B pid)) (q:=candidate (.backward N B pid)) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a := SourcePair.backward Bool.false N B
  let z := SourcePair.backward Bool.true N B
  let g := prog a pid
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M := RoundedKernelPair.backend r plans
  let i := (g.on a M).initial s
  have hp : i.pids 0=pid := by simp [i,g,prog,programOf,Interface.invocation,LaunchProgram.on,Invocation.initial,bindRegisters]
  have rx (j : Fin B) (hj : j.val<N) : i.pids 0*N+j.val<bounds "x" := by rw [hp]; exact hb.2.1 (0:Fin 5) (j,()) hj
  have rd (j : Fin B) (hj : j.val<N) : i.pids 0*N+j.val<bounds "dy" := by rw [hp]; exact hb.2.1 (1:Fin 5) (j,()) hj
  have rw' (j : Fin B) (hj : j.val<N) : j.val<bounds "w" := hb.2.1 (2:Fin 5) (j,()) hj
  have wx (j : Fin B) (hj : j.val<N) : i.pids 0*N+j.val<bounds "dx" := by rw [hp]; exact hb.2.2.1 (0:Fin 1) (j,()) hj
  have rr : i.pids 0<bounds "r" := by rw [hp]; exact hb.2.1 (4:Fin 5) () trivial
  have rm : i.pids 0<bounds "mu" := by rw [hp]; exact hb.2.1 (3:Fin 5) () trivial
  have sa : TraceSafe M bounds a i := backward M N B i bounds rx rd rw' wx rr rm
  have sz := (SourcePair.backward_safe M i bounds N B).mp sa
  obtain ⟨u,ran,_,_,frame⟩ := backward_complete r plans N B i
  have rz := (SourcePair.backward_exec M i N B).symm.trans ran
  have frm : (IO.FP.io (.backward N B pid)).Frame vals s u := by
    intro rg off outside
    apply frame rg off
    rw [hp]
    rintro ⟨rg',j,hj,hof⟩
    exact (outside.1 (0:Fin 1) (j,()) hj).elim (fun no=>no rg') (fun no=>no hof)
  refine ⟨⟨sa,fun _ _=>trivial⟩,⟨sz,fun _ _=>trivial⟩,u,u,?_,?_,fun _ _ _=>rfl,frm,frm⟩
  · change (FP.Structural.exec M a i).bind some=some u
    rw [show FP.Structural.exec M a i=some u from ran]; rfl
  · change (FP.Structural.exec M z i).bind some=some u
    rw [rz]; rfl

theorem affine_equivalence (R : Rules) (rows N wc bc pid : Nat) (bias : Bool) :
    original (.affine rows N wc bc pid bias) ≡[R] candidate (.affine rows N wc bc pid bias) := by
  apply RoundedKernelPair.of_equivalent R (p:=original (.affine rows N wc bc pid bias)) (q:=candidate (.affine rows N wc bc pid bias)) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a := AffineOriginal.kernel rows N wc bc bias
  let z := AffineCandidate.kernel rows N wc bc bias
  let g := prog a pid
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M := RoundedKernelPair.backend r plans
  let i := (g.on a M).initial s
  have hp : i.pids 0=pid := by simp [i,g,prog,programOf,Interface.invocation,LaunchProgram.on,Invocation.initial,bindRegisters]
  have rx (row : Nat) (hrow : row < rows) (j : Fin 128) (hj : i.pids 0*128+j.val<N) :
      row*N+(i.pids 0*128+j.val)<bounds "x" := by rw [hp] at *; exact hb.2.1 (0:Fin 4) (⟨row,hrow⟩,j,()) hj
  have rd (row : Nat) (hrow : row < rows) (j : Fin 128) (hj : i.pids 0*128+j.val<N) :
      row*N+(i.pids 0*128+j.val)<bounds "dy" := by rw [hp] at *; exact hb.2.1 (1:Fin 4) (⟨row,hrow⟩,j,()) hj
  have rr (row : Nat) (hrow : row < rows) : row<bounds "r" := hb.2.1 (3:Fin 4) (⟨row,hrow⟩,()) trivial
  have rm (row : Nat) (hrow : row < rows) : row<bounds "mu" := hb.2.1 (2:Fin 4) (⟨row,hrow⟩,()) trivial
  have wd (j : Fin 128) (hj : i.pids 0*128+j.val<wc) : i.pids 0*128+j.val<bounds "dw" := by
    rw [hp] at *; exact hb.2.2.1 (0:Fin 2) (j,()) hj
  have wb (hh : bias=Bool.true) (j : Fin 128) (hj : i.pids 0*128+j.val<bc) : i.pids 0*128+j.val<bounds "db" := by
    rw [hp] at *; exact hb.2.2.1 (1:Fin 2) (j,()) ⟨hh,hj⟩
  have sa := AffineOriginalSafety.affine r plans rows N wc bc bias i bounds rx rd rr rm wd wb
  have sz := AffineCandidateSafety.affine r plans rows N wc bc bias i bounds rx rd rr rm wd wb
  obtain ⟨u,ran,mem,_,_,frame⟩ := affine_complete r plans rows N wc bc bias i
  obtain ⟨v,rz,mz⟩ := AffineCandidate.source_memory r plans rows N wc bc bias i
  have same : u.mem=v.mem := mem.trans mz.symm
  have frm : (IO.FP.io (.affine rows N wc bc pid bias)).Frame vals s u := by
    intro rg off outside
    apply frame rg off
    rw [hp]
    rintro (⟨rg',j,hj,hof⟩|⟨bias',rg',j,hj,hof⟩)
    · exact (outside.1 (0:Fin 2) (j,()) hj).elim (fun no=>no rg') (fun no=>no hof)
    · exact (outside.1 (1:Fin 2) (j,()) ⟨bias',hj⟩).elim (fun no=>no rg') (fun no=>no hof)
  refine ⟨⟨sa,fun _ _=>trivial⟩,⟨sz,fun _ _=>trivial⟩,u,v,?_,?_,?_,frm,?_⟩
  · change (FP.Structural.exec M a i).bind some=some u
    rw [show FP.Structural.exec M a i=some u from ran]; rfl
  · change (FP.Structural.exec M z i).bind some=some v
    rw [rz]; rfl
  · intro o j active
    change mapCell id (u.mem _ _) = mapCell id (v.mem _ _)
    rw [same]
  · intro rg off outside
    rw [←same]
    exact frm rg off outside

specification equivalence (stage : Stage) (R : Rules) : original stage ≡[R] candidate stage := by
  cases stage with
  | forward N B pid eps bias => exact forward_equivalence R N B pid eps bias
  | backward N B pid => exact backward_equivalence R N B pid
  | affine rows N wc bc pid bias => exact affine_equivalence R rows N wc bc pid bias

theorem legal_inputs :
    let stage := Stage.forward 1 1 0 1 Bool.true
    let io := IO.FP.io stage
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible stage vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let stage := Stage.forward 1 1 0 1 Bool.true
  let io := IO.FP.io stage
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k <;>
        simp [b,io,stage,IO.FP.io,windows,IOPair.io,forwardIO,forwardInputs,forwardRead]
    · intro k j act;change Fin 3 at k;fin_cases k <;>
        simp [b,io,stage,IO.FP.io,windows,IOPair.io,forwardIO,forwardOutputs,forwardWrite]
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

#axiomsClean legal_inputs
#axiomsClean forward_equivalence
#axiomsClean backward_equivalence
#axiomsClean affine_equivalence
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
