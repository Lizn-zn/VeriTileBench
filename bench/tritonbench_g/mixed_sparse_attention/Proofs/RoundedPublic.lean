import bench.tritonbench_g.mixed_sparse_attention.Proofs.RoundedPublicDomain
import bench.support.FP.Rounded.LaunchPermutation
namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Whole002 Source Whole Checked
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000

def pg (c : Config) (p : Program) : LaunchProgram :=
  {pids:=ids p,numPids:=some (dimensions (grid c)),clearRegisters:=Bool.true}

def decodeProgram (p : LaunchProgram) : Program := (p.pids 0,p.pids 1,p.pids 2)
theorem pg_inverse (c : Config) : Function.LeftInverse decodeProgram (pg c) := by intro p; rcases p with ⟨a,b,d⟩;rfl

theorem left_serial (r : Rounding) (plans : Plans) (c : Config) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization (launches (kernel c) c) xs) : ∃ work : List Program,work.Perm (programs (grid c)) ∧
      runs xs r plans=work.map (KernelIO.invocation (model r plans) (engine r plans) c) := by
  obtain ⟨work,perm,eq⟩ := serialization_mapped (kernel c) (programs (grid c)) (pg c) decodeProgram (pg_inverse c) xs h
  refine ⟨work,perm,?_⟩
  rw [runs_eq_runsOn,eq]
  simp only [runsOn,List.map_map,Function.comp_def]
  apply List.map_congr_left
  intro p hp
  simp [KernelIO.invocation,backend_same,pg,LaunchProgram.on,model]

theorem right_serial (r : Rounding) (plans : Plans) (c : Config) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization (launches (FusedMask.kernel c) c) xs) : ∃ work : List Program,work.Perm (programs (grid c)) ∧
      runs xs r plans=work.map (FusedMask.invocation (model r plans) (engine r plans) c) := by
  obtain ⟨work,perm,eq⟩ := serialization_mapped (FusedMask.kernel c) (programs (grid c)) (pg c) decodeProgram (pg_inverse c) xs h
  refine ⟨work,perm,?_⟩
  rw [runs_eq_runsOn,eq]
  simp only [runsOn,List.map_map,Function.comp_def]
  apply List.map_congr_left
  intro p hp
  simp [FusedMask.invocation,KernelIO.invocation,backend_same,pg,LaunchProgram.on,model]

theorem complete (c : Config) (caps : Fin (KernelIO.inputs c).length→Nat) (R : Rules) : original c caps ≡[R] candidate c caps := by
  apply RoundedKernelPair.of_equivalent R (p:=original c caps) (q:=candidate c caps) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  obtain ⟨left,lp,lx⟩:=left_serial r plans c xs hx
  obtain ⟨right,rp,ry⟩:=right_serial r plans c ys hy
  obtain ⟨cap,domain,sep,layout,hbm,hbn⟩:=adm
  rw [lx,ry]
  by_cases hh : 0<c.H
  · by_cases ht : 0<c.T
    · let arr:=arrays c caps vals
      let actual := readArrays c s
      have same i off h := within c caps vals s cells i off (cap i off h)
      have lengths := lengths_eq c arr actual hbm hh ht same
      have act (j : TileIndex [c.Z*c.H,c.T,c.BD]) := active_eq c arr actual hbm hh ht same j
      have dom : KernelIO.domain c actual := by
        intro batch hb
        rw [lengths batch hb]
        exact domain batch hb
      have input := actual_reads c s
      let M := model r plans
      let D := engine r plans
      have hbL := old_bounds c caps vals bounds hb ⟨cap,domain,sep,layout,hbm,hbn⟩ s cells M D left hh ht
      have hbR := old_bounds c caps vals bounds hb ⟨cap,domain,sep,layout,hbm,hbn⟩ s cells M D right hh ht
      obtain ⟨safeL,a,ar,ra,fa⟩ := KernelIO.whole M D c sep layout hbm hbn left lp actual dom s input
      obtain ⟨safeR,b,br,rb,fb⟩ := KernelIO.whole M D c sep layout hbm hbn right rp actual dom s input
      have frame (work : List Program) (t : State Ext) (f : (KernelIO.io M D c work).Frame actual s t) :
          (IO.FP.io c caps).Frame vals s t := by
        intro reg off outside
        apply f
        constructor
        · intro o j live
          have ho : o=(0:Fin 1) := Fin.eq_zero o
          subst o
          have h : KernelIO.active c actual j := live
          have hj : KernelIO.active c arr j := (act j) ▸ h
          exact outside.1 (0:Fin 1) j hj
        · intro i;exact i.elim0
      refine ⟨safeL bounds hbL,FusedMask.schedule_safe M D c right bounds s (safeR bounds hbR),a,b,ar,?_ ,?_,frame left a fa,frame right b fb⟩
      · exact (FusedMask.schedule_run M D c right s).symm.trans br
      · intro o j live
        have ho : o=(0:Fin 1) := Fin.eq_zero o
        subst o
        let q:=KernelIO.coordinate c j
        have active : KernelGrid.live c s q := by
          have hj : KernelIO.active c actual j := (act j) ▸ live
          exact hj
        have oldA:=ra.output q active
        have oldB:=rb.output q active
        change mapCell id (a.mem c.out (Raw.offset q))=mapCell id (b.mem c.out (Raw.offset q))
        rw [oldA,oldB]
    · have he : c.T=0:=by omega
      have jobs := KernelGrid.no_programs c hbm (Or.inr he)
      rw [jobs] at lp rp
      have l : left=[]:=List.perm_nil.mp lp
      have rr : right=[]:=List.perm_nil.mp rp
      subst left;subst right
      refine ⟨trivial,trivial,s,s,rfl,rfl,fun _ _ _=>rfl,?_,?_⟩ <;> intro _ _ _ <;> rfl
  · have he : c.H=0:=by omega
    have jobs : programs (grid c)=[] := by simp [programs,grid,he]
    rw [jobs] at lp rp
    have l : left=[]:=List.perm_nil.mp lp
    have rr : right=[]:=List.perm_nil.mp rp
    subst left;subst right
    refine ⟨trivial,trivial,s,s,rfl,rfl,fun _ _ _=>rfl,?_,?_⟩ <;> intro _ _ _ <;> rfl
#axiomsClean complete
end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
