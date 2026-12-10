import bench.tritonbench_g.fast_rope_embedding.FPEquiv
import bench.tritonbench_g.fast_rope_embedding.Proofs.AccessSafety
import bench.tritonbench_g.fast_rope_embedding.Proofs.SourcePair
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.FastRopeEmbedding.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RopeEmbedding
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 20000

def prog (row group : Nat) : LaunchProgram := {pids := fun ax => if ax = 0 then row else if ax = 1 then group else 0}

theorem agree (M : Algebra Ext) (r : Request) (QR CR SR : Nat) (backward : Bool) (row group : Nat)
    (allowed : (IO.FP.io r QR CR SR row group).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      ({schedule:=fun _=>[(prog row group).on (KernelInterface.rawSource r QR CR SR backward Bool.true) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io r QR CR SR row group) (fun v=>IO.FP.admissible r QR CR SR row group v∧allowed v) .exactCells)
      ({schedule:=fun _=>[(prog row group).on (FastRopeEmbedding.Kernels.ropeIndexCommuted "Q" "C" "S" QR CR SR
        r.sequence r.dimension r.heads r.block backward) M],observe:=fun _ _=>id} :
        ProgramIO.Implementation (IO.FP.io r QR CR SR row group) (fun v=>IO.FP.admissible r QR CR SR row group v∧allowed v) .exactCells) := by
  intro vals dom b hb s _
  obtain ⟨hlaunch, strideEq, cosineEq, sineEq⟩ := dom.1
  let pp := KernelInterface.rawParameters r QR CR SR Bool.true
  let a := KernelInterface.rawSource r QR CR SR backward Bool.true
  let z := FastRopeEmbedding.Kernels.ropeIndexCommuted "Q" "C" "S" QR CR SR r.sequence r.dimension r.heads r.block backward
  let i := ((prog row group).on a M).initial s
  have hp0 : i.pids 0=row := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters]
  have hp1 : i.pids 1=group := by simp [i,prog,LaunchProgram.on,Invocation.initial,bindRegisters]
  have start : i.pids 1*4≤pp.heads := by
    simpa [pp,hp1,KernelInterface.rawParameters] using Nat.le_of_lt (group_head r group hlaunch.2.2)
  obtain ⟨t,ran,_,frame⟩ := Source.complete_correctness M pp backward i start
  have safe : TraceSafe M b a i := by
    apply SourceSafety.source_safe M pp backward i b start
    · intro j active
      have hj : j.1.val < r.half := active
      simpa [pp,hp0,KernelInterface.rawParameters,sineEq,IO.FP.io,ofMemory,Interface.memory,Interface.read,Interface.inputs]
        using hb.2.1 (2:Fin 3) (⟨j.1.val,hj⟩,()) trivial
    · intro j active
      have hj : j.1.val < r.half := active
      simpa [pp,hp0,KernelInterface.rawParameters,cosineEq,IO.FP.io,ofMemory,Interface.memory,Interface.read,Interface.inputs]
        using hb.2.1 (1:Fin 3) (⟨j.1.val,hj⟩,()) trivial
    · intro h hlo hhi side j active
      have lower : group*4≤h := by simpa [hp1] using hlo
      have upper : h < min (group*4+4) r.heads := by simpa [pp,hp1,KernelInterface.rawParameters] using hhi
      have hh : h < r.heads := lt_of_lt_of_le upper (min_le_right _ _)
      have hj : j.1.val < r.half := active
      have hc : j.1.val+(if side then r.half else 0) < 2*r.half := by cases side <;> simp <;> omega
      have bound := hb.2.1 (0:Fin 3) (⟨h,hh⟩,⟨_,hc⟩,()) ⟨lower,upper⟩
      change r.offset row h (j.1.val+(if side then r.half else 0)) < b "Q" at bound
      simpa [pp,hp0,KernelInterface.rawParameters,Source.offset,Request.offset,Request.half,strideEq,Nat.add_mul,Nat.mul_assoc,Nat.add_assoc] using bound
  have stepEq : FP.Structural.exec M a i=FP.Structural.exec M z i := by
    exact
      SourcePair.source_exec M i "Q" "C" "S" QR CR SR r.sequence r.dimension r.heads r.block backward
  have safeEq : TraceSafe M b a i ↔ TraceSafe M b z i := by
    exact
      SourcePair.source_safe M i b "Q" "C" "S" QR CR SR r.sequence r.dimension r.heads r.block backward
  have runA : FP.Structural.exec M a i=some t := ran
  have runZ : FP.Structural.exec M z i=some t := stepEq.symm.trans runA
  have frame' : (IO.FP.io r QR CR SR row group).Frame vals s t := by
    intro rg off outside
    apply frame rg off
    by_cases hr : rg="Q"
    · right
      intro h hlo hhi side j hj eq
      have upper : h < min (group*4+4) r.heads := by simpa [pp,hp1,KernelInterface.rawParameters] using hhi
      have hh : h < r.heads := lt_of_lt_of_le upper (min_le_right _ _)
      have ha : j.1.val < r.half := hj
      have hc : j.1.val+(if side then r.half else 0) < 2*r.half := by cases side <;> simp <;> omega
      have miss := outside.1 (0:Fin 1) (⟨h,hh⟩,⟨_,hc⟩,()) ⟨by simpa [hp1] using hlo,upper⟩
      have no : off≠r.offset row h (j.1.val+(if side then r.half else 0)) := miss.resolve_left (fun ne=>ne hr)
      exact no (by simpa [Source.offset,pp,hp0,KernelInterface.rawParameters,strideEq,Request.offset,Request.half,Nat.add_mul,Nat.mul_assoc,Nat.add_assoc] using eq)
    · exact Or.inl hr
  refine ⟨⟨safe,fun _ _=>trivial⟩,⟨safeEq.mp safe,fun _ _=>trivial⟩,t,t,?_,?_,?_,frame',frame'⟩
  · change (FP.Structural.exec M a i).bind (fun t=>some t)=some t
    rw [runA];rfl
  · change (FP.Structural.exec M z i).bind (fun t=>some t)=some t
    rw [runZ];rfl
  · intro _ _ _;rfl

specification equivalence (r : Request) (QR CR SR : Nat) (backward : Bool) (row group : Nat) (R : Rules) :
    original r QR CR SR backward row group ≡[R] candidate r QR CR SR backward row group :=
  RoundedKernelPair.of_one_program R.assumptions _ _ rfl (gp:=prog row group) (gq:=prog row group)
    rfl rfl (fun M allowed=>agree M r QR CR SR backward row group allowed)

#axiomsClean equivalence
#axiomsClean agree

/-- A nonempty one-head, two-column request with a table-admitting rounding
and real-valued source cells. -/
theorem legal_inputs :
    let r : Request := ⟨1,1,1,2⟩
    ∃ R : Rounding, AdmitsTable R ∧ ∃ vals : (IO.FP.io r 2 1 1 0 0).Inputs,
      IO.FP.admissible r 2 1 1 0 0 vals ∧ StandardInputs (IO.FP.io r 2 1 1 0 0) vals ∧
      ∃ b s,(IO.FP.io r 2 1 1 0 0).InBounds b vals ∧ (IO.FP.io r 2 1 1 0 0).InputCells vals s := by
  let r : Request := ⟨1,1,1,2⟩
  let io := IO.FP.io r 2 1 1 0 0
  let vals : io.Inputs := fun k _=>defaultValue io.inputs[k].dtype
  let s : State Ext :=
    { mem:=fun _ _=>Cell.mk .real (.fin 0)
      regs:=fun _ _ _=>none
      pids:=fun _=>0
      numPids:=fun _=>1
      undef:=fun d _ _=>defaultValue d }
  let b (rg : RegionName) := if rg∈io.buffers then 2 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,b,s,?_,?_⟩
  · exact ⟨⟨by decide,by decide,by decide⟩,rfl,rfl,rfl⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k
      · change TileIndex [1,2] at j
        simp [b,io,IO.FP.io,ofMemory,Interface.memory,Interface.read,Interface.inputs,Request.offset,Request.half]
        have h := j.1.isLt
        have h' := j.2.1.isLt
        omega
      · change TileIndex [1] at j
        simp [b,io,IO.FP.io,ofMemory,Interface.memory,Interface.read,Interface.inputs,Request.half]
      · change TileIndex [1] at j
        simp [b,io,IO.FP.io,ofMemory,Interface.memory,Interface.read,Interface.inputs,Request.half]
    · intro o j act;change Fin 1 at o;fin_cases o
      change TileIndex [1,2] at j
      simp [b,io,IO.FP.io,ofMemory,Interface.memory,Interface.write,Interface.outputs,Request.offset,Request.half]
      have h := j.1.isLt
      have h' := j.2.1.isLt
      omega
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

#axiomsClean legal_inputs

end
end VeriTile.Bench.Repairs.FastRopeEmbedding.RoundedFP
