import bench.tritonbench_g.layer_norm_fwd.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwd
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 18000
private def f : Flags := ⟨Bool.false,Bool.false,Bool.false,Bool.false,Bool.false,Bool.false,Bool.false,Bool.false,Bool.false,Bool.false⟩
private def reg : Regions := ⟨"x","y","w","b","res","x1","w1","b1","y1","resOut","scale","seed","mask","mean","rstd"⟩
private def stride : Strides := ⟨1,1,1,1,1,1⟩
private def vals : (IO.FP.io f reg stride 1 1).Inputs := fun i _ => defaultValue _
private def bounds (r : RegionName) := if r ∈ (IO.FP.io f reg stride 1 1).buffers then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧
    IO.FP.admissible f reg stride 1 1 vals ∧
    StandardInputs (IO.FP.io f reg stride 1 1) vals ∧
    (IO.FP.io f reg stride 1 1).InBounds bounds vals ∧
    (IO.FP.io f reg stride 1 1).InputCells vals initial ∧
    (launch (quoted f reg stride 1 1 1 0) 1).programs.length=1 := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,?_,?_⟩,?_,?_,?_,rfl⟩
  · intro x hx y hy e
    simp [Domain.readRegion,Domain.writeRegion,f,reg] at hx hy
    rcases hx with rfl|rfl <;> rcases hy with rfl|rfl|rfl <;> contradiction
  · exact ⟨by decide,NativeGeometry.rowSeparated_singleton _ _ _ (by decide),
      fun _=>NativeGeometry.rowSeparated_singleton _ _ _ (by decide),
      fun _=>NativeGeometry.rowSeparated_singleton _ _ _ (by decide)⟩
  · intro i j active
    change Fin 9 at i
    fin_cases i <;> first | exact ⟨0,rfl,by norm_num [standardBound]⟩ | trivial
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      simp [bounds,outside]
    · intro i j active
      change Fin 9 at i
      fin_cases i
      all_goals try
        simp [IO.FP.io,ofMemory,RealInterface.inputActive,f,NativeInterface.inputIndex] at active
      all_goals
        have hj : j.1.val<1 := j.1.isLt
        have ej : j.1.val=0 := by omega
        simp [IO.FP.io,ofMemory,RealInterface.inputAddress,stride,NativeInterface.inputIndex,bounds,reg,ej]
    · intro i j active
      change Fin 7 at i
      fin_cases i
      all_goals try
        simp [IO.FP.io,ofMemory,RealInterface.outputActive,f] at active
      all_goals
        have hj : j.1.val<1 := j.1.isLt
        have ej : j.1.val=0 := by omega
        simp [IO.FP.io,ofMemory,RealInterface.outputAddress,stride,NativeInterface.outputIndex,bounds,reg,ej]
    · intro i; exact i.elim0
  · intro i j active
    change Fin 9 at i
    fin_cases i
    all_goals first | rfl | simp [IO.FP.io,ofMemory,RealInterface.inputActive,f,NativeInterface.inputIndex] at active

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
