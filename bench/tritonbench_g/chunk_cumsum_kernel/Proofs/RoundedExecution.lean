import bench.tritonbench_g.chunk_cumsum_kernel.Proofs.LegacyFPEquiv
import bench.tritonbench_g.chunk_cumsum_kernel.Proofs.SourceSafety

/-! Reuse the legacy loop decomposition and frame proof in the actual Structural algebra, without the legacy withDefaultPrecision wrapper. -/

namespace VeriTile.Bench.Repairs.ChunkCumsumKernel.Actual
open VeriTile Triton FP.Structural FP.ProfiledRewrite FPRow
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 20000
set_option linter.unusedSimpArgs false
/-- All prelude registers are constructed from the actual row PID. -/
theorem prelude {α : Type} [Inhabited α] (o : Ops α)
    (input output : RegionName) (T BT : Nat) (s : State α) :
    ∃ t, run (o.algebra) (parts .fp32 .fp32 input output T BT).before s=some t ∧
      Ready (s.pids 0) t ∧ t.mem=s.mem := by
  simp (config := {maxSteps := 100000}) [parts,chunk_global_cumsum_scalar_kernel_repairedKernel,
    ComputeKernel.surfaceBody,Source.intRange?,run,step,FP.Structural.evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,FPRow.Ops.algebra,ComputeDType.eraseDType,numeric,numericLt,bop,State.setReg,Ready]

/-- Every chunk executes the repair's signed pointer loads, scan, sum, carry and store.
The arbitrary unspecified tail is preserved; only masked output cells change. -/
theorem body {α : Type} [Inhabited α] (o : Ops α)
    (input output : RegionName) (T BT pid : Nat)
    (s : State α) (ready : Ready pid s) (index : Nat) :
    ∃ t, run (o.algebra) (parts .fp32 .fp32 input output T BT).body
        (s.setReg "i_t" .int [] (fun _ => (index : Int)))=some t ∧
      Ready pid t ∧ FPRow.Frame output pid T s t := by
  obtain ⟨hp,hz⟩ := ready
  obtain ⟨carry,hz⟩ := Option.isSome_iff_exists.mp hz
  all_goals
    simp (config := {maxSteps := 300000}) [parts,chunk_global_cumsum_scalar_kernel_repairedKernel,
      ComputeKernel.surfaceBody,Source.intRange?,run,step,FP.Structural.evalExpr,
      evalComputeOp,evalOp_unfold,evalOffsets,FP.Structural.store,Option.bind,FPRow.Ops.algebra,ComputeDType.eraseDType,numeric,numericLt,bop,ofFloat,toFloat,
      TileShape.axisDim,Region.cast,State.setReg,Ready,FPRow.Frame,hp,hz,BlockPtr.inBounds,BlockPtr.address,TileShape.indexToList]
  all_goals
    intro rg off h
    apply State.masked_scatter_frame
    rcases h with hn | hn
    · exact Or.inl hn
    · right
      intro i _ hi
      exact hn (index*BT+i.1.val) hi

/-- Constructive finite source loop, retaining the exact carry register and
arbitrary lane values returned by the local numerical operations. -/
theorem loop {α : Type} [Inhabited α] (o : Ops α)
    (input output : RegionName) (T BT pid cur stop : Nat)
    (s : State α) (ready : Ready pid s) :
    ∃ t, rangeInt (o.algebra) "i_t" cur stop 1 (parts .fp32 .fp32 input output T BT).body s=some t ∧
      Ready pid t ∧ FPRow.Frame output pid T s t := by
  by_cases hlt : cur<stop
  · obtain ⟨mid,hm,hr,hf⟩ := body o input output T BT pid s ready cur
    obtain ⟨t,ht,htr,htf⟩ := loop o input output T BT pid (cur+1) stop mid hr
    refine ⟨t,?_,htr,?_⟩
    · rw [rangeInt,if_neg (by decide : ¬(1:Nat)=0),if_pos (by exact_mod_cast hlt),hm]
      exact ht
    · intro rg off hn
      exact (htf rg off hn).trans (hf rg off hn)
  · refine ⟨s,?_,ready,fun _ _ _ => rfl⟩
    rw [rangeInt,if_neg (by decide : ¬(1:Nat)=0),if_neg (by exact_mod_cast hlt)]
termination_by stop-cur
 decreasing_by omega

/-- The complete repair body succeeds for every source memory and
storage branch. No whole-kernel success or numerical equality is a premise. -/
theorem complete {α : Type} [Inhabited α] (o : Ops α)
    (input output : RegionName) (T BT : Nat) (s : State α) :
    ∃ t, FP.Structural.exec (o.algebra) (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T BT) s=some t ∧
      FPRow.Frame output (s.pids 0) T s t := by
  obtain ⟨initial,hpre,hready,hmem⟩ := prelude o input output T BT s
  obtain ⟨final,hl,_,hf⟩ := loop o input output T BT (s.pids 0)
    0 ((T+BT-1)/BT) initial hready
  refine ⟨final,?_,?_⟩
  · change run (o.algebra) (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T BT).surfaceBody s=some final
    rw [split_source .fp32 .fp32,run_append,hpre]
    simp only [Option.bind_some,run]
    have step_eq : step (o.algebra)
        (.forRangeInt "i_t" (parts .fp32 .fp32 input output T BT).start
          (parts .fp32 .fp32 input output T BT).stop (parts .fp32 .fp32 input output T BT).stride
          (parts .fp32 .fp32 input output T BT).body) initial=some final := by
      simp only [step]
      change rangeInt (o.algebra) "i_t" 0 (((T+BT-1)/BT : Nat) : Int) 1
        (parts .fp32 .fp32 input output T BT).body initial=some final
      exact hl
    rw [step_eq]
    rfl
  · intro rg off hn
    rw [hf rg off hn,hmem]

#axiomsClean prelude
#axiomsClean body
#axiomsClean loop
#axiomsClean complete
end
end VeriTile.Bench.Repairs.ChunkCumsumKernel.Actual
