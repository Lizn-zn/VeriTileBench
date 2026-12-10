import bench.tritonbench_g.batched_vecmat_mult.Proofs.RoundedExecution
import bench.support.FP.KernelReplay

namespace VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BatchedVecmatMult
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

def expectedMemory (r : Rounding) (plans : Plans)
    (p : Parameters) (s : State Ext) : RegionName → Nat → Cell Ext :=
  (TileShape.allIndices [p.BM,p.BN]).foldl (fun mem i =>
    fun reg o => if reg = p.output ∧ o = outputOffset p s i then
      .mk .fp32 (resultValue r plans p s i) else mem reg o) s.mem

def Outside (p : Parameters) (s : State Ext) (r : RegionName) (o : Nat) : Prop :=
  r ≠ p.output ∨ ∀ i : TileIndex [p.BM,p.BN], o ≠ outputOffset p s i

theorem expectedMemory_frame (r : Rounding) (plans : Plans)
    (p : Parameters) (s : State Ext) (reg : RegionName) (o : Nat) (h : Outside p s reg o) :
    expectedMemory r plans p s reg o = s.mem reg o := by
  have aux : ∀ (xs : List (TileIndex [p.BM,p.BN])) (acc : RegionName → Nat → Cell Ext),
      xs.foldl (fun mem i => fun reg o => if reg = p.output ∧ o = outputOffset p s i then
        .mk .fp32 (resultValue r plans p s i) else mem reg o) acc reg o = acc reg o := by
    intro xs
    induction xs with
    | nil => intro acc; rfl
    | cons i xs ih =>
      intro acc
      rw [List.foldl_cons, ih]
      have hn : ¬ (reg = p.output ∧ o = outputOffset p s i) := by
        intro he
        rcases h with hr | ho
        · exact hr he.1
        · exact ho i he.2
      exact if_neg hn
  exact aux _ _

theorem loop_correct (r : Rounding) (plans : Plans) (v : Bool)
    (p : Parameters) (initial : State Ext) (fuel c : Nat) (current : State Ext)
    (hle : c ≤ p.K / p.BK) (hbound : p.K / p.BK - c ≤ fuel)
    (h : Invariant r plans p initial c current) :
    ∃ final, FP.Structural.rangeInt (model r plans) "k_index" (c:Int) ((p.K / p.BK:Nat):Int) 1
      (body v p) current = some final ∧ Invariant r plans p initial (p.K / p.BK) final := by
  induction fuel generalizing c current with
  | zero =>
    have he : c = p.K / p.BK := by omega
    subst c
    refine ⟨current, ?_, h⟩
    rw [FP.Structural.rangeInt]
    simp
  | succ fuel ih =>
    by_cases hc : c < p.K / p.BK
    · let next := bodyExecution r plans v p initial current c h
      obtain ⟨final, he, hf⟩ := ih (c+1) next.val (by omega) (by omega)
        (bodyInvariant r plans v p initial current c h)
      refine ⟨final, ?_, hf⟩
      rw [FP.Structural.rangeInt, if_neg (by decide), if_pos (by exact_mod_cast hc), next.property]
      simpa only [Int.natCast_add,Int.natCast_one] using he
    · have he : c = p.K / p.BK := by omega
      subst c
      refine ⟨current, ?_, h⟩
      rw [FP.Structural.rangeInt]
      simp

def tailExecution (r : Rounding) (plans : Plans)
    (p : Parameters) (initial current : State Ext)
    (h : Invariant r plans p initial (p.K / p.BK) current) :
    {t : State Ext // run (model r plans) (tail p) current = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [tail, source, TypedSource.original, VeriTile.Bench.Repairs.BatchedVecmatMult.batched_vecmat_kernel, ComputeKernel.surfaceBody,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
    store, h.offsets, h.carry, Region.cast]
  rfl

theorem fold_write_memory (p : Parameters) (initial s : State Ext)
    (values : TileIndex [p.BM,p.BN] → Ext) (xs : List (TileIndex [p.BM,p.BN])) :
    (xs.foldl (fun t i => t.write p.output (outputOffset p initial i) (.mk .fp32 (values i))) s).mem =
      xs.foldl (fun mem i => fun r o => if r = p.output ∧ o = outputOffset p initial i then
        .mk .fp32 (values i) else mem r o) s.mem := by
  induction xs generalizing s with
  | nil => rfl
  | cons i xs ih =>
    simp only [List.foldl_cons, ih]
    rfl

theorem tail_memory (r : Rounding) (plans : Plans)
    (p : Parameters) (initial current : State Ext)
    (h : Invariant r plans p initial (p.K / p.BK) current) :
    (tailExecution r plans p initial current h).val.mem = expectedMemory r plans p initial := by
  simp only [tailExecution]
  change ((TileShape.allIndices [p.BM,p.BN]).foldl
    (fun t i => t.write p.output (outputOffset p initial i)
      (.mk .fp32 (resultValue r plans p initial i))) current).mem = _
  rw [fold_write_memory, h.memory]
  rfl

theorem complete_correct (r : Rounding) (plans : Plans) (v : Bool)
    (p : Parameters) (initial : State Ext) :
    ∃ final, FP.Structural.exec (model r plans) (sourceFor v p) initial = some final ∧
      final.mem = expectedMemory r plans p initial ∧
      (∀ r o, Outside p initial r o → final.mem r o = initial.mem r o) := by
  inline_lets =>
    let pre := prologueExecution r plans p initial
    have hp : Invariant r plans p initial 0 pre.val := prologueInvariant r plans p initial
    obtain ⟨last, hl, hi⟩ := loop_correct r plans v p initial (p.K / p.BK) 0 pre.val
      (Nat.zero_le _) (by simp) hp
    let final := tailExecution r plans p initial last hi
    refine ⟨final.val, ?_, tail_memory r plans p initial last hi, ?_⟩
    · change run (model r plans) (sourceFor v p).surfaceBody initial = _
      rw [rounded_split, run_append, run_append, pre.property]
      simp only [Option.bind_some, run, step, evalExpr, evalComputeOp, evalOp_unfold,
        bind, Option.bind]
      rw [hp.blocks]
      simp only [bind,Option.bind]
      simp only [Nat.cast_zero] at hl
      rw [hl]
      exact final.property
    · intro reg o ho
      rw [tail_memory]
      exact expectedMemory_frame r plans p initial reg o ho

#axiomsClean expectedMemory_frame
#axiomsClean loop_correct
#axiomsClean tailExecution
#axiomsClean fold_write_memory
#axiomsClean tail_memory
#axiomsClean complete_correct
end
end VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
