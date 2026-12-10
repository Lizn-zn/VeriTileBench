import bench.tritonbench_g.attention_fwd_triton3.FPEquiv
import bench.tritonbench_g.attention_fwd_triton3.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton3
open VeriTile.Bench.TritonBenchG.AttentionFwdTriton3
open Host Ownership Geometry
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000
private def strides : Geometry.Strides := ⟨512,512,16,1⟩
private def c : Call := ⟨1,1,1,32,16,16,16,16,strides,strides,strides,⟨0,0,0,1⟩,1,1,0,0,0,0,0⟩
private def vals : (IO.FP.io c).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
      (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0))))))
private def initial : State Ext where
  mem := fun _ _=>.mk .real (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

private def first : GridIndex c.grid := fun ax=>⟨0,by
  change Fin 2 at ax; fin_cases ax <;> decide⟩
private def second : GridIndex c.grid := fun ax=>⟨if ax.val=0 then 1 else 0,by
  change Fin 2 at ax; fin_cases ax <;> decide⟩
private def lane : Lane c.BM c.D := .output ⟨0,by decide⟩ ⟨0,by decide⟩

private theorem mem_le_sum (xs : List Nat) (a : Nat) (h : a∈xs) : a≤xs.sum := by
  induction xs with
  | nil=>simp at h
  | cons b tail ih=>
    rcases List.mem_cons.mp h with rfl|h
    · simp
    · have := ih h; simp only [List.sum_cons]; omega

/-- Every finite public input/output window has a common region bound. No
particular coordinate enumeration or runtime source execution is assumed. -/
private theorem finite_bounds (io : ProgramIO Ext Ext) (vals : io.Inputs)
    (inputs : ∀ i : Fin io.inputs.length,io.inputs[i].buf ∈ io.buffers)
    (outputs : ∀ i : Fin io.outputs.length,io.outputs[i].buf ∈ io.buffers)
    (scratch : io.scratch=[]) : ∃ bounds,io.InBounds bounds vals := by
  let reads : List Nat := (List.finRange io.inputs.length).flatMap fun i =>
    (TileShape.allIndices (io.inputs[i]).shape).map (io.read i vals)
  let writes : List Nat := (List.finRange io.outputs.length).flatMap fun i =>
    (TileShape.allIndices (io.outputs[i]).shape).map (io.write i vals)
  let size := reads.sum+writes.sum+1
  let bounds := fun r : RegionName=> if r∈io.buffers then size else 0
  refine ⟨bounds,?_,?_,?_,?_⟩
  · intro r h
    simp [bounds,h]
  · intro i j active
    have hm : io.read i vals j∈reads := by
      apply List.mem_flatMap.mpr
      exact ⟨i,by simp,List.mem_map.mpr ⟨j,TileShape.mem_allIndices _ _,rfl⟩⟩
    have h := mem_le_sum reads _ hm
    rw [show bounds io.inputs[i].buf=size by simp only [bounds,if_pos (inputs i)]]
    dsimp only [size]
    omega
  · intro i j active
    have hm : io.write i vals j∈writes := by
      apply List.mem_flatMap.mpr
      exact ⟨i,by simp,List.mem_map.mpr ⟨j,TileShape.mem_allIndices _ _,rfl⟩⟩
    have h := mem_le_sum writes _ hm
    rw [show bounds io.outputs[i].buf=size by simp only [bounds,if_pos (outputs i)]]
    dsimp only [size]
    omega
  · intro i
    have h : io.scratch.length=0 := by rw [scratch]; rfl
    exact (Nat.not_lt_zero _ (lt_of_lt_of_le i.isLt (Nat.le_of_eq h))).elim

theorem legitimate_overlap :
    AdmitsTable nearestExactSingle ∧ IO.FP.admissible c vals ∧
    StandardInputs (IO.FP.io c) vals ∧ (∃ bounds,(IO.FP.io c).InBounds bounds vals) ∧
    (IO.FP.io c).InputCells vals initial ∧
    first≠second ∧ Ownership.active c lane ∧
    Ownership.address c first lane=Ownership.address c second lane ∧ ¬Valid c := by
  refine ⟨nearestExactSingle_admitsTable,by change 0<16; decide,?_,?_,?_,?_,trivial,rfl,?_⟩
  · intro i j _
    change Fin 6 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · apply finite_bounds
    · intro i
      change Fin 6 at i
      fin_cases i <;> decide
    · intro i
      change Fin 3 at i
      fin_cases i <;> decide
    · rfl
  · intro i j _
    change Fin 6 at i
    fin_cases i <;> rfl
  · intro h
    have e := congrArg (fun i : GridIndex c.grid => (i ⟨0,by decide⟩).val) h
    change 0=1 at e
    omega
  · intro h
    have hrow := h.output.row_stride
    change 16*1≤0 at hrow
    omega

#axiomsClean legitimate_overlap
end
end VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
