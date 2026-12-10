import bench.tritonbench_g.bmm_chunk_fwd.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface
noncomputable section

private def p : Parameters where
  shape:= ⟨1,1,1,1,1,Bool.false⟩
  A:="A"
  B:="B"
  Out:="Out"
  Seq:=⟨"Seq"⟩
  seqBatch:=1
  seqRow:=1
  causal:=Bool.true
  hasSeq:=Bool.true

private def c : Host.Config := ⟨1,1,1,1,1⟩
private def vals : (IO.FP.io p c).Inputs := fun i j=>defaultValue _
private def regions : List RegionName := ["A","B","Seq","Out"]
private def bounds (r : RegionName) : Nat := if r∈regions then 4 else 0
private def initial : State Ext where
  mem:=fun r _=>if r="A" ∨ r="B" then .mk .real (.fin 0) else if r="Seq" then .mk .int 0 else .mk .fp32 (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p c vals ∧
    StandardInputs (IO.FP.io p c) vals ∧ (IO.FP.io p c).InBounds bounds vals ∧
    (IO.FP.io p c).InputCells vals initial ∧ p.shape.outputSize=1 := by
  refine ⟨nearestExactSingle_admitsTable,trivial,?_,?_,?_,rfl⟩
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> first | trivial | exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉regions at h
      simp [bounds,h]
    · intro i j _
      change Fin 4 at i
      fin_cases i <;> (change j.1.val < 4; exact j.1.isLt.trans_le (by decide))
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change j.1.val < 4
      exact j.1.isLt.trans_le (by decide)
    · intro k; exact k.elim0
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> rfl
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
