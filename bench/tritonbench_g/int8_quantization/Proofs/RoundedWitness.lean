import bench.tritonbench_g.int8_quantization.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002
noncomputable section
set_option linter.unusedSimpArgs false
private def p : Parameters := ⟨1,1,1,1,1,0,1,Bool.false,ConstexprFloat.real⟩
private def vals : (IO.FP.io p).Inputs := fun _ _ => defaultValue _
private def bounds (r : RegionName) : Nat := if r∈[xRegion,outRegion,scaleRegion] then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d
theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧
    StandardInputs (IO.FP.io p) vals ∧ (IO.FP.io p).InBounds bounds vals ∧
    (IO.FP.io p).InputCells vals initial ∧ QuantizationIO.count p=1 := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,by decide⟩,?_,?_,?_,rfl⟩
  · intro i j h
    change Fin 1 at i
    fin_cases i
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉[xRegion,outRegion,scaleRegion] at h
      simp [bounds,h]
    · intro i j h
      change Fin 1 at i
      fin_cases i
      obtain ⟨g,l,⟨⟩⟩:=j
      have hg : g.val=0:=Nat.lt_one_iff.mp g.isLt
      have hl : l.val=0:=Nat.lt_one_iff.mp l.isLt
      simp [IO.FP.io,windows,QuantizationIO.quantizationIO,QuantizationIO.memory,QuantizationIO.inputChannels,QuantizationIO.outputChannels,
        QuantizationIO.offset,p,bounds,hg,hl]
    · intro i j h
      change Fin 2 at i
      fin_cases i
      · obtain ⟨g,l,⟨⟩⟩:=j
        have hg : g.val=0:=Nat.lt_one_iff.mp g.isLt
        have hl : l.val=0:=Nat.lt_one_iff.mp l.isLt
        simp [IO.FP.io,windows,QuantizationIO.quantizationIO,QuantizationIO.memory,QuantizationIO.inputChannels,QuantizationIO.outputChannels,
          QuantizationIO.offset,p,bounds,hg,hl]
      · obtain ⟨g,⟨⟩⟩:=j
        have hg : g.val=0:=Nat.lt_one_iff.mp g.isLt
        simp [IO.FP.io,windows,QuantizationIO.quantizationIO,QuantizationIO.memory,QuantizationIO.inputChannels,QuantizationIO.outputChannels,p,bounds,hg]
    · intro k
      exact k.elim0
  · intro i j h
    change Fin 1 at i
    fin_cases i
    rfl
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
