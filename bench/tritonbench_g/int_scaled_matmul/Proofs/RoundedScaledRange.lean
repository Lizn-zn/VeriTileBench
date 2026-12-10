import bench.tritonbench_g.int_scaled_matmul.FPEquiv
import bench.tritonbench_g.int_scaled_matmul.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.SingleRows

namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private abbrev back := Single.back
private theorem load_scale : back.fp32Load (.fin 32768)=.fin 32768 := by
  rw [Single.back_load]
  exact Single.near24 1 15 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

private theorem intDot : back.integerDot (batch:=[]) (m:=1) (k:=4) (n:=1) {}
    (fun _=>-128) (fun _=>-128) = some (fun _=>65536) := by
  have hs : FP.IntegerDot.supported {} := by simp [FP.IntegerDot.supported]
  have ha : FP.IntegerDot.valid (α:=Ext) (shape:=[1,4]) (fun _=>-128) := by
    intro i; norm_num [FP.IntegerDot.signed8]
  have hb : FP.IntegerDot.valid (α:=Ext) (shape:=[4,1]) (fun _=>-128) := by
    intro i; norm_num [FP.IntegerDot.signed8]
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,hs,ha,hb]
  funext j
  change (FP.IntegerDot.wordDot [] (m:=1) (k:=4) (n:=1) (fun _=>-128) (fun _=>-128) j).toInt=65536
  rcases j with ⟨i,j,u⟩
  have hi:i=0:=Fin.eq_zero i
  have hj:j=0:=Fin.eq_zero j
  subst i j
  cases u
  decide

private theorem intToReal : back.fromInt (some .fp32) 65536=.fin 65536 := by
  simp [Single.back,FP.ScalarReduction.algebra,algebraOf,Single.N,nearestExactSingle,exactSingle,arith]

private theorem conversion : back.floatToInt (some .fp32) .real 32 =
    some (fun a => match a with
      | .fin x => if (-2^(32-1):Int) ≤ (if 0≤x then ⌊x⌋ else ⌈x⌉) ∧ (if 0≤x then ⌊x⌋ else ⌈x⌉)<2^(32-1)
        then some (if 0≤x then ⌊x⌋ else ⌈x⌉) else none
      | _ => none) := rfl


/-- A reachable-sized signed integer dot and an allowed scale alone do not
establish the signed32 conversion domain. This is a scalar fragment result,
not an assertion about the complete public schedule. -/
theorem scale_conversion_gap :
    back.integerDot (batch:=[]) (m:=1) (k:=4) (n:=1) {} (fun _=>-128) (fun _=>-128) = some (fun _=>65536) ∧
    Bounded (.fin 32768) ∧ back.fp32Load (.fin 32768)=.fin 32768 ∧
    ∃ cv,back.floatToInt (some .fp32) .real 32=some cv ∧
      cv (back.binary (some .fp32) .real .mul (back.fromInt (some .fp32) 65536) (.fin 32768))=none := by
  refine ⟨intDot,⟨32768,rfl,by norm_num [standardBound]⟩,load_scale,_,conversion,?_⟩
  rw [intToReal,Single.back_mul]
  norm_num
#axiomsClean scale_conversion_gap
end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
