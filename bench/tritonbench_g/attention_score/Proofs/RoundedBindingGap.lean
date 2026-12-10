import bench.tritonbench_g.attention_score.FPEquiv
import bench.tritonbench_g.attention_score.Proofs.LegacyFPEquiv
import bench.tritonbench_g.attention_score.Proofs.Reused.FPContext
import bench.tritonbench_g.attention_score.Proofs.Reused.FPGrid
namespace VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open Reused Geometry FPEngine
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 20000000
set_option linter.unusedSimpArgs false

private abbrev model (rnd : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf rnd plans) plans.sums
private def noDot : Dot Ext where
  apply := fun _ _ _ out _ {_} {_} {_} {_} _ _ _ => defaultValue out.toTileDType

/-- The prelude contains no dot, and preserves the actual source-selected precision. -/
theorem prelude_run (rnd : Rounding) (plans : Plans) (B D : Nat) (p : RealSource.Parameters) (s : State Ext) :
    run (model rnd plans) (parts B D p).before s =
    run (engine (withDot (model rnd plans) noDot)) (parts B D p).before s := by
  by_cases hn : p.evenN = Bool.true
  all_goals simp [parts,FPEngine.kernel,TypedSource.original,TypedSource._score_kernel,TypedSource.scaleArgument,
    ComputeKernel.withScalarArguments,ComputeKernel.surfaceBody,ScalarArgument.statement,List.map_cons,List.map_nil,
    List.cons_append,List.nil_append,ComputeDType.eraseDType,hn,Source.intRange?,Source.prefixBefore,Option.map,Option.getD,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,
    bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,Rounding.round_none_zero]

theorem actual_loaded_key (rnd : Rounding) (plans : Plans) (B D : Nat) (p : RealSource.Parameters) (s : State Ext) :
    ∃ t,run (model rnd plans) (parts B D p).before s=some t ∧
      t.regs .real [D,B] "k"=some (FPContext.key (model rnd plans) B D p s) := by
  let z := FPEntry.executes (model rnd plans) noDot B D p s
  refine ⟨z.val,(prelude_run rnd plans B D p s).trans z.property,?_⟩
  exact (FPContext.entry_context (model rnd plans) noDot B D p s).key

theorem public_source (c : Shape) (offset size : Int) (scale : ℝ) (window complement : Bool) :
    VeriTile.Bench.Repairs.AttentionScoreTileChecked.kernel c offset size scale window complement =
      FPEngine.kernel c.B c.D (Geometry.parameters c offset size scale window complement) := by
  rw [shared_source]
  rfl

/-- Every active public input has the explicit FP32 tag, not the actual
Structural real channel read by the normalized source. -/
theorem public_input_dtype (c : Shape) (offset size : Int) (scale : ℝ) (window complement : Bool)
    (i : Fin (IO.FP.io c offset size scale window complement).inputs.length) :
    (IO.FP.io c offset size scale window complement).inputs[i].dtype=.fp32 := by
  unfold IO.FP.io ofAlgorithmAt ofAlgorithm
  rw [Algorithm.get_ofFn]
  simp [Algorithm.input,Algorithm.dtype,RealInterface.programIO]

theorem public_input_reads_default (c : Shape) (offset size : Int) (scale : ℝ) (window complement : Bool)
    (vals : (IO.FP.io c offset size scale window complement).Inputs) (s : State Ext)
    (cells : (IO.FP.io c offset size scale window complement).InputCells vals s)
    (i : Fin (IO.FP.io c offset size scale window complement).inputs.length)
    (j : TileIndex ((IO.FP.io c offset size scale window complement).inputs[i]).shape)
    (active : (IO.FP.io c offset size scale window complement).inputMask i vals j) :
    (s.mem (IO.FP.io c offset size scale window complement).inputs[i].buf
      ((IO.FP.io c offset size scale window complement).read i vals j)).read .real=defaultValue .real := by
  rw [cells i j active]
  simp only [Cell.read]
  split
  · rename_i hh
    have e:=public_input_dtype c offset size scale window complement i
    rw [hh] at e
    contradiction
  · rfl

/-- On addressed, in-bounds key lanes, a tagged FP32 cell cannot provide
its payload to this actual prelude load. -/
theorem key_load_uses_real (rnd : Rounding) (plans : Plans) (B D : Nat) (p : RealSource.Parameters)
    (s : State Ext) (i : TileIndex [D,B])
    (active : (p.evenN || decide (FPContext.keyStart B s+i.2.1.val<p.keyContext)) = Bool.true)
    (x : Ext)
    (cell : s.mem p.K (FPContext.baseK p s+i.1.val*p.keyDim+
      (FPContext.keyStart B s+i.2.1.val)*p.keyRow)=Cell.mk .fp32 x) :
    FPContext.key (model rnd plans) B D p s i=(model rnd plans).fp32Load (defaultValue .real) := by
  unfold FPContext.key
  rw [if_pos active,cell]
  rfl

#axiomsClean prelude_run
#axiomsClean actual_loaded_key
#axiomsClean public_source
#axiomsClean public_input_dtype
#axiomsClean public_input_reads_default
#axiomsClean key_load_uses_real
end
end VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP
