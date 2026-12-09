import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Kernels
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Rounded.Model
import bench.support.FP.Lemmas.QKNormDimension.ExtSource
set_option autoImplicit false
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 8000000

theorem original_source :
    VeriTile.Bench.BugDetection.attn_qknorm_wrong_dim.Kernels.original=source Bool.false 16 16 128 := rfl

theorem candidate_source :
    VeriTile.Bench.BugDetection.attn_qknorm_wrong_dim.Kernels.candidate=source Bool.true 16 16 128 := rfl

def headBody (candidate : Bool) (heads seq depth : Nat) :=
  match (source candidate heads seq depth).surfaceBody[4]? with
  | some (.forRangeDyn _ _ _ _ body) => body
  | _ => []

def queryCode (candidate : Bool) (heads seq depth : Nat) :=
  (headBody candidate heads seq depth).take (if candidate then 9 else 6)

def keyCode (candidate : Bool) (heads seq depth : Nat) :=
  ((headBody candidate heads seq depth).drop (if candidate then 9 else 6)).take (if candidate then 7 else 5)

def attentionCode (heads seq depth : Nat) := (OnExt.body Bool.false heads seq depth).drop 3

theorem source_code (candidate : Bool) (heads seq depth : Nat) :
    (source candidate heads seq depth).surfaceBody=(OnExt.setupSource seq depth).surfaceBody ++
      [.forRangeDyn "head" (.constNat 0) (.constNat heads) (.constNat 1) (headBody candidate heads seq depth)] := by
  cases candidate <;> rfl

theorem head_code (candidate : Bool) (heads seq depth : Nat) :
    headBody candidate heads seq depth=queryCode candidate heads seq depth ++
      (keyCode candidate heads seq depth ++ attentionCode heads seq depth) := by
  cases candidate <;> rfl

#axiomsClean original_source
#axiomsClean candidate_source
#axiomsClean source_code
#axiomsClean head_code
end
end VeriTile.Triton.FP.QKNormDimension.Rounded

