import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest

/-! The span of the two smallest inverse frequencies used by the rope tasks. -/
namespace VeriTile.Triton.FP.RotaryPair.Nearest
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest

theorem span_right : Span (-1 / 128) (-1 / 256) :=
  ⟨(rep 8 (by norm_num) (-1) (-7) (by norm_num) (-1 / 128) (by norm_num)), (rep 8 (by norm_num) (-1) (-8) (by norm_num) (-1 / 256) (by norm_num)),
    (rep 24 (by norm_num) (-1) (-7) (by norm_num) (-1 / 128) (by norm_num)), (rep 24 (by norm_num) (-1) (-8) (by norm_num) (-1 / 256) (by norm_num)),
    Or.inr ⟨by norm_num, by norm_num, by norm_num⟩⟩

#axiomsClean span_right
end VeriTile.Triton.FP.RotaryPair.Nearest
