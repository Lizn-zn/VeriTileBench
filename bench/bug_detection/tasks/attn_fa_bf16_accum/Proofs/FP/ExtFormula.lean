import bench.bug_detection.tasks.attn_fa_bf16_accum.Proofs.FP.Source
import bench.support.FP.Rounded.Model
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.DenseTile

namespace VeriTile.Triton.FP.AttentionBF16Accum.Ported
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile.Triton.FP.AttentionBF16Accum
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000


/-- A backend together with the two matrix products it is known to compute. -/
structure Bundle where
  M : Algebra Ext
  dot32 : {m k n : Nat} → Values Ext .real [m,k] → Values Ext .real [k,n] → Values Ext .real [m,n]
  ok32 : ∀ {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]),
    M.dot (some .fp32) (batch := []) a b = some (dot32 a b)
  dot16 : OnExt.DotOracle
  ok16 : OnExt.DotSupport M dot16

theorem source_setup (candidate : Bool) (seq depth : Nat) :
    (source candidate seq depth).surfaceBody=(OnExt.setupSource seq depth).surfaceBody ++
      [.forRangeDyn "head" (.constNat 0) (.constNat 1) (.constNat 1) (headBody candidate seq depth)] := by
  cases candidate <;> rfl

abbrev p32 : Option ComputeDType := some .fp32
abbrev width := 128

def qValues (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [seq,width] :=
  fun i => rest.M.cast p32 .bf16 .real
    ((mem "q" (i.1.val*width+i.2.1.val)).read .bf16)

def kValues (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [width,seq] :=
  fun i => rest.M.cast p32 .bf16 .real
    ((mem "k" (i.2.1.val*width+i.1.val)).read .bf16)

def vValues (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [seq,width] :=
  fun i => rest.M.cast p32 .bf16 .real
    ((mem "v" (i.1.val*width+i.2.1.val)).read .bf16)

def scale (rest : Bundle) :=
  OnExt.scale rest.M rest.dot16 rest.ok16

def scaledScores (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [seq,seq] :=
  let M := rest.M
  fun i=>M.binary p32 .real .mul (M.cast p32 .real .real (rest.dot32 (qValues rest seq mem) (kValues rest seq mem) i))
    (scale rest)

def scores (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [seq,seq] :=
  let M := rest.M
  fun i=>M.cast p32 .real .real (M.binary p32 .real .add (scaledScores rest seq mem i)
    (if i.1.val < i.2.1.val then M.negInf else M.literal p32 .real 0))

def exponentials (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [seq,seq] :=
  let M := rest.M
  let s := scores rest seq mem
  fun i=>M.unary p32 .exp (M.binary p32 .real .sub (s i)
    (M.reduceMax p32 (shape:=[seq,seq]) 1 Bool.true s (i.1,0,PUnit.unit)))

def probabilities (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [seq,seq] :=
  let M := rest.M
  let e := exponentials rest seq mem
  fun i=>M.binary p32 .real .div (e i)
    (M.reduceSum p32 (shape:=[seq,seq]) 1 Bool.true e (i.1,0,PUnit.unit))

def narrowProbabilities (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .bf16 [seq,seq] :=
  fun i=>rest.M.cast none .real .bf16 (probabilities rest seq mem i)

def originalResult (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .bf16 [seq,width] :=
  fun i=>rest.M.cast none .real .bf16 (rest.dot32 (probabilities rest seq mem) (vValues rest seq mem) i)

def zeroAccumulator (rest : Bundle) (seq : Nat) : Values Ext .bf16 [seq,width] :=
  fun _=>rest.M.cast none .real .bf16 (rest.M.literal none .real 0)

def nextAccumulator (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext)
    (key : Nat) (acc : Values Ext .bf16 [seq,width]) :
    Values Ext .bf16 [seq,width] :=
  let M := rest.M
  fun i=>
    let p := (mem "probabilities" (i.1.val*seq+key)).read .bf16
    let v := (mem "v" (key*width+i.2.1.val)).read .bf16
    M.cast none .bf16 .bf16 (M.binary p32 .bf16 .add (acc i) (M.binary p32 .bf16 .mul p v))

end
end VeriTile.Triton.FP.AttentionBF16Accum.Ported
