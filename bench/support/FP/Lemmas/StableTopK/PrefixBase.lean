import bench.support.FP.Lemmas.StableTopK.Literal
import bench.support.FP.Lemmas.StableTopK.Flags
import bench.support.FP.Lemmas.StableTopK.Clean
import bench.support.FP.Lemmas.StableTopK.Trace
namespace VeriTile.Triton.FP.StableTopKScratch
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 7500000
set_option linter.unusedSimpArgs false

abbrev Window := RegionName × Nat

def Outside (writes : List Window) (r : RegionName) (i : Nat) : Prop :=
  ∀ w∈writes, Or (r ≠ w.1) (w.2 ≤ i)

def Frames {α : Type} (writes : List Window) (s t : State α) : Prop :=
  ∀ r i, Outside writes r i → t.mem r i=s.mem r i

theorem Frames.append {α : Type} {a b : List Window} {s middle t : State α}
    (first : Frames a s middle) (second : Frames b middle t) : Frames (a++b) s t := by
  intro r i outside
  exact (second r i fun w h=>outside w (List.mem_append_right _ h)).trans
    (first r i fun w h=>outside w (List.mem_append_left _ h))

structure PrefixBounds (d : Scratch) (b : RegionName→Nat) : Prop where
  input : 1048576≤b "input0"
  nan : 1≤b d.nan
  flags : 1048576≤b d.isnan
  clean : 1048576≤b d.clean
  sortedValues : 1048576≤b d.sortedValue
  sortedIndex : 1048576≤b d.sortedIndex

structure PrefixNames (d : Scratch) : Prop where
  inputNan : ("input0" : RegionName)≠d.nan
  inputFlags : ("input0" : RegionName)≠d.isnan
  nanFlag : d.nan≠d.isnan
  cleanValue : d.clean≠d.sortedValue

theorem scratch_names (side : Bool) : PrefixNames (scratchBindings side) := by
  cases side <;> constructor <;> decide

def firstThree (d : Scratch) : List ComputeStmt :=
  (stage0 d).surfaceBody ++ (stage1 d).surfaceBody ++ (stage2 d).surfaceBody

def firstThreeWrites (d : Scratch) : List Window := [(d.nan,1),(d.isnan,1048576),(d.clean,1048576)]


end
end VeriTile.Triton.FP.StableTopKScratch
