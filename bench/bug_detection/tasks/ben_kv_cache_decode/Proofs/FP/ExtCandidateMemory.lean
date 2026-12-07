import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.ExtCandidateExecution
import bench.support.FP.SiluExpansion
namespace VeriTile.Triton.FP.KVCacheDecode.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt (DotOracle DotSupport)
noncomputable section
set_option maxRecDepth 26000
set_option maxHeartbeats 19000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

def decodeQ (mem : RegionName→Nat→Cell Ext) (row depth head : Nat) : Values Ext .bf16 [1,depth] :=
  fun i=>(mem "q" ((head*32+row)*128+i.2.1.val)).read .bf16

def decodeK (mem : RegionName→Nat→Cell Ext) (width depth head : Nat) : Values Ext .bf16 [depth,width] :=
  fun i=>(mem "k" ((head*32+i.2.1.val)*128+i.1.val)).read .bf16

def decodeV (mem : RegionName→Nat→Cell Ext) (width depth head : Nat) : Values Ext .bf16 [width,depth] :=
  fun i=>(mem "v" ((head*32+i.1.val)*128+i.2.1.val)).read .bf16

def decodeScores (M : Algebra Ext) (dot : DotOracle) (mem : RegionName→Nat→Cell Ext)
    (row width depth head : Nat) : Values Ext .real [1,width] :=
  fun i=>M.binary (some .fp32) .real .mul
    (M.cast (some .fp32) .bf16 .real (M.cast (some .fp32) .fp32 .bf16
      (dot (decodeQ mem row depth head) (decodeK mem width depth head) i))) (setupScale M)

def decodeProb (M : Algebra Ext) (dot : DotOracle) (mem : RegionName→Nat→Cell Ext)
    (row width depth head : Nat) : Values Ext .bf16 [1,width] :=
  let scores := decodeScores M dot mem row width depth head
  let max := M.reduceMax (some .fp32) (shape:=[1,width]) 1 Bool.true scores
  let weights : Values Ext .real [1,width] := fun i=>
    M.unary (some .fp32) .exp (M.binary (some .fp32) .real .sub (scores (0,i.2.1,PUnit.unit)) (max (0,0,PUnit.unit)))
  let total := M.reduceSum (some .fp32) (shape:=[1,width]) 1 Bool.true weights
  fun i=>M.cast none .real .bf16
    (M.binary (some .fp32) .real .div (weights i) (total (0,0,PUnit.unit)))

def decodeResult (M : Algebra Ext) (dot : DotOracle) (mem : RegionName→Nat→Cell Ext)
    (row width depth head : Nat) : Values Ext .bf16 [1,depth] :=
  fun i=>M.cast none .fp32 .bf16
    (dot (decodeProb M dot mem row width depth head) (decodeV mem width depth head) i)

def writeOffset (row depth head : Nat) (i : TileIndex [1,depth]) : Nat :=
  (row*16+head)*128+i.2.1.val

theorem write_offset_injective (row depth head : Nat) : Function.Injective (writeOffset row depth head) := by
  rintro ⟨r,i,⟨⟩⟩ ⟨s,j,⟨⟩⟩ same
  have a : r=s := Subsingleton.elim _ _
  have b : i=j := Fin.ext (Nat.add_left_cancel same)
  cases a
  cases b
  rfl

theorem first_memory (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (depth head : Nat) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    (firstExecution M dot supported depth head s ready current).val.mem =
      ((TileShape.allIndices [1,depth]).foldl (fun t j=>t.write "out" (writeOffset 0 depth head j)
        (Cell.mk .bf16 (decodeResult M dot s.mem 0 1 depth head j))) s).mem := by
  simp only [firstExecution]
  rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  delta decodeResult decodeProb decodeScores decodeQ decodeK decodeV writeOffset bop
  simp only [ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.insertAxisIndex,bop,Function.comp_apply,id_eq,
    Nat.add_zero,Nat.zero_add,Nat.zero_mul,Fin.eq_zero,Fin.val_zero]
  try rfl

theorem row_memory (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (row width depth head : Nat) (positive : 0<width) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    (rowExecution M dot supported row width depth head positive s ready current).val.mem =
      ((TileShape.allIndices [1,depth]).foldl (fun t j=>t.write "out" (writeOffset row depth head j)
        (Cell.mk .bf16 (decodeResult M dot s.mem row width depth head j))) s).mem := by
  simp only [rowExecution]
  rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  delta decodeResult decodeProb decodeScores decodeQ decodeK decodeV writeOffset bop
  simp only [ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.insertAxisIndex,bop,Function.comp_apply,id_eq,
    Nat.add_zero,Nat.zero_add,Nat.zero_mul,Fin.eq_zero,Fin.val_zero]
  try rfl

theorem first_frame (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (depth head : Nat) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head))
    (r : RegionName) (i : Nat) (outside : r≠"out" ∨ ∀ j : TileIndex [1,depth], writeOffset 0 depth head j≠i) :
    (firstExecution M dot supported depth head s ready current).val.mem r i=s.mem r i := by
  rw [first_memory]
  apply State.scatter_frame
  rcases outside with h|h
  · exact Or.inl h
  · exact Or.inr (fun j _=>(h j).symm)

theorem row_frame (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (row width depth head : Nat) (positive : 0<width) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head))
    (r : RegionName) (i : Nat) (outside : r≠"out" ∨ ∀ j : TileIndex [1,depth], writeOffset row depth head j≠i) :
    (rowExecution M dot supported row width depth head positive s ready current).val.mem r i=s.mem r i := by
  rw [row_memory]
  apply State.scatter_frame
  rcases outside with h|h
  · exact Or.inl h
  · exact Or.inr (fun j _=>(h j).symm)

theorem first_word (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (depth : Nat) (positive : 0<depth) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>0)) :
    (firstExecution M dot supported depth 0 s ready current).val.mem "out" 0 =
      Cell.mk .bf16 (decodeResult M dot s.mem 0 1 depth 0 (0,⟨0,positive⟩,PUnit.unit)) := by
  rw [first_memory]
  have h := State.scatter_readback "out" (writeOffset 0 depth 0)
    (fun i=>Cell.mk .bf16 (decodeResult M dot s.mem 0 1 depth 0 i)) s
    ((0 : Fin 1),(⟨0,positive⟩ : Fin depth),PUnit.unit)
    (write_offset_injective 0 depth 0)
  simpa [writeOffset] using h

#axiomsClean first_memory
#axiomsClean row_memory
#axiomsClean first_word
end
end VeriTile.Triton.FP.KVCacheDecode.OnExt
