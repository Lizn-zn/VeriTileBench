import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtRegisters

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

def selectedValue (rest : Algebra Ext) (acc : Accumulator) (i : TileIndex [64,128]) : Ext :=
  (profile rest).cast none .real .bf16
    ((profile rest).binary (some .fp32) .real .div
      (acc.numerator i) (acc.sum (i.1,(0:Fin 1),PUnit.unit)))

theorem finish_memory (rest : Algebra Ext) (head : Nat) (acc : Accumulator) (s : State Ext)
    (given : BlockRegisters rest head acc s) :
    (finishStage rest head acc s given).val.mem =
      ((TileShape.allIndices [64,128]).foldl
        (fun t i=>t.write "out" (OnExt.headOffset 16 128 head i) (Cell.mk .bf16 (selectedValue rest acc i))) s).mem := by
  simp only [finishStage]
  rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  simp only [OnExt.headOffset,selectedValue,ofFloat,toFloat,bop,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]

theorem head_output (rest : Algebra Ext) (head : Nat) (acc : Accumulator) (s : State Ext)
    (given : BlockRegisters rest head acc s) (i : TileIndex [64,128]) :
    (finishStage rest head acc s given).val.mem "out" (OnExt.headOffset 16 128 head i) =
      Cell.mk .bf16 (selectedValue rest acc i) := by
  rw [finish_memory]
  exact State.scatter_readback _ _ _ _ _ (OnExt.headOffset_injective 16 64 128 head (by decide) (by decide))

theorem finish_frame (rest : Algebra Ext) (head : Nat) (acc : Accumulator) (s : State Ext)
    (given : BlockRegisters rest head acc s) (region : RegionName) (off : Nat)
    (outside : region≠"out" ∨ ∀ i : TileIndex [64,128], OnExt.headOffset 16 128 head i≠off) :
    (finishStage rest head acc s given).val.mem region off=s.mem region off := by
  rw [finish_memory]
  apply State.scatter_frame
  exact outside.elim Or.inl (fun h=>Or.inr (fun i _=>(h i).symm))

end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
