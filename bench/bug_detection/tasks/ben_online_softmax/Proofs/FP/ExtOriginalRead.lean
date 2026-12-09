import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalValues
import bench.support.FP.Lemmas.MaskFill.ExtGenericFrames

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

abbrev focus : TileIndex [64,128] := (selectedRow,0,PUnit.unit)
abbrev observedOffset : Nat := 4096

theorem separate_heads (head : Nat) (positive : 0<head) (limit : head<16) (i : TileIndex [64,128]) :
    headOffset 16 128 head i≠observedOffset := by
  intro same
  change (i.1.val*16+head)*128+i.2.1.val=4096 at same
  have col:=i.2.1.isLt
  omega

theorem original_cell_at (M : Algebra Ext) (dot : DotOracle) (available : DotSupport M dot)
    (heads seq depth head : Nat) (hs : 0<heads) (hq : 0<seq) (hd : 0<depth)
    (s : State Ext) (setup : Ready M dot available seq depth s) (i : TileIndex [seq,depth]) :
    (bodyExecution M dot available Bool.false heads seq depth head hq s setup).val.mem "out"
      (headOffset heads depth head i)=Cell.mk .bf16 (resultValues M dot available Bool.false s.mem seq depth head i) := by
  rw [body_memory]
  exact State.scatter_readback _ _ _ _ _ (headOffset_injective heads seq depth head hs hd)

theorem original_head_read (rest : Algebra Ext) (head : Nat) (initial : State Ext)
    (setup : Ready (profile rest) (dot16 rest) (dot16_available rest) 64 128 initial)
    (sample : SampleMemory initial.mem) (i : TileIndex [64,128]) (sameRow : i.1=selectedRow) :
    (bodyExecution (profile rest) (dot16 rest) (dot16_available rest) Bool.false
      16 64 128 head (by decide) initial setup).val.mem "out" (headOffset 16 128 head i)=
      materializedCell := by
  have known := original_cell_at (profile rest) (dot16 rest) (dot16_available rest)
    16 64 128 head (by decide) (by decide) (by decide) initial setup i
  refine known.trans (congrArg (Cell.mk .bf16) ?_)
  obtain ⟨row,col,tail⟩ := i
  cases tail
  change row=selectedRow at sameRow
  subst row
  exact original_value rest initial.mem sample head col


theorem original_body_summary (M : Algebra Ext) (dot : DotOracle) (available : DotSupport M dot)
    (heads seq depth head : Nat) (hs : 0<heads) (hq : 0<seq) (hd : 0<depth)
    (s : State Ext) (setup : Ready M dot available seq depth s) :
    ∃ t, run M (body Bool.false heads seq depth) (s.setReg "head" .nat [] (fun _=>head))=some t ∧
      Ready M dot available seq depth t ∧
      (∀ i : TileIndex [seq,depth], t.mem "out" (headOffset heads depth head i)=
        Cell.mk .bf16 (resultValues M dot available Bool.false s.mem seq depth head i)) ∧
      ∀ (region : RegionName) (off : Nat),
        (region≠"out" ∨ ∀ i : TileIndex [seq,depth], headOffset heads depth head i≠off) →
          t.mem region off=s.mem region off :=
  ⟨(bodyExecution M dot available Bool.false heads seq depth head hq s setup).val,
    (bodyExecution M dot available Bool.false heads seq depth head hq s setup).property,
    body_ready M dot available Bool.false heads seq depth head hq s setup,
    original_cell_at M dot available heads seq depth head hs hq hd s setup,
    body_frame M dot available Bool.false heads seq depth head hq s setup⟩


end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
