import bench.bug_detection.tasks.ben_rope_complex.Proofs.FP.ComplexSource
import bench.support.FP.Lemmas.RotaryPair.RoundedGeneric
/-! The complex-multiplication RoPE kernel for an arbitrary carrier: execution,
the value written to each output cell, and safety. The proofs are those of
`ComplexSource`; nothing in them depends on the carrier. -/
namespace VeriTile.Triton.FP.RopeComplex.Generic
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (offset matrix_bound)
open VeriTile.Triton.FP.RopeComplex (source candidateSource)
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 16000000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

def execution (M : Algebra α) (candidate : Bool) (rows sequence : Nat) (s : State α) :
    {t : State α // run M (source candidate rows sequence).surfaceBody s = some t} := by
  cases candidate
  · exact RotaryPair.Generic.execution M .widened rows sequence s
  · refine ⟨?_,?_⟩
    swap
    simp [source, candidateSource, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
      evalOp_unfold, State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      numericLt, natLt, integralMod, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl

def result (M : Algebra α) (candidate : Bool) (sequence : Nat) (s : State α)
    (r j : Nat) : α :=
  if candidate then
    let p := some ComputeDType.fp32
    let phase := RotaryPair.Generic.phase M .widened sequence r j
    let cosine := M.cast p .real .real (M.unary p .cos phase)
    let sine := M.cast p .real .real (M.unary p .sin phase)
    let x := M.cast p .bf16 .real (RotaryPair.Generic.inputAt s r j)
    let z := M.cast p .bf16 .real (RotaryPair.Generic.inputAt s r (if j<64 then j+64 else j-64))
    let left := M.binary p .real .mul x cosine
    let right := M.binary p .real .mul z sine
    if j<128 then M.cast none .real .bf16
      (if j<64 then M.binary p .real .sub left right else M.binary p .real .add left right)
    else RotaryPair.Generic.inputAt s r j
  else RotaryPair.Generic.scalarResult M .widened sequence s r j

theorem execution_mem (M : Algebra α) (candidate : Bool) (rows sequence : Nat) (s : State α) :
    (execution M candidate rows sequence s).val.mem =
      ((TileShape.allIndices [rows,128]).foldl
        (fun t i => t.write "out" (offset i)
          (Cell.mk .bf16 (result M candidate sequence s i.1.val i.2.1.val))) s).mem := by
  cases candidate
  · exact RotaryPair.Generic.execution_mem M .widened rows sequence s
  · have fullWidth (j : Fin 128) : j.val<128 := j.isLt
    simp only [execution]
    rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
    simp only [result,offset,RotaryPair.Generic.phase,RotaryPair.direction,RotaryPair.Generic.frequency,
      RotaryPair.denominator,RotaryPair.channel,RotaryPair.Generic.inputAt,bop,ofFloat,toFloat,integralMod,
      Broadcast.leftIndex,Broadcast.rightIndex,Function.comp_apply,
      Nat.add_zero,fullWidth,if_true,↓reduceIte,id_eq]
    try rfl

theorem safe (M : Algebra α) (candidate : Bool) (rows sequence : Nat)
    (b : RegionName → Nat) (q : rows*128≤b "q") (y : rows*128≤b "out") (s : State α) :
    Safety.traceSafeList M b (source candidate rows sequence).surfaceBody s := by
  cases candidate
  · exact RotaryPair.Generic.safe M .widened rows sequence b q y s
  · have reading (r : Fin rows) (j : Fin 128) : r.val*128+j.val<b "q" :=
      Nat.lt_of_lt_of_le (matrix_bound r j) q
    have peer (r : Fin rows) (j : Fin 128) :
        r.val*128+(if j.val<64 then j.val+64 else j.val-64)<b "q" :=
      reading r ⟨_,RotaryPair.rotation_peer_bound .widened j⟩
    have writing (r : Fin rows) (j : Fin 128) : r.val*128+j.val<b "out" :=
      Nat.lt_of_lt_of_le (matrix_bound r j) y
    simp [source,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
      Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
      numeric,bop,numericLt,natLt,integralMod,store,Region.cast,ComputeDType.eraseDType,
      Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.dropInsertedIndex]
    simp only [Safety.safeOp.eq_def,true_and,and_true]
    exact ⟨reading,peer,reading,writing⟩

end
end VeriTile.Triton.FP.RopeComplex.Generic
