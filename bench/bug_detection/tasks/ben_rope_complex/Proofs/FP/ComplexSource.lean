import bench.support.FP.Lemmas.RotaryPair.Safety
namespace VeriTile.Triton.FP.RopeComplex
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (Carrier toSingle offset inputAt matrix_bound)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 12000000
set_option linter.unusedSimpArgs false

def candidateSource (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(0)).to(tl.float32) * frequency[None, :]).to(tl.float32).to(tl.float32)
    co = tl.cos(angle).to(tl.float32)
    si = tl.sin(angle).to(tl.float32)
    x = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.float32)
    pair = tl.where(j < $(64), j + $(64), j - $(64))
    z = tl.load($(q_ptr) + r[:, None] * $(128) + pair[None, :], dtype=tl.bfloat16)
    z = z.to(tl.float32)
    y = tl.where(j < $(64), x * co - z * si, x * co + z * si)
    y = y.to(tl.bfloat16)
    original = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    y = tl.where(j[None, :] < $(128), y, original)
    tl.store($(out_ptr) + r[:, None] * $(128) + j[None, :], y)
  }

def source (candidate : Bool) (rows sequence : Nat) : ComputeKernel :=
  if candidate then candidateSource rows sequence else RotaryPair.widenedBody rows sequence

def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := RotaryPair.model rest
  {base with binary := fun p d op a b =>
    if op = .sub ∧ p = some .fp32 ∧ d = .real then
      Carrier.sf (FP.sub .ieeeValue (toSingle a) (toSingle b))
    else base.binary p d op a b}

def execution (M : Algebra Carrier) (candidate : Bool) (rows sequence : Nat) (s : State Carrier) :
    {t : State Carrier // run M (source candidate rows sequence).surfaceBody s = some t} := by
  cases candidate
  · exact RotaryPair.execution M .widened rows sequence s
  · refine ⟨?_,?_⟩
    swap
    simp [source, candidateSource, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
      evalOp_unfold, State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      numericLt, natLt, integralMod, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl

def result (M : Algebra Carrier) (candidate : Bool) (sequence : Nat) (s : State Carrier)
    (r j : Nat) : Carrier :=
  if candidate then
    let p := some ComputeDType.fp32
    let phase := RotaryPair.phase M .widened sequence r j
    let cosine := M.cast p .real .real (M.unary p .cos phase)
    let sine := M.cast p .real .real (M.unary p .sin phase)
    let x := M.cast p .bf16 .real (inputAt s r j)
    let z := M.cast p .bf16 .real (inputAt s r (if j<64 then j+64 else j-64))
    let left := M.binary p .real .mul x cosine
    let right := M.binary p .real .mul z sine
    if j<128 then M.cast none .real .bf16
      (if j<64 then M.binary p .real .sub left right else M.binary p .real .add left right)
    else inputAt s r j
  else RotaryPair.scalarResult M .widened sequence s r j

theorem execution_mem (M : Algebra Carrier) (candidate : Bool) (rows sequence : Nat) (s : State Carrier) :
    (execution M candidate rows sequence s).val.mem =
      ((TileShape.allIndices [rows,128]).foldl
        (fun t i => t.write "out" (offset i)
          (Cell.mk .bf16 (result M candidate sequence s i.1.val i.2.1.val))) s).mem := by
  cases candidate
  · exact RotaryPair.execution_mem M .widened rows sequence s
  · have fullWidth (j : Fin 128) : j.val<128 := j.isLt
    simp only [execution]
    rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
    simp only [result,offset,RotaryPair.phase,RotaryPair.direction,RotaryPair.frequency,
      RotaryPair.denominator,RotaryPair.channel,inputAt,bop,ofFloat,toFloat,integralMod,
      Broadcast.leftIndex,Broadcast.rightIndex,Function.comp_apply,
      Nat.add_zero,fullWidth,if_true,↓reduceIte,id_eq]
    try rfl

theorem safe (M : Algebra Carrier) (candidate : Bool) (rows sequence : Nat)
    (b : RegionName → Nat) (q : rows*128≤b "q") (y : rows*128≤b "out") (s : State Carrier) :
    Safety.traceSafeList M b (source candidate rows sequence).surfaceBody s := by
  cases candidate
  · exact RotaryPair.safe M .widened rows sequence b q y s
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

#axiomsClean execution
#axiomsClean execution_mem
#axiomsClean safe
end
end VeriTile.Triton.FP.RopeComplex
