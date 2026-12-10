import bench.tritonbench_g.rotary_emb_nopad.Proofs.RoundedDefinitions

namespace VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
open VeriTile Triton FP.Structural Typed
open VeriTile.Bench.TritonBenchG.RotaryEmbNopad
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

/-- Masked primitive loads before the pair computation. This temporary
reference retains padding during structural normalization; its values at
active stores reduce to the independent unmasked rotation below. -/
def uMaskedValue {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.UncachedLayout) (s data : State A) (key odd : Bool) (i : ULane p) : Cell A :=
  let zero := M.fp32Load (M.literal (some .fp32) .real 0.0)
  let a := if uActive p s key i then M.fp32Load ((data.mem (uRegion p key) (uOffset p s key Bool.false i)).read .real) else zero
  let b := if uActive p s key i then M.fp32Load ((data.mem (uRegion p key) (uOffset p s key Bool.true i)).read .real) else zero
  let c := if uToken p s i<p.q_total_tokens ∧ i.2.2.1.val<p.HEAD_DIM/2 then
    M.fp32Load ((s.mem p.cos (uCoefficient p s Bool.false i)).read .real) else zero
  let z := if uToken p s i<p.q_total_tokens ∧ i.2.2.1.val<p.HEAD_DIM/2 then
    M.fp32Load ((s.mem p.sin (uCoefficient p s Bool.true i)).read .real) else zero
  .mk .real (if odd then M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul a z) (M.binary (some .fp32) .real .mul b c)
    else M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul a c) (M.binary (some .fp32) .real .mul b z))

def uMaskedBranch {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.UncachedLayout) (s data : State A) (key : Bool) (entry : State A) : State A :=
  Pair.written (uRegion p key) (uActive p s key) (uOffset p s key)
    (uMaskedValue M p s data key) entry

theorem u_masked_branch {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.UncachedLayout) (s data : State A) (key : Bool) (entry : State A) :
    uMaskedBranch M p s data key entry=uBranch M p s data key entry := by
  have values (odd : Bool) (i : ULane p) (hi : uActive p s key i) :
      uMaskedValue M p s data key odd i=uValue M p s data key odd i := by
    simp [uMaskedValue,uValue,hi,hi.2.1,hi.2.2]
  have step (odd : Bool) :
      (fun (t : State A) (i : ULane p) => if uActive p s key i then
        t.write (uRegion p key) (uOffset p s key odd i) (uMaskedValue M p s data key odd i) else t)=
      (fun (t : State A) (i : ULane p) => if uActive p s key i then
        t.write (uRegion p key) (uOffset p s key odd i) (uValue M p s data key odd i) else t) := by
    funext t i
    by_cases hi : uActive p s key i <;> simp [hi,values odd i]
  simp only [uMaskedBranch,uBranch,Pair.written,Pair.halfScatter,step]

def uMaskedReference {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.UncachedLayout) (s : State A) : State A :=
  let q := uMaskedBranch M p s s Bool.false s
  if s.pids 0%p.KV_GROUP_NUM=0 then uMaskedBranch M p s q Bool.true q else q

theorem u_masked_reference {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.UncachedLayout) (s : State A) :
    uMaskedReference M p s=uReference M p s := by
  simp only [uMaskedReference,uReference,u_masked_branch]

theorem uncached_memory {A : Type} [Inhabited A] (M : Algebra A)
    (p : Kernels.UncachedLayout) (s : State A) :
    (uncachedExecution M p s).val.mem=(uReference M p s).mem := by
  rw [←u_masked_reference M p s]
  by_cases leader : s.pids 0%p.KV_GROUP_NUM=0
  all_goals
    simp only [uncachedExecution,uMaskedReference,leader,↓reduceDIte,↓reduceIte,uMaskedBranch,
      Pair.written,Pair.halfScatter,uMaskedValue,uOffset,uCoefficient,uToken,uHead,uDim,uActive,uRegion,
      bop,
      Broadcast.leftIndex,Broadcast.rightIndex,State.setReg,masked_scatter_memory]
    dsimp only [TileShape.insertAxis,TileShape.dropInsertedIndex]
    simp only [int_half,←Int.natCast_add,←Int.natCast_mul,←Int.natCast_ediv,
      Int.toNat_natCast,Int.ofNat_lt]
    all_goals simp (config := { maxSteps := 3000000 }) [and_assoc,dimension_projection]
    try dsimp only [TileShape.insertAxis,TileShape.dropInsertedIndex]
    try simp only [int_half,←Int.natCast_add,←Int.natCast_mul,←Int.natCast_ediv,
      Int.toNat_natCast,Int.ofNat_lt]
    try simp (config := { maxSteps := 3000000 }) [and_assoc,dimension_projection]
    simp only [apply_ite]
    rfl

#axiomsClean uncached_memory
end
end VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
