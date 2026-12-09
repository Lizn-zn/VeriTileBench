import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.PackSource
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GRun

/-! The candidate's packing scan over the six slots of one token. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (packingSlot packTokenCode packing candidateExpertBody tokenInit packWrite packInit)
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 23000
set_option maxHeartbeats 7500000
set_option linter.unusedSimpArgs false

structure SelectRegisters (token expert : Nat) (active : Bool) (weight : Ext) (s : State Ext) : Prop where
  tokenReg : s.regs .nat [] "token"=some (fun _=>token)
  expertReg : s.regs .nat [] "expert"=some (fun _=>expert)
  activeReg : s.regs .bool [] "active"=some (fun _=>active)
  weightReg : s.regs .bf16 [] "weight"=some (fun _=>weight)

def chooseSlot (M : Algebra Ext) (token expert slot route : Nat) (active : Bool) (weight word : Ext)
    (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat route)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 word) :
    {t : State Ext // run M packingSlot (s.setReg "slot" .nat [] (fun _=>slot))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [packingSlot,packTokenCode,packing,candidateExpertBody,
    VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,State.setReg,registers.tokenReg,registers.expertReg,registers.activeReg,
    registers.weightReg,index,prob,read_word]
  rfl

theorem slot_registers (M : Algebra Ext) (token expert slot route : Nat) (active : Bool) (weight word : Ext)
    (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat route)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 word) :
    SelectRegisters token expert (active || decide (route=expert))
      (M.binary none .bf16 .add weight (if route=expert then word else M.literal none .bf16 0.0))
      (chooseSlot M token expert slot route active weight word s registers index prob).val := by
  constructor <;> simp [chooseSlot,State.setReg,registers.tokenReg,registers.expertReg,ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,bop,numericEq] <;> rfl

theorem slot_memory (M : Algebra Ext) (token expert slot route : Nat) (active : Bool) (weight word : Ext)
    (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat route)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 word) :
    (chooseSlot M token expert slot route active weight word s registers index prob).val.mem=s.mem := rfl

theorem slot_safe (M : Algebra Ext) (token expert slot route : Nat) (active : Bool) (weight word : Ext)
    (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat route)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 word)
    (tokenFits : token<16) (slotFits : slot<6)
    (b : RegionName→Nat) (hi : 96≤b "route_index") (hp : 96≤b "route_prob") :
    Safety.traceSafeList M b packingSlot (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [packingSlot,packTokenCode,packing,candidateExpertBody,
    VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,numeric,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    State.setReg,registers.tokenReg,registers.expertReg,registers.activeReg,registers.weightReg,index,prob,read_word]
  exact ⟨Nat.lt_of_lt_of_le (by omega) hi,Nat.lt_of_lt_of_le (by omega) hp⟩

def slotRegisters : List RegName := ["slot","route","prob","selected","active","weight"]

theorem slot_preserves (M : Algebra Ext) (token expert slot route : Nat) (active : Bool) (weight word : Ext)
    (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat route)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 word)
    (d : TileDType) (shape : TileShape) (reg : RegName) (untouched : reg ∉ slotRegisters) :
    (chooseSlot M token expert slot route active weight word s registers index prob).val.regs d shape reg =
      s.regs d shape reg := by
  have different (name : RegName) (h : name∈slotRegisters) : reg≠name := by
    intro eq
    exact untouched (eq.symm ▸ h)
  simp only [chooseSlot, if_neg (different "slot" (by decide)),
    if_neg (different "route" (by decide)), if_neg (different "prob" (by decide)),
    if_neg (different "selected" (by decide)), if_neg (different "active" (by decide)),
    if_neg (different "weight" (by decide))]

/-! ### The weight carried through the slots -/

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single in
theorem back_add16n (a b : ℝ) :
    back.binary none .bf16 .add (.fin a) (.fin b) = nearestIn ⟨8, 127, -134⟩ (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.add]

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single in
theorem literal16_zero : back.literal none .bf16 0.0 = Ext.fin 0 := by
  have h : back.literal none .bf16 0.0 = nearestIn ⟨8, 127, -134⟩ 0 := by
    simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
      format, nearest, kindFormat]
    norm_num
  rw [h, nearestIn_zero]

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single in
theorem weight_kept (slot : Nat) : nearestIn f8 (weightReal slot) = Ext.fin (weightReal slot) := by
  unfold weightReal
  split_ifs
  · exact near8 207 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact near8 207 (-9) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

/-- The slot at which an expert among `0, …, 5` is chosen. -/
def slotOf (expert : Nat) : Nat := if expert = 5 then 0 else expert + 1

theorem pick_iff (slot expert : Nat) (inside : slot < 6) :
    pick slot = expert ↔ expert < 6 ∧ slot = slotOf expert := by
  unfold pick slotOf
  by_cases z : slot = 0 <;> by_cases f : expert = 5 <;> simp [z, f] <;> omega

/-- Whether the expert was selected before slot `k`, and the weight carried so far. -/
def seen (expert k : Nat) : Prop := expert < 6 ∧ slotOf expert < k

instance (expert k : Nat) : Decidable (seen expert k) := by unfold seen; infer_instance

def weightThrough (expert k : Nat) : Ext :=
  if seen expert k then Ext.fin (weightReal (slotOf expert)) else Ext.fin 0

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single in
theorem next_weight (rest : Algebra Ext) (expert k : Nat) (inside : k < 6) :
    (profile rest).binary none .bf16 .add (weightThrough expert k)
      (if pick k = expert then weight16 k else (profile rest).literal none .bf16 0.0) =
      weightThrough expert (k+1) := by
  show back.binary none .bf16 .add _ (if pick k = expert then weight16 k else back.literal none .bf16 0.0) = _
  by_cases hit : pick k = expert
  · obtain ⟨small, at_k⟩ := (pick_iff k expert inside).mp hit
    have before : ¬ seen expert k := by unfold seen; omega
    have after : seen expert (k+1) := by unfold seen; omega
    rw [if_pos hit, weightThrough, if_neg before, weightThrough, if_pos after, weight16, back_add16n,
      zero_add, ← at_k, weight_kept]
  · rw [if_neg hit, literal16_zero]
    have same : seen expert k ↔ seen expert (k+1) := by
      have h := pick_iff k expert inside
      unfold seen; constructor
      · intro ⟨a, b⟩; exact ⟨a, by omega⟩
      · intro ⟨a, b⟩; refine ⟨a, ?_⟩
        by_contra c
        exact hit (h.mpr ⟨a, by omega⟩)
    unfold weightThrough
    by_cases now : seen expert k
    · rw [if_pos now, if_pos (same.mp now), back_add16n, add_zero, weight_kept]
    · rw [if_neg now, if_neg (fun h => now (same.mpr h)), back_add16n, add_zero, nearestIn_zero]

theorem next_active (expert k : Nat) (inside : k < 6) :
    (decide (seen expert k) || decide (pick k = expert)) = decide (seen expert (k+1)) := by
  have h := pick_iff k expert inside
  by_cases a : seen expert k
  · have b : seen expert (k+1) := by unfold seen at a ⊢; omega
    simp [a, b]
  · by_cases hit : pick k = expert
    · have b : seen expert (k+1) := by unfold seen; have := h.mp hit; omega
      simp [a, b, hit]
    · have b : ¬ seen expert (k+1) := by
        unfold seen at a ⊢; intro ⟨x, y⟩
        exact hit (h.mpr ⟨x, by omega⟩)
      simp [a, b, hit]

theorem scan_slots (rest : Algebra Ext) (token expert slot : Nat) (s : State Ext) (base : slot≤6)
    (ready : SelectRegisters token expert (decide (seen expert slot)) (weightThrough expert slot) s)
    (indices : ∀ j, j<6 → s.mem "route_index" (token*6+j)=Cell.mk .nat (pick j))
    (weights : ∀ j, j<6 → s.mem "route_prob" (token*6+j)=Cell.mk .bf16 (weight16 j))
    (b : RegionName→Nat) (tokenFits : token<16)
    (hi : 96≤b "route_index") (hp : 96≤b "route_prob") :
    ∃ t, range (profile rest) "slot" slot 6 1 packingSlot s=some t ∧
      Safety.rangeSafe (profile rest) b "slot" slot 6 1 packingSlot s ∧
      SelectRegisters token expert (decide (seen expert 6)) (weightThrough expert 6) t ∧
      t.mem=s.mem ∧ ∀ d shape reg, reg∉slotRegisters → t.regs d shape reg=s.regs d shape reg := by
  by_cases inside : slot<6
  · let picked := chooseSlot (profile rest) token expert slot (pick slot) _ _ (weight16 slot) s ready
      (indices slot inside) (weights slot inside)
    have regs := slot_registers (profile rest) token expert slot (pick slot) _ _ (weight16 slot) s ready
      (indices slot inside) (weights slot inside)
    rw [next_active expert slot inside, next_weight rest expert slot inside] at regs
    have mem : picked.val.mem=s.mem := rfl
    obtain ⟨t,ran,safe,regsT,memT,frameT⟩ := scan_slots rest token expert (slot+1) picked.val
      (by omega) regs (fun j fit=>by rw [mem]; exact indices j fit) (fun j fit=>by rw [mem]; exact weights j fit)
      b tokenFits hi hp
    refine ⟨t,?_,?_,regsT,memT.trans mem,?_⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,picked.property,bind,Option.bind,ran]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,picked.property]
      exact ⟨slot_safe (profile rest) token expert slot (pick slot) _ _ (weight16 slot) s ready (indices slot inside)
        (weights slot inside) tokenFits inside b hi hp,safe⟩
    · intro d shape reg unused
      exact (frameT d shape reg unused).trans
        (slot_preserves (profile rest) token expert slot (pick slot) _ _ (weight16 slot) s ready (indices slot inside)
          (weights slot inside) d shape reg unused)
  · have finish : slot=6 := by omega
    subst slot
    exact ⟨s,by rw [range.eq_1]; simp,by rw [Safety.rangeSafe.eq_1]; simp,ready,rfl,fun _ _ _ _=>rfl⟩
termination_by 6-slot
decreasing_by omega

end
end VeriTile.Triton.FP.GroupedMoE.OnG
