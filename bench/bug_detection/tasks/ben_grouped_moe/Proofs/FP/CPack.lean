import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CSlot
import bench.support.FP.Lemmas.StableTopK.Trace
/-! The candidate's packing loop for one expert: every token selects each of
the experts `0, …, 5` exactly once, so these experts pack all sixteen tokens
with the bf16 weight of the slot where they were picked; no other expert packs
any token. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (packingSlot packTokenCode packing candidateExpertBody tokenInit packWrite packInit
  pack_parts token_parts)
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 7800000
set_option linter.unusedSimpArgs false

def resetCount (s : State Ext) : State Ext := s.setReg "count" .nat [] (fun _=>0)

theorem initial_count (M : Algebra Ext) (s : State Ext) : run M packInit s=some (resetCount s) := by
  simp [packInit,packing,candidateExpertBody,VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,resetCount]

theorem initial_safe (M : Algebra Ext) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList M b packInit s := by
  simp [packInit,packing,candidateExpertBody,VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,
    ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
    Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind]

def selectStage (M : Algebra Ext) (s : State Ext) : {t : State Ext // run M tokenInit s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [tokenInit,packTokenCode,packing,candidateExpertBody,
    VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind]
  all_goals rfl

theorem select_weight (rest : Algebra Ext) (s : State Ext) :
    (selectStage (profile rest) s).val.regs .bf16 [] "weight" = some (fun _ => Ext.fin 0) := by
  simp [selectStage, State.setReg]
  funext i
  show VeriTile.Bench.RoundedExt.Single.back.cast none .real .bf16
    (VeriTile.Bench.RoundedExt.Single.back.literal none .real 0.0) = _
  rw [VeriTile.Bench.RoundedExt.Single.back_literal_none, show (0.0 : ℝ) = 0 by norm_num,
    VeriTile.Bench.RoundedExt.Single.nearestIn_zero, VeriTile.Bench.RoundedExt.Single.back_cast16,
    VeriTile.Bench.RoundedExt.Single.nearestIn_zero]

theorem select_active (M : Algebra Ext) (s : State Ext) :
    (selectStage M s).val.regs .bool [] "active" = some (fun _ => Bool.false) := by
  simp [selectStage, State.setReg]

theorem select_frame (M : Algebra Ext) (s : State Ext) (d : TileDType) (shape : TileShape) (n : RegName)
    (a : n ≠ "active") (w : n ≠ "weight") :
    (selectStage M s).val.regs d shape n = s.regs d shape n := by
  simp [selectStage, State.setReg, a, w]

theorem select_mem (M : Algebra Ext) (s : State Ext) : (selectStage M s).val.mem = s.mem := rfl

theorem select_safe (M : Algebra Ext) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList M b tokenInit s := by
  simp [tokenInit,packTokenCode,packing,candidateExpertBody,
    VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind]

def appendPacked (s : State Ext) (count token : Nat) (active : Bool) (weight : Ext) : State Ext :=
  if active then
    let tokens := s.write "packed_token" count (Cell.mk .nat token)
    let weights := tokens.write "packed_weight" count (Cell.mk .bf16 weight)
    weights.setReg "count" .nat [] (fun _=>count+1)
  else s

theorem run_append_packed (M : Algebra Ext) (token expert count : Nat)
    (active : Bool) (weight : Ext) (s : State Ext)
    (ready : SelectRegisters token expert active weight s)
    (current : s.regs .nat [] "count"=some (fun _=>count)) :
    run M packWrite s=some (appendPacked s count token active weight) := by
  cases active <;>
    simp [packWrite,packTokenCode,packing,candidateExpertBody,
      VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,bop,Region.cast,
      State.setReg,State.write,store,TileShape.allIndices,State.scatter_regs,ready.activeReg,ComputeDType.eraseDType,
      ready.tokenReg,ready.weightReg,current,appendPacked]
  rfl

theorem append_packed_safe (M : Algebra Ext) (token expert count : Nat)
    (active : Bool) (weight : Ext) (s : State Ext)
    (ready : SelectRegisters token expert active weight s)
    (current : s.regs .nat [] "count"=some (fun _=>count))
    (b : RegionName→Nat) (ht : active = Bool.true → count<b "packed_token")
    (hw : active = Bool.true → count<b "packed_weight") :
    Safety.traceSafeList M b packWrite s := by
  cases active <;>
    simp [packWrite,packTokenCode,packing,candidateExpertBody,
      VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate,ComputeKernel.surfaceBody,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
      Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,Option.bind,numeric,bop,Region.cast,State.setReg,store,
      TileShape.allIndices,State.scatter_regs,State.write,ComputeDType.eraseDType,ready.activeReg,ready.tokenReg,
      ready.weightReg,current]
  simpa using And.intro (ht rfl) (hw rfl)

/-! ### One token and the token loop -/

def packAmount (expert accumulated : Nat) := if expert<6 then accumulated else 0

def packedWord (expert : Nat) : Ext := Ext.fin (weightReal (slotOf expert))

structure RouteCells (mem : RegionName→Nat→Cell Ext) : Prop where
  index : ∀ token<16, ∀ slot<6, mem "route_index" (token*6+slot)=Cell.mk .nat (pick slot)
  weight : ∀ token<16, ∀ slot<6, mem "route_prob" (token*6+slot)=Cell.mk .bf16 (weight16 slot)

structure PackedCells (size : Nat) (word : Ext) (mem : RegionName→Nat→Cell Ext) : Prop where
  index : ∀ i<size, mem "packed_token" i=Cell.mk .nat i
  weight : ∀ i<size, mem "packed_weight" i=Cell.mk .bf16 word

theorem packed_empty (word : Ext) (mem : RegionName→Nat→Cell Ext) : PackedCells 0 word mem := by
  constructor <;> intro i impossible <;> omega

theorem seen_all (expert : Nat) : seen expert 6 ↔ expert < 6 := by
  unfold seen slotOf; constructor
  · exact fun h => h.1
  · intro h; refine ⟨h, ?_⟩; split <;> omega

private theorem append_slots (s : State Ext) (expert token : Nat)
    (old : PackedCells (packAmount expert token) (packedWord expert) s.mem) :
    PackedCells (packAmount expert (token+1)) (packedWord expert)
      (appendPacked s (packAmount expert token) token (decide (seen expert 6))
        (weightThrough expert 6)).mem := by
  by_cases active : expert<6
  · have sn : seen expert 6 := (seen_all expert).mpr active
    simp only [packAmount,if_pos active,decide_eq_true sn,appendPacked,if_true,weightThrough,if_pos sn,
      State.setReg_mem,State.write]
    constructor
    · intro i within
      by_cases last : i=token
      · subst i
        simp
      · simp [last,Ne.symm last]
        exact old.index i (by unfold packAmount; simp [active]; omega)
    · intro i within
      by_cases last : i=token
      · subst i
        simp [packedWord]
      · simp [last,Ne.symm last]
        exact old.weight i (by unfold packAmount; simp [active]; omega)
  · have sn : ¬ seen expert 6 := fun h => active ((seen_all expert).mp h)
    simpa [packAmount,active,appendPacked,sn] using old

private theorem append_count (s : State Ext) (expert token : Nat) (weight : Ext)
    (holds : s.regs .nat [] "count"=some (fun _=>packAmount expert token)) :
    (appendPacked s (packAmount expert token) token (decide (seen expert 6)) weight).regs .nat [] "count" =
      some (fun _=>packAmount expert (token+1)) := by
  by_cases active : expert<6
  · have sn : seen expert 6 := (seen_all expert).mpr active
    simp [appendPacked,packAmount,active,sn]
  · have sn : ¬ seen expert 6 := fun h => active ((seen_all expert).mp h)
    simpa [appendPacked,packAmount,active,sn] using holds

theorem token_run (rest : Algebra Ext) (expert token : Nat) (b : RegionName→Nat)
    (tokenFits : token<16) (hi : 96≤b "route_index") (hp : 96≤b "route_prob")
    (ht : 16≤b "packed_token") (hw : 16≤b "packed_weight") (s : State Ext)
    (current : s.regs .nat [] "expert"=some (fun _=>expert))
    (count : s.regs .nat [] "count"=some (fun _=>packAmount expert token))
    (source : RouteCells s.mem) (packed : PackedCells (packAmount expert token) (packedWord expert) s.mem) :
    ∃ t, Trace (profile rest) b packTokenCode (s.setReg "token" .nat [] (fun _=>token)) t ∧
      t.regs .nat [] "count"=some (fun _=>packAmount expert (token+1)) ∧
      PackedCells (packAmount expert (token+1)) (packedWord expert) t.mem ∧
      (∀ (r : RegionName) i, r≠"packed_token" → r≠"packed_weight" → t.mem r i=s.mem r i) ∧
      (∀ d shape n, n≠"token" → n≠"count" → n∉slotRegisters → t.regs d shape n=s.regs d shape n) := by
  let fed := s.setReg "token" .nat [] (fun _=>token)
  let init := selectStage (profile rest) fed
  have first : Trace (profile rest) b tokenInit fed init.val := ⟨init.property,select_safe (profile rest) b fed⟩
  have ready : SelectRegisters token expert (decide (seen expert 0)) (weightThrough expert 0) init.val := by
    have none0 : ¬ seen expert 0 := by unfold seen; omega
    constructor
    · rw [select_frame _ _ _ _ _ (by decide) (by decide)]; simp [fed, State.setReg]
    · rw [select_frame _ _ _ _ _ (by decide) (by decide)]; simpa [fed, State.setReg] using current
    · rw [select_active]; simp [none0]
    · rw [select_weight]; simp [weightThrough, none0]
  obtain ⟨middle,ran,safe,selected,mem,frame⟩ := scan_slots rest token expert 0 init.val
    (by decide) ready (fun j inside=>by rw [select_mem]; exact source.index token tokenFits j inside)
    (fun j inside=>by rw [select_mem]; exact source.weight token tokenFits j inside)
    b tokenFits hi hp
  have countMiddle : middle.regs .nat [] "count"=some (fun _=>packAmount expert token) := by
    rw [frame .nat [] "count" (by decide), select_frame _ _ _ _ _ (by decide) (by decide)]
    simpa [fed,State.setReg] using count
  let result := appendPacked middle (packAmount expert token) token (decide (seen expert 6))
    (weightThrough expert 6)
  have safeCount (n : Nat) (bound : 16≤n) (on : decide (seen expert 6)=Bool.true) :
      packAmount expert token<n := by
    have active : expert<6 := (seen_all expert).mp (of_decide_eq_true on)
    simp only [packAmount,if_pos active]
    omega
  have store : Trace (profile rest) b packWrite middle result :=
    ⟨run_append_packed (profile rest) token expert _ _ _ middle selected countMiddle,
      append_packed_safe (profile rest) token expert _ _ _ middle selected countMiddle b
        (safeCount _ ht) (safeCount _ hw)⟩
  have previous : PackedCells (packAmount expert token) (packedWord expert) middle.mem := by
    rw [mem, select_mem]
    exact packed
  refine ⟨result,?_,append_count middle expert token _ countMiddle,append_slots middle expert token previous,?_,?_⟩
  · rw [token_parts]
    exact first.concat ((Trace.rangeStmt ran safe).concat store)
  · intro r i awayT awayW
    have unchanged : result.mem r i=middle.mem r i := by
      by_cases active : decide (seen expert 6) = Bool.true <;>
        simp [result,appendPacked,active,State.write,awayT,awayW]
    rw [unchanged, mem, select_mem]
    rfl
  · intro d shape n notToken notCount notSlot
    have unrelated (name : RegName) (present : name∈slotRegisters) : n≠name := by
      intro eq
      exact notSlot (eq.symm ▸ present)
    have middleFrame : middle.regs d shape n=s.regs d shape n := by
      rw [frame d shape n notSlot, select_frame _ _ _ _ _ (unrelated "active" (by decide)) (unrelated "weight" (by decide))]
      simp [fed,State.setReg,notToken]
    by_cases active : decide (seen expert 6) = Bool.true <;>
      simpa [result,appendPacked,active,State.setReg,State.write,notCount] using middleFrame

theorem pack_loop (rest : Algebra Ext) (expert nextIndex : Nat) (b : RegionName→Nat)
    (inside : nextIndex≤16) (hi : 96≤b "route_index") (hp : 96≤b "route_prob")
    (ht : 16≤b "packed_token") (hw : 16≤b "packed_weight") (s : State Ext)
    (current : s.regs .nat [] "expert"=some (fun _=>expert))
    (count : s.regs .nat [] "count"=some (fun _=>packAmount expert nextIndex))
    (routes : RouteCells s.mem)
    (prefixCells : PackedCells (packAmount expert nextIndex) (packedWord expert) s.mem) :
    ∃ t, range (profile rest) "token" nextIndex 16 1 packTokenCode s=some t ∧
      Safety.rangeSafe (profile rest) b "token" nextIndex 16 1 packTokenCode s ∧
      t.regs .nat [] "count"=some (fun _=>packAmount expert 16) ∧
      PackedCells (packAmount expert 16) (packedWord expert) t.mem ∧
      (∀ (r : RegionName) i, r≠"packed_token" → r≠"packed_weight" → t.mem r i=s.mem r i) ∧
      (∀ d shape (n : RegName), n≠"token" → n≠"count" → n∉slotRegisters → t.regs d shape n=s.regs d shape n) := by
  by_cases keep : nextIndex<16
  · obtain ⟨after,taken,nextCount,nextCells,mem,regs⟩ :=
      token_run rest expert nextIndex b keep hi hp ht hw s current count routes prefixCells
    have nextExpert : after.regs .nat [] "expert"=some (fun _=>expert) := by
      rw [regs .nat [] "expert" (by decide) (by decide) (by decide)]
      exact current
    have nextRoutes : RouteCells after.mem := by
      constructor
      · intro row bound slot valid
        rw [mem "route_index" _ (by decide) (by decide)]
        exact routes.index row bound slot valid
      · intro row bound slot valid
        rw [mem "route_prob" _ (by decide) (by decide)]
        exact routes.weight row bound slot valid
    obtain ⟨t,ran,safe,finalCount,finalCells,tailMem,tailRegs⟩ := pack_loop rest expert (nextIndex+1) b
      (by omega) hi hp ht hw after nextExpert nextCount nextRoutes nextCells
    refine ⟨t,?_,?_,finalCount,finalCells,?_,?_⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,keep,if_true,taken.ran,bind,Option.bind,ran]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,keep,if_true,taken.ran]
      exact ⟨taken.safe,safe⟩
    · intro r i unchangedT unchangedW
      exact (tailMem r i unchangedT unchangedW).trans (mem r i unchangedT unchangedW)
    · intro d shape n unchangedT unchangedC unchangedS
      exact (tailRegs d shape n unchangedT unchangedC unchangedS).trans (regs d shape n unchangedT unchangedC unchangedS)
  · have done : nextIndex=16 := by omega
    subst nextIndex
    exact ⟨s,by rw [range.eq_1]; simp,by rw [Safety.rangeSafe.eq_1]; simp,count,prefixCells,
      fun _ _ _ _=>rfl,fun _ _ _ _ _ _=>rfl⟩
termination_by 16-nextIndex
decreasing_by omega

theorem pack_trace (rest : Algebra Ext) (expert : Nat) (b : RegionName→Nat)
    (hi : 96≤b "route_index") (hp : 96≤b "route_prob")
    (ht : 16≤b "packed_token") (hw : 16≤b "packed_weight") (s : State Ext)
    (current : s.regs .nat [] "expert"=some (fun _=>expert)) (routes : RouteCells s.mem) :
    ∃ t, Trace (profile rest) b packing s t ∧
      t.regs .nat [] "count"=some (fun _=>packAmount expert 16) ∧
      PackedCells (packAmount expert 16) (packedWord expert) t.mem ∧
      (∀ d shape (n : RegName), n≠"token" → n≠"count" → n∉slotRegisters → t.regs d shape n=s.regs d shape n) ∧
      (∀ (r : RegionName) i, r≠"packed_token" → r≠"packed_weight" → t.mem r i=s.mem r i) := by
  let start := resetCount s
  have ran : Trace (profile rest) b packInit s start := ⟨initial_count _ s,initial_safe _ b s⟩
  have expertStart : start.regs .nat [] "expert"=some (fun _=>expert) := by
    simpa [start,resetCount,State.setReg] using current
  have countStart : start.regs .nat [] "count"=some (fun _=>packAmount expert 0) := by
    simp [start,resetCount,packAmount,State.setReg]
  have empty : PackedCells (packAmount expert 0) (packedWord expert) start.mem := by
    simpa [packAmount] using packed_empty (packedWord expert) start.mem
  obtain ⟨done,selected,safe,count,cells,memory,regs⟩ := pack_loop rest expert 0 b (Nat.zero_le _)
    hi hp ht hw start expertStart countStart routes empty
  refine ⟨done,?_,count,cells,?_,memory⟩
  · rw [pack_parts]
    exact ran.concat (Trace.rangeStmt selected safe)
  · intro d shape n a c sl
    rw [regs d shape n a c sl]
    simp [start,resetCount,State.setReg,c]

end
end VeriTile.Triton.FP.GroupedMoE.OnG
