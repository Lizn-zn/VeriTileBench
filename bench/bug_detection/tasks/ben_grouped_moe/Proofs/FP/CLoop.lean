import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CBranchValue
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CBranchSafe

/-! The candidate's expert loop on the sample input: experts `0, …, 5` each
pack all sixteen tokens and run the width-16 branch; the others pack none
and skip every branch. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (packing groupedBranches packInit packTokenCode pack_parts)
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

structure CBounds (b : RegionName → Nat) : Prop where
  base : Bounds b
  packedToken : 16≤b "packed_token"
  packedWeight : 16≤b "packed_weight"

structure LoopReady (s : State Ext) (expert : Nat) : Prop where
  shared : SharedReady s
  sample : SampleMemory s.mem
  routes : RouteCells s.mem
  out : s.mem "out" 0=Cell.mk .bf16 (Ext.fin (candReal expert))

theorem kept_inputs (a b : RegionName → Nat → Cell Ext) (sample : SampleMemory a) (routes : RouteCells a)
    (frame : ∀ (r : RegionName) i, r≠"out" → r≠"packed_token" → r≠"packed_weight" → b r i=a r i) :
    SampleMemory b ∧ RouteCells b ∧ xValues b=xValues a := by
  refine ⟨⟨?_,?_,?_,?_,?_,?_,?_,?_⟩,⟨?_,?_⟩,?_⟩
  · intro i; rw [frame "x" i (by decide) (by decide) (by decide)]; exact sample.token i
  · intro i; rw [frame "router" i (by decide) (by decide) (by decide)]; exact sample.router i
  · intro i; rw [frame "gate" i (by decide) (by decide) (by decide)]; exact sample.gate i
  · intro i; rw [frame "up" i (by decide) (by decide) (by decide)]; exact sample.up i
  · intro i; rw [frame "down" i (by decide) (by decide) (by decide)]; exact sample.down i
  · intro i; rw [frame "shared_gate" i (by decide) (by decide) (by decide)]; exact sample.sharedGate i
  · intro i; rw [frame "shared_up" i (by decide) (by decide) (by decide)]; exact sample.sharedUp i
  · intro i; rw [frame "shared_down" i (by decide) (by decide) (by decide)]; exact sample.sharedDown i
  · intro t ht j hj; rw [frame "route_index" _ (by decide) (by decide) (by decide)]; exact routes.index t ht j hj
  · intro t ht j hj; rw [frame "route_prob" _ (by decide) (by decide) (by decide)]; exact routes.weight t ht j hj
  · funext i; simp only [xValues]; rw [frame "x" _ (by decide) (by decide) (by decide)]

theorem kept_axes (a b : State Ext) (axes : Axes a)
    (frame : ∀ d sh (n : RegName), n∈["t","h","e","j","k","x"] → b.regs d sh n=a.regs d sh n) : Axes b := by
  constructor
  · rw [frame _ _ "t" (by decide)]; exact axes.tokens
  · rw [frame _ _ "h" (by decide)]; exact axes.hidden
  · rw [frame _ _ "e" (by decide)]; exact axes.experts
  · rw [frame _ _ "j" (by decide)]; exact axes.slots
  · rw [frame _ _ "k" (by decide)]; exact axes.intermediate

theorem expert_body (rest : Algebra Ext) (b : RegionName → Nat) (valid : CBounds b)
    (expert : Nat) (inside : expert<128) (s : State Ext) (ready : LoopReady s expert) :
    ∃ t, Trace (profile rest) b (packing++groupedBranches) (s.setReg "expert" .nat [] (fun _=>expert)) t ∧
      LoopReady t (expert+1) := by
  let s1 := s.setReg "expert" .nat [] (fun _=>expert)
  have current : s1.regs .nat [] "expert"=some (fun _=>expert) := by simp [s1,State.setReg]
  have mem1 : s1.mem=s.mem := rfl
  have regs1 : ∀ d sh (n : RegName), n∈["t","h","e","j","k","x"] → s1.regs d sh n=s.regs d sh n := by
    intro d sh n named
    simp only [List.mem_cons,List.not_mem_nil,or_false] at named
    have away : n≠"expert" := by rcases named with h|h|h|h|h|h <;> (subst h; decide)
    simp [s1,State.setReg,away]
  obtain ⟨t1,packed,count,cells,regsPack,memPack⟩ := pack_trace rest expert b valid.base.index
    valid.base.probability valid.packedToken valid.packedWeight s1 current (by rw [mem1]; exact ready.routes)
  have regsT1 : ∀ d sh (n : RegName), n∈["t","h","e","j","k","x","expert"] → t1.regs d sh n=s1.regs d sh n := by
    intro d sh n named
    simp only [List.mem_cons,List.not_mem_nil,or_false] at named
    apply regsPack
    · rcases named with h|h|h|h|h|h|h <;> (subst h; decide)
    · rcases named with h|h|h|h|h|h|h <;> (subst h; decide)
    · rcases named with h|h|h|h|h|h|h <;> (subst h; decide)
  have frame1 : ∀ (r : RegionName) i, r≠"out" → r≠"packed_token" → r≠"packed_weight" → t1.mem r i=s.mem r i :=
    fun r i _ a c=>memPack r i a c
  obtain ⟨sample1,routes1,x1⟩ := kept_inputs s.mem t1.mem ready.sample ready.routes frame1
  have axes1 : Axes t1 := kept_axes s t1 ready.shared.axes (fun d sh n named=>
    (regsT1 d sh n (by simp only [List.mem_cons] at named ⊢; tauto)).trans (regs1 d sh n named))
  have expert1 : t1.regs .nat [] "expert"=some (fun _=>expert) := (regsT1 _ _ "expert" (by decide)).trans current
  have out1 : t1.mem "out" 0=s.mem "out" 0 := memPack "out" 0 (by decide) (by decide)
  have x1reg : t1.regs .bf16 [16,2048] "x"=some (xValues t1.mem) := by
    rw [regsT1 _ _ "x" (by decide), regs1 _ _ "x" (by decide), x1]; exact ready.shared.input
  by_cases active : expert<6
  · have allPacked : packAmount expert 16=16 := by simp [packAmount,active]
    rw [allPacked] at count cells
    have ran2 := (runBranch rest expert t1 axes1 expert1).property
    have cell2 := branch_cell rest expert t1 axes1 expert1 cells.index
    have frame2 := branch_frame rest expert t1 axes1 expert1
    have regs2 := branch_registers rest expert t1 axes1 expert1
    generalize (runBranch rest expert t1 axes1 expert1).val=t2 at ran2 cell2 frame2 regs2
    have branch : Trace (profile rest) b (VeriTile.Triton.FP.GroupedMoE.branchCode 16) t1 t2 :=
      ⟨ran2,branch_safe rest expert inside b valid.packedToken valid.packedWeight valid.base.token
        valid.base.gate valid.base.up valid.base.down valid.base.output t1 axes1 expert1 cells.index⟩
    refine ⟨t2,packed.concat (full_selected_branch (profile rest) b t1 t2 count branch),?_⟩
    obtain ⟨sample2,routes2,x2⟩ := kept_inputs t1.mem t2.mem sample1 routes1 (fun r i a _ _=>frame2 r i a)
    have keep2 : ∀ d sh (n : RegName), n∈["t","h","e","j","k","x"] → t2.regs d sh n=t1.regs d sh n := by
      intro d sh n named
      apply regs2
      simp only [List.mem_cons,List.not_mem_nil,or_false] at named
      rcases named with h|h|h|h|h|h <;> (subst h; decide)
    refine ⟨⟨kept_axes t1 t2 axes1 keep2,?_⟩,sample2,routes2,?_⟩
    · rw [keep2 _ _ "x" (by decide), x2]; exact x1reg
    · rw [cell2, branch_lane rest expert active t1.mem sample1 cells.index cells.weight (by rw [out1]; exact ready.out)]
  · have nonePacked : packAmount expert 16=0 := by simp [packAmount,active]
    rw [nonePacked] at count
    refine ⟨t1,by simpa using packed.concat (no_selected_branch (profile rest) b t1 count),?_⟩
    refine ⟨⟨axes1,x1reg⟩,sample1,routes1,?_⟩
    have same : candReal (expert+1)=candReal expert := by
      unfold candReal; simp only [show expert ≠ 0 by omega, show expert+1 ≠ 0 by omega,
        show expert ≠ 1 by omega, show expert+1 ≠ 1 by omega, show ¬ expert < 6 from active,
        show ¬ expert+1 < 6 by omega, if_false]
    rw [same, out1]; exact ready.out

end
end VeriTile.Triton.FP.GroupedMoE.OnG
