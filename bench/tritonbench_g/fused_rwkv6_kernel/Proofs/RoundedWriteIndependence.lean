import bench.tritonbench_g.fused_rwkv6_kernel.Proofs.LegacyFPEquiv
import bench.tritonbench_g.fused_rwkv6_kernel.FPEquiv
namespace VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural FusedRwkv6Kernel
open Source SourceCells
noncomputable section
attribute [local instance] Classical.propDecidable
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def ReadEq (s t : State RoundedExt.Ext) : Prop := ∀ (r : RegionName) (b : Nat), r ≠ "o" → r ≠ "ht" → s.mem r b = t.mem r b

private theorem input_eq (c : Shape) (s t : State RoundedExt.Ext) (h : ReadEq s t) :
    FusedRwkv6Kernel.inputs c (memory s)=FusedRwkv6Kernel.inputs c (memory t) := by
  have q : ∀ b,s.mem "q" b=t.mem "q" b:=fun b=>h "q" b (by decide) (by decide)
  have k : ∀ b,s.mem "k" b=t.mem "k" b:=fun b=>h "k" b (by decide) (by decide)
  have v : ∀ b,s.mem "v" b=t.mem "v" b:=fun b=>h "v" b (by decide) (by decide)
  have w : ∀ b,s.mem "w" b=t.mem "w" b:=fun b=>h "w" b (by decide) (by decide)
  have u : ∀ b,s.mem "u" b=t.mem "u" b:=fun b=>h "u" b (by decide) (by decide)
  have h0 : ∀ b,s.mem "h0" b=t.mem "h0" b:=fun b=>h "h0" b (by decide) (by decide)
  simp [FusedRwkv6Kernel.inputs,memory,regionName,q,k,v,w,u,h0]

private theorem row_eq (M : Algebra RoundedExt.Ext) (c : Shape) (s t : State RoundedExt.Ext)
    (h : ReadEq s t) (pids : s.pids=t.pids) (scale : RoundedExt.Ext) (n : Nat) :
    rowValues M c s scale n=rowValues M c t scale n := by
  unfold rowValues terms
  rw [input_eq c s t h,pids]

private theorem carry_eq (M : Algebra RoundedExt.Ext) (c : Shape) (s t : State RoundedExt.Ext)
    (h : ReadEq s t) (pids : s.pids=t.pids) (n : Nat) :
    carry M c s n=carry M c t n := by
  unfold carry
  rw [input_eq c s t h,pids]

private theorem fold_agree {ι β : Type} (lanes : List ι) (active : ι→Bool)
    (reg : RegionName) (address : ι→Nat) (value : ι→β) (m n : RegionName→Nat→β)
    (r : RegionName) (b : Nat)
    (h : m r b=n r b ∨ ∃ i∈lanes,active i=Bool.true ∧ r=reg ∧ b=address i) :
    (lanes.foldl (fun current i=>if active i then fun r b=>if r=reg ∧ b=address i then value i else current r b else current) m) r b =
    (lanes.foldl (fun current i=>if active i then fun r b=>if r=reg ∧ b=address i then value i else current r b else current) n) r b := by
  induction lanes generalizing m n with
  | nil=> simpa using h
  | cons i is ih=>
    simp only [List.foldl_cons]
    apply ih
    rcases h with eq|⟨j,hj,ha,hr,hb⟩
    · left
      split_ifs <;> simp_all
    · rcases List.mem_cons.mp hj with rfl|hj
      · left
        simp [ha,hr,hb]
      · exact Or.inr ⟨j,hj,ha,hr,hb⟩

private theorem loops_equal (M : Algebra RoundedExt.Ext) (c : Shape) (s t : State RoundedExt.Ext)
    (h : ReadEq s t) (pids : s.pids=t.pids) (scale : RoundedExt.Ext)
    (n : Nat) (r : FusedRwkv6Kernel.Region) (b : Nat)
    (hit : s.mem (regionName r) b=t.mem (regionName r) b ∨ ∃ j<n, PartialWrite c (program s) j r b) :
    loopMemory M c s scale n (regionName r) b=loopMemory M c t scale n (regionName r) b := by
  induction n with
  | zero=> simpa [loopMemory] using hit
  | succ n ih=>
    rw [loopMemory,loopMemory]
    have masks : valueMask c s=valueMask c t := by unfold valueMask; rw [pids]
    have addr : outputBase c s=outputBase c t := by unfold outputBase; rw [pids]
    unfold rowWrite
    rw [←masks,←addr,←row_eq M c s t h pids scale n]
    apply fold_agree
    rcases hit with eq|⟨j,hj,hw⟩
    · exact Or.inl (ih (Or.inl eq))
    · by_cases last : j=n
      · subst j
        exact Or.inr ((row_hit c s n r b).mpr hw)
      · exact Or.inl (ih (Or.inr ⟨j,by omega,hw⟩))

theorem write_equal (M : Algebra RoundedExt.Ext) (c : Shape) (s t : State RoundedExt.Ext)
    (h : ReadEq s t) (pids : s.pids=t.pids) (scale : RoundedExt.Ext)
    (r : FusedRwkv6Kernel.Region) (b : Nat)
    (hit : Writes c (program s) r b) :
    finalMemory M c s scale (regionName r) b=finalMemory M c t scale (regionName r) b := by
  by_cases last : c.final=Bool.true
  · simp only [finalMemory,if_pos last]
    have vm : valueMask c s=valueMask c t := by unfold valueMask; rw [pids]
    have km : keyMask c s=keyMask c t := by unfold keyMask; rw [pids]
    have addr : terminalAddress c s=terminalAddress c t := by unfold terminalAddress; rw [pids]
    have value : terminalValue M c s=terminalValue M c t := by unfold terminalValue; rw [carry_eq M c s t h pids]
    rw [←vm,←km,←addr,←value]
    apply fold_agree
    rcases hit with part|finish
    · exact Or.inl (loops_equal M c s t h pids scale c.T r b (Or.inr part))
    · exact Or.inr ((terminal_hit c s r b last).mpr finish)
  · simp only [finalMemory,if_neg last]
    apply loops_equal M c s t h pids scale
    rcases hit with part|finish
    · exact Or.inr part
    · exact False.elim (last finish.1)

#axiomsClean write_equal
end
end VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
