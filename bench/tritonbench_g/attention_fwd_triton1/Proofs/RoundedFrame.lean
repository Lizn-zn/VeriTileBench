import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedTermInterpretation
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001 SharedStep TermBody
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def writes (c : Shape) (flag : Bool) (head : Nat) (r : RegionName) (off : Nat) : Prop :=
  (r="o" ∧ ∃ chunk<c.chunks, ∃ (i : Fin 32) (j : Fin c.D),chunk*32+i.val<c.T ∧ off=mainAddress c head chunk i.val j.val) ∨
  (flag=Bool.true ∧ r="h" ∧ ∃ chunk<c.chunks, ∃ (i j : Fin c.D),off=historyAddress c head chunk i.val j.val)

theorem one_frame (c : Shape) (scale : ℝ) (head chunk : Nat) (flag ifcond : Bool)
    (s : State (Term Ext)) (carry : Matrix Ext c.D c.D) (hchunk : chunk<c.chunks)
    (reg : RegionName) (off : Nat) (outside : ¬writes c flag head reg off) :
    (finished c scale head chunk flag ifcond carry s).mem reg off=s.mem reg off := by
  rw [finished,scatter_frame,updated_memory]
  · cases flag
    · rfl
    · apply scatter_frame
      by_cases eq : reg="h"
      · right
        rintro ⟨i,j,⟨⟩⟩ _ eqOff
        apply outside
        exact Or.inr ⟨rfl,eq,chunk,hchunk,i,j,by simpa only [TileShape.indexToList,history_address] using eqOff⟩
      · exact Or.inl eq
  · by_cases eq : reg="o"
    · right
      rintro ⟨i,j,⟨⟩⟩ active eqOff
      apply outside
      simp only [TileShape.indexToList,main_bound,decide_eq_true_eq] at active
      exact Or.inl ⟨eq,chunk,hchunk,i,j,active,by simpa only [TileShape.indexToList,main_address] using eqOff⟩
    · exact Or.inl eq

theorem loop_frame (c : Shape) (scale : ℝ) (head : Nat) (flag ifcond : Bool)
    (s : State (Term Ext)) (n : Nat) (hn : n≤c.chunks) (reg : RegionName) (off : Nat)
    (outside : ¬writes c flag head reg off) :
    (SharedLoop.state c scale head flag ifcond s n).mem reg off=s.mem reg off := by
  induction n with
  | zero=>rfl
  | succ n ih=>
    rw [SharedLoop.state,one_frame _ _ _ _ _ _ _ _ (by omega) _ _ outside]
    exact ih (by omega)

theorem head_unique (c : Shape) (flag : Bool) (a b : Nat) (reg : RegionName) (off : Nat)
    (ha : writes c flag a reg off) (hb : writes c flag b reg off) : a=b := by
  rcases ha with ⟨ra,ca,hca,ia,ja,livea,ea⟩|⟨fa,ra,ca,hca,ia,ja,ea⟩ <;>
    rcases hb with ⟨rb,cb,hcb,ib,jb,liveb,eb⟩|⟨fb,rb,cb,hcb,ib,jb,eb⟩
  · have x : (ca*32+ia.val)*c.D+ja.val<c.headSize := by
      change _<c.T*c.D
      exact digit_bound _ _ _ _ livea ja.isLt
    have y : (cb*32+ib.val)*c.D+jb.val<c.headSize := by
      change _<c.T*c.D
      exact digit_bound _ _ _ _ liveb jb.isLt
    have eq : a*c.headSize+((ca*32+ia.val)*c.D+ja.val)=b*c.headSize+((cb*32+ib.val)*c.D+jb.val) := by simpa [mainAddress,Nat.add_assoc] using ea.symm.trans eb
    have e:=congrArg (fun n=>n/c.headSize) eq
    dsimp only at e
    rw [Nat.mul_comm a c.headSize,Nat.mul_comm b c.headSize,Nat.mul_add_div (by omega),Nat.mul_add_div (by omega),Nat.div_eq_of_lt x,Nat.div_eq_of_lt y] at e
    simpa using e
  · exact False.elim (by rw [ra] at rb; contradiction)
  · exact False.elim (by rw [ra] at rb; contradiction)
  · have x : (ca*c.D+ia.val)*c.D+ja.val<c.historyHead := by
      change _<c.chunks*c.D*c.D
      exact digit_bound _ _ _ _ (digit_bound _ _ _ _ hca ia.isLt) ja.isLt
    have y : (cb*c.D+ib.val)*c.D+jb.val<c.historyHead := by
      change _<c.chunks*c.D*c.D
      exact digit_bound _ _ _ _ (digit_bound _ _ _ _ hcb ib.isLt) jb.isLt
    have eq : a*c.historyHead+((ca*c.D+ia.val)*c.D+ja.val)=b*c.historyHead+((cb*c.D+ib.val)*c.D+jb.val) := by simpa [historyAddress,Nat.add_assoc] using ea.symm.trans eb
    have e:=congrArg (fun n=>n/c.historyHead) eq
    dsimp only at e
    rw [Nat.mul_comm a c.historyHead,Nat.mul_comm b c.historyHead,Nat.mul_add_div (by omega),Nat.mul_add_div (by omega),Nat.div_eq_of_lt x,Nat.div_eq_of_lt y] at e
    simpa using e

#axiomsClean loop_frame
#axiomsClean head_unique
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
