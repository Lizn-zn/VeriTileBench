import VeriTile.Triton.Float.Control
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.BaddbmmMask.InputFrame
open VeriTile Triton FP.Structural
noncomputable section

mutual
def avoidsStmt (r : RegionName) : ComputeStmt → Bool
  | .assign .. => true
  | .store _ _ (.region target _) _ _ => decide (r ≠ target.cast)
  | .forRangeDyn _ _ _ _ body => avoids r body
  | _ => false
termination_by stmt => sizeOf stmt

def avoids (r : RegionName) : List ComputeStmt → Bool
  | [] => true
  | stmt :: rest => avoidsStmt r stmt && avoids r rest
termination_by code => sizeOf code
end

private theorem fold_writes_other {α ι : Type} (items : List ι) (active : ι → Bool)
    (offset : ι → Nat) (values : ι → Cell α) (target r : RegionName) (different : r ≠ target)
    (s : State α) (i : Nat) :
    (items.foldl (fun t j => if active j then t.write target (offset j) (values j) else t) s).mem r i =
      s.mem r i := by
  induction items generalizing s with
  | nil => rfl
  | cons item tail ih =>
    rw [List.foldl_cons,ih]
    split
    · exact State.write_other _ _ _ _ _ _ (Or.inl different)
    · rfl

private theorem store_other {α : Type} [Inhabited α] (M : Algebra α) {d : TileDType}
    {shape : TileShape} (target : Region d) (offset : Op .nat shape) (mask : MaskOpt d shape)
    (values : Values α d shape) (s t : State α) (r : RegionName) (i : Nat)
    (different : r ≠ target.cast) (done : store M (.region target offset) mask values s=some t) :
    t.mem r i=s.mem r i := by
  cases e : evalOp M none offset s with
  | none => simp [store,e] at done
  | some addr =>
    cases mask with
    | none =>
      have equal : (TileShape.allIndices shape).foldl
          (fun state j=>state.write target.cast (addr j) (.mk d (values j))) s = t := by
        simpa [store,e,Option.bind] using done
      rw [←equal]
      exact fold_writes_other _ (fun _=>true) _ _ _ _ different _ _
    | mask m | maskOther m _ =>
      cases h : evalOp M none m s with
      | none => simp [store,e,h,Option.bind] at done
      | some active =>
        have equal : (TileShape.allIndices shape).foldl
            (fun state j=>if active j then state.write target.cast (addr j) (.mk d (values j)) else state) s=t := by
          simpa [store,e,h,Option.bind] using done
        rw [←equal]
        exact fold_writes_other _ active _ _ _ _ different _ _

private theorem range_other {α : Type} [Inhabited α] (M : Algebra α) (index : RegName)
    (stop stride : Nat) (body : List ComputeStmt) (r : RegionName) (i : Nat)
    (keep : ∀ x y, run M body x=some y → y.mem r i=x.mem r i)
    (cur : Nat) (s t : State α) (done : range M index cur stop stride body s=some t) :
    t.mem r i=s.mem r i := by
  by_cases hz : stride=0
  · subst stride
    rw [range_zero] at done
    cases Option.some.inj done
    rfl
  by_cases hd : stop≤cur
  · rw [range_done M _ _ _ _ _ _ hd] at done
    cases Option.some.inj done
    rfl
  rw [range_step M _ _ _ _ _ _ hz (by omega)] at done
  cases h : run M body (s.setReg index .nat [] (fun _=>cur)) with
  | none => simp [h] at done
  | some middle =>
    simp only [h] at done
    exact (range_other M index stop stride body r i keep (cur+stride) middle t done).trans
      (keep (s.setReg index .nat [] (fun _=>cur)) middle h)
termination_by stop-cur
decreasing_by omega

mutual
theorem step_other {α : Type} [Inhabited α] (M : Algebra α) (r : RegionName) (i : Nat)
    (stmt : ComputeStmt) (ok : avoidsStmt r stmt=true) (s t : State α)
    (done : step M stmt s=some t) : t.mem r i=s.mem r i := by
  cases stmt with
  | assign d shape name expr =>
    rw [step] at done
    cases h : evalExpr M expr s with
    | none => simp [h] at done
    | some values =>
      simp only [h] at done
      cases Option.some.inj done
      rfl
  | store d shape mem expr mask =>
    cases mem with
    | region dst off =>
      simp only [avoidsStmt,decide_eq_true_eq] at ok
      rw [step] at done
      cases h : evalExpr M expr s with
      | none => simp [h] at done
      | some values =>
        simp only [h] at done
        exact store_other M dst off mask values s t r i ok done
    | ptr _ => simp [avoidsStmt] at ok
    | blockPtr _ _ => simp [avoidsStmt] at ok
  | forRangeDyn idx first last jump body =>
    have okBody : avoids r body=true := by simpa only [avoidsStmt] using ok
    rw [step] at done
    cases ha : evalOp M none first s with
    | none => simp [ha] at done
    | some a =>
      cases hb : evalOp M none last s with
      | none => simp [ha,hb] at done
      | some b =>
        cases hj : evalOp M none jump s with
        | none => simp [ha,hb,hj] at done
        | some j =>
          simp only [ha,hb,hj] at done
          exact range_other M idx (b PUnit.unit) (j PUnit.unit) body r i
            (fun x y result=>run_other M r i body okBody x y result) (a PUnit.unit) s t done
  | _ => simp [avoidsStmt] at ok
termination_by sizeOf stmt

theorem run_other {α : Type} [Inhabited α] (M : Algebra α) (r : RegionName) (i : Nat)
    (code : List ComputeStmt) (ok : avoids r code=true) (s t : State α)
    (done : run M code s=some t) : t.mem r i=s.mem r i := by
  cases code with
  | nil =>
    rw [run] at done
    cases Option.some.inj done
    rfl
  | cons stmt rest =>
    simp only [avoids,Bool.and_eq_true] at ok
    rw [run] at done
    cases h : step M stmt s with
    | none => simp [h] at done
    | some middle =>
      simp only [h] at done
      exact (run_other M r i rest ok.2 middle t done).trans (step_other M r i stmt ok.1 s middle h)
termination_by sizeOf code
end

#axiomsClean run_other
end
end VeriTile.Triton.FP.BaddbmmMask.InputFrame
