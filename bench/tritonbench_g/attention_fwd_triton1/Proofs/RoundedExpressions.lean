import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedBlockMemory
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def ExprMap (r : Rounding) (p : Plans) {sh : TileShape} (e : Op .real sh) : Prop :=
  ∀ s : State (Term Ext), (evalOp algebra (some .fp32) e s).map (fun v i=>F r p (v i)) =
    evalOp (model r p) (some .fp32) e (S r p s)

theorem ref_map (r : Rounding) (p : Plans) (m n : Nat) (name : String) : ExprMap r p (Program.ref m n name) := by
  intro s
  rfl

theorem const_map (r : Rounding) (p : Plans) (x : ℝ) : ExprMap r p (.const x) := by intro s; rfl

theorem cast_map (r : Rounding) (p : Plans) {sh : TileShape} (e : Op .real sh) (he : ExprMap r p e) : ExprMap r p (Program.cast e) := by
  intro s
  change ((evalOp algebra (some .fp32) e s).bind (fun v=>some (fun i=>Term.cast (some .fp32) .real .real (v i)))).map (fun v i=>F r p (v i)) =
    (evalOp (model r p) (some .fp32) e (S r p s)).bind (fun v=>some (fun i=>(model r p).cast (some .fp32) .real .real (v i)))
  rw [←he s]
  cases evalOp algebra (some .fp32) e s <;> rfl

theorem mul_map (r : Rounding) (p : Plans) {a b o : TileShape} (bc : Broadcast a b o)
    (x : Op .real a) (y : Op .real b) (hx : ExprMap r p x) (hy : ExprMap r p y) : ExprMap r p (.mul .real bc x y) := by
  intro s
  change ((evalOp algebra (some .fp32) x s).bind (fun a=>(evalOp algebra (some .fp32) y s).bind (fun b=>some (bop (algebra.binary (some .fp32) .real .mul) bc a b)))).map (fun v i=>F r p (v i))=
    (evalOp (model r p) (some .fp32) x (S r p s)).bind (fun a=>(evalOp (model r p) (some .fp32) y (S r p s)).bind (fun b=>some (bop ((model r p).binary (some .fp32) .real .mul) bc a b)))
  rw [←hx s,←hy s]
  cases evalOp algebra (some .fp32) x s <;> cases evalOp algebra (some .fp32) y s <;> rfl

theorem add_map (r : Rounding) (p : Plans) {a b o : TileShape} (bc : Broadcast a b o)
    (x : Op .real a) (y : Op .real b) (hx : ExprMap r p x) (hy : ExprMap r p y) : ExprMap r p (.add .real bc x y) := by
  intro s
  change ((evalOp algebra (some .fp32) x s).bind (fun a=>(evalOp algebra (some .fp32) y s).bind (fun b=>some (bop (algebra.binary (some .fp32) .real .add) bc a b)))).map (fun v i=>F r p (v i))=
    (evalOp (model r p) (some .fp32) x (S r p s)).bind (fun a=>(evalOp (model r p) (some .fp32) y (S r p s)).bind (fun b=>some (bop ((model r p).binary (some .fp32) .real .add) bc a b)))
  rw [←hx s,←hy s]
  cases evalOp algebra (some .fp32) x s <;> cases evalOp algebra (some .fp32) y s <;> rfl

theorem dot_map (r : Rounding) (p : Plans) {m k n : Nat} (x : Op .real [m,k]) (y : Op .real [k,n])
    (hx : ExprMap r p x) (hy : ExprMap r p y) : ExprMap r p (Program.dot x y) := by
  intro s
  have diff : Program.preciseDot ≠ ({} : DotOptions) := by decide
  change ((evalOp algebra (some .fp32) x s).bind (fun a=>(evalOp algebra (some .fp32) y s).bind (fun b=>if Program.preciseDot={} then algebra.dot (some .fp32) (batch:=[]) (m:=m) (k:=k) (n:=n) a b else algebra.dotWithOptions (some .fp32) Program.preciseDot (batch:=[]) (m:=m) (k:=k) (n:=n) a b))).map (fun v i=>F r p (v i))=
    (evalOp (model r p) (some .fp32) x (S r p s)).bind (fun a=>(evalOp (model r p) (some .fp32) y (S r p s)).bind (fun b=>if Program.preciseDot={} then (model r p).dot (some .fp32) (batch:=[]) (m:=m) (k:=k) (n:=n) a b else (model r p).dotWithOptions (some .fp32) Program.preciseDot (batch:=[]) (m:=m) (k:=k) (n:=n) a b))
  rw [←hx s,←hy s]
  simp only [diff,if_false]
  cases evalOp algebra (some .fp32) x s <;> cases evalOp algebra (some .fp32) y s
  all_goals try rfl
  all_goals simp [algebra,dotTerms,model,FP.ScalarReduction.algebra,algebraOf,dotSpec,format,Program.preciseDot,dotValues,evalTerm]

theorem put_map (r : Rounding) (p : Plans) {sh : TileShape} (name : String) (e : Op .real sh) (he : ExprMap r p e) :
    StepMap r p (Program.put name e) := by
  intro s
  simp only [Program.put,Program.comp,step,evalExpr,evalComputeOp,ComputeDType.eraseDType,←he s]
  cases evalOp algebra (some .fp32) e s <;> simp [mapValue]
#axiomsClean dot_map
#axiomsClean put_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
