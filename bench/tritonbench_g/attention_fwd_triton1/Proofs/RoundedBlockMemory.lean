import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedTermInterpretation
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
abbrev F (r : Rounding) (p : Plans) := evalTerm r p
abbrev S (r : Rounding) (p : Plans) (s : State (Term Ext)) := mapState (F r p) s

def StepMap (r : Rounding) (p : Plans) (st : ComputeStmt) : Prop :=
  ∀ s : State (Term Ext),(step algebra st s).map (S r p)=step (model r p) st (S r p s)

def ListMap (r : Rounding) (p : Plans) (code : List ComputeStmt) : Prop :=
  ∀ s : State (Term Ext),(run algebra code s).map (S r p)=run (model r p) code (S r p s)

theorem cons_map (r : Rounding) (p : Plans) (st : ComputeStmt) (rest : List ComputeStmt)
    (h : StepMap r p st) (tail : ListMap r p rest) : ListMap r p (st::rest) := by
  intro s
  simp only [run,←h s]
  cases step algebra st s with
  | none=>rfl
  | some t=>exact tail t

theorem append_map (r : Rounding) (p : Plans) (a b : List ComputeStmt) (ha : ListMap r p a) (hb : ListMap r p b) : ListMap r p (a++b) := by
  intro s
  rw [run_append,run_append,←ha s]
  cases run algebra a s with
  | none=>rfl
  | some t=>exact hb t

theorem scatter_map {α β : Type} (f : α→β) {sh : TileShape} (indices : List (TileIndex sh))
    (ptrs : TileIndex sh→BlockPtr) (axes : List Nat) (vals : Values α .real sh) (s : State α) :
    mapState f (indices.foldl (fun t i=>if (ptrs i).inBounds (TileShape.indexToList sh i) axes then
      t.write (ptrs i).region ((ptrs i).address (TileShape.indexToList sh i)) (.mk .real (vals i)) else t) s)=
    indices.foldl (fun t i=>if (ptrs i).inBounds (TileShape.indexToList sh i) axes then
      t.write (ptrs i).region ((ptrs i).address (TileShape.indexToList sh i)) (.mk .real (f (vals i))) else t) (mapState f s) := by
  induction indices generalizing s with
  | nil=>rfl
  | cons i rest ih=>
    simp only [List.foldl_cons,ih]
    split <;> simp [mapCell,mapValue]

theorem load_map (r : Rounding) (p : Plans) (m n : Nat) (ptr value : String) (axes : List Nat) :
    StepMap r p (Program.load m n ptr value axes) := by
  intro s
  cases hp : s.regs .blockPtr [m,n] ptr <;>
    simp [Program.load,step,evalExpr,evalComputeOp,evalOp_unfold,hp,mapState_regs,mapValue,algebra,evalTerm,boundaryZero,Option.bind,ComputeDType.eraseDType,ofFloat,toFloat,map_read]
  all_goals try rfl
  all_goals apply congrArg ((S r p s).setReg value .real [m,n])
  all_goals funext i
  all_goals split <;> first | rfl | simp [evalTerm,map_read,mapValue] | exact congrArg ((model r p).fp32Load) (map_read r p _ .real)

theorem store_map (r : Rounding) (p : Plans) (m n : Nat) (ptr value : String) (axes : List Nat) :
    StepMap r p (Program.store m n ptr value axes) := by
  intro s
  cases hp : s.regs .blockPtr [m,n] ptr <;> cases hv : s.regs .real [m,n] value <;>
    simp [Program.store,Program.comp,Program.cast,Program.ref,step,evalExpr,evalComputeOp,evalOp_unfold,store,hp,hv,mapState_regs,mapValue,algebra,evalTerm,Option.bind,ComputeDType.eraseDType,ofFloat,toFloat,scatter_map]
  all_goals try rfl
  all_goals exact scatter_map (F r p) _ _ _ _ _

#axiomsClean load_map
#axiomsClean store_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
