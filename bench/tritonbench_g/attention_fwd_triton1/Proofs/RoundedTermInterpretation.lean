import bench.tritonbench_g.attention_fwd_triton1.FPEquiv
import bench.tritonbench_g.attention_fwd_triton1.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleWrites
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

/-- Interpret the already retained source term syntax using the actual tagged
rounded arithmetic and dot plans, without the legacy fusion or identity loads. -/
def evalTerm (r : Rounding) (plans : Plans) : Term Ext → Ext
  | .input x=>x
  | .literal p d v=>(model r plans).literal p d v
  | .binary p d op a b=>(model r plans).binary p d op (evalTerm r plans a) (evalTerm r plans b)
  | .cast p src dst a=>(model r plans).cast p src dst (evalTerm r plans a)
  | .load a=>(model r plans).fp32Load (evalTerm r plans a)
  | .dot p opts n a b=>match dotSpec r p .real (decide ((format p .real).prec=24)) opts with
    | none=>.nan
    | some spec=>dotEntry r p spec (plans.dots n) none (fun i=>evalTerm r plans (a i)) (fun i=>evalTerm r plans (b i))

def mapState {α β : Type} (f : α→β) (s : State α) : State β where
  mem := fun rg off=>mapCell f (s.mem rg off)
  regs := fun d sh name=>(s.regs d sh name).map (fun vals i=>mapValue f d (vals i))
  pids := s.pids
  numPids := s.numPids
  undef := fun d rg off=>mapValue f d (s.undef d rg off)

@[simp] theorem mapState_mem {α β : Type} (f : α→β) (s : State α) : (mapState f s).mem=fun rg off=>mapCell f (s.mem rg off):=rfl
@[simp] theorem mapState_regs {α β : Type} (f : α→β) (s : State α) (d : TileDType) (sh : TileShape) (n : RegName) :
    (mapState f s).regs d sh n=(s.regs d sh n).map (fun v i=>mapValue f d (v i)):=rfl
@[simp] theorem mapState_setReg {α β : Type} (f : α→β) (s : State α) (name : RegName) (d : TileDType) (sh : TileShape) (v : Values α d sh) :
    mapState f (s.setReg name d sh v)=(mapState f s).setReg name d sh (fun i=>mapValue f d (v i)) := by
  simp only [mapState,State.setReg]
  congr 1
  funext d' sh' n'
  by_cases hn : n'=name
  · subst n'
    by_cases hd : d'=d
    · subst d'
      by_cases hs : sh'=sh
      · subst sh';simp
      · simp [hs,Ne.symm hs]
    · simp [hd,Ne.symm hd]
  · simp [hn]
@[simp] theorem mapState_write {α β : Type} (f : α→β) (s : State α) (rg : RegionName) (off : Nat) (v : Cell α) :
    mapState f (s.write rg off v)=(mapState f s).write rg off (mapCell f v) := by
  simp only [mapState,State.write]
  congr 1
  funext r o
  split <;> rfl

@[simp] theorem eval_lift (r : Rounding) (plans : Plans) (s : State Ext) :
    mapState (evalTerm r plans) (mapState Term.input s)=s := by
  cases s with
  | mk mem regs pids numPids undef =>
    simp only [mapState]
    congr 1
    · funext rg off; cases mem rg off with | mk d v=>cases d <;> rfl
    · funext d sh n; cases regs d sh n with
      | none=>rfl
      | some v=>simp only [Option.map_some]; congr 1; funext i; cases d <;> rfl
    · funext d rg off;cases d <;> rfl

theorem map_read (r : Rounding) (plans : Plans) (v : Cell (Term Ext)) (d : TileDType) :
    mapValue (evalTerm r plans) d (v.read d)=(mapCell (evalTerm r plans) v).read d := by
  cases v with
  | mk d' v =>
    by_cases h : d'=d
    · subst d';simp [mapCell]
    · simp [Cell.read,h,mapCell]
      cases d <;> rfl

#axiomsClean eval_lift
#axiomsClean map_read
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
