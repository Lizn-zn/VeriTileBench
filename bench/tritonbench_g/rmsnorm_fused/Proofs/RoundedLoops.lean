import bench.tritonbench_g.rmsnorm_fused.FPEquiv
import bench.tritonbench_g.rmsnorm_fused.Proofs.LegacyFPEquiv
import bench.tritonbench_g.rmsnorm_fused.Proofs.Runtime
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.ScheduleWrites

namespace VeriTile.Bench.Repairs.RmsnormFused.General
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 2000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

def source (N B : Nat) := rms_norm_fwd_fusedKernel "X" "Y" "W" N B
def prelude (N B : Nat) : List ComputeStmt :=
  [.assign .int [] "row" (.alg (.castNatToInt (.programId 0))),
   .assign .ptr [] "Y" (.alg (.ptrAdd .nil (.ptrBase (⟨"Y"⟩ : Region .real)) (.castIntToNat
     (.mul .int .nil (.ref .int [] "row") (.castNatToInt (.constNat N)))))),
   .assign .ptr [] "X" (.alg (.ptrAdd .nil (.ptrBase (⟨"X"⟩ : Region .real)) (.castIntToNat
     (.mul .int .nil (.ref .int [] "row") (.castNatToInt (.constNat N)))))),
   .assign .real [B] "_var" (.compute (.full [B] (.alg .fp32 (.const 0))))]

theorem prelude_eq (N B : Nat) : (source N B).surfaceBody.take 4 = prelude N B := rfl
def varBody (N B : Nat) := match (source N B).surfaceBody[4]? with
  | some (.forRange _ _ _ _ body) => body | _ => []
def post (N B : Nat) := ((source N B).surfaceBody.drop 5).take 2
def outBody (N B : Nat) := match (source N B).surfaceBody[7]? with
  | some (.forRange _ _ _ _ body) => body | _ => []

def Fixed (row N : Nat) (eps : α) (s : State α) : Prop :=
  s.regs .ptr [] "X" = some (fun _=>(("X" : RegionName),row*N)) ∧
  s.regs .ptr [] "Y" = some (fun _=>(("Y" : RegionName),row*N)) ∧
  s.regs .real [] "eps" = some (fun _=>eps)

def VStep (M : Algebra α) (s : State α) (row N B off : Nat) (acc : Values α .real [B]) :
    Values α .real [B] := fun j =>
  let k := off+j.1.val
  let x := if k < N then Runtime.xload M s "X" row N k else Runtime.lit M 0
  Runtime.add M (acc j) (Runtime.mul M x x)

def initAcc (M : Algebra α) (B : Nat) : Values α .real [B] := fun _=>Runtime.lit M 0

private theorem prelude_run (M : Algebra α) (N B : Nat) (eps : α) (s : State α)
    (heps : s.regs .real [] "eps"=some (fun _=>eps)) :
    ∃ t,run M (prelude N B) s=some t ∧ Fixed (s.pids 0) N eps t ∧
      t.regs .real [B] "_var"=some (initAcc M B) ∧ t.mem=s.mem ∧ t.undef=s.undef := by
  let row := s.pids 0
  let t := (((s.setReg "row" .int [] (fun _=>Int.ofNat row)).setReg "Y" .ptr []
      (fun _=> (("Y" : RegionName),row*N))).setReg "X" .ptr []
      (fun _=> (("X" : RegionName),row*N))).setReg "_var" .real [B] (initAcc M B)
  refine ⟨t,?_,?_,by simp [t],rfl,rfl⟩
  · simp only [prelude,run,step,evalExpr,evalComputeOp,evalOp_unfold,Bind.bind, Option.bind, pure,
      State.setReg_same,State.setReg_ne_name,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,
      ←Int.natCast_mul,Int.toNat_natCast,Nat.zero_add, t, row, initAcc,Runtime.lit]
    have ne : ("row" : RegName) ≠ "Y" := by decide
    simp only [State.setReg_ne_name _ _ _ _ _ _ _ _ ne,State.setReg_same,Option.bind]
    have mulNat : (Int.ofNat (s.pids 0)*Int.ofNat N).toNat=s.pids 0*N := by
      change (((s.pids 0 : Int)*(N:Int)).toNat)=_
      rw [←Int.natCast_mul,Int.toNat_natCast]
    simp only [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex, Nat.zero_add,mulNat,initAcc,Runtime.lit]
    have pointer (r : RegionName) :
        bop (fun (a : RegionName×Nat) (b : Nat)=>(a.1,a.2+b)) Broadcast.nil
          (fun _=> (r,0)) (fun _=>s.pids 0*N) =
        (fun _ : TileIndex [] => (r,s.pids 0*N)) := by
      funext i
      simp [FP.Structural.bop]
    rw [pointer "Y",pointer "X"]
    rfl
  · simp [t,Fixed,heps,State.setReg_ne_name,row]

def varCode (N B : Nat) : List ComputeStmt :=
  let cols : Op .nat [B] := .ref .nat [B] "cols"
  let mask : Op .bool [B] := .lt .nat .scalarR cols (.constNat N)
  let x : Op .real [B] := .ref .real [B] "x"
  [.assign .nat [B] "cols" (.alg (.add .nat .scalarL (.ref .nat [] "off") (.arange B))),
   .assign .real [B] "__veritile_load_0" (.compute (.load .fp32
      (.ptr (.ptrAdd .scalarL (.ref .ptr [] "X") cols)) (.maskOther mask ((Op.const 0.0).broadcast [B])))),
   .assign .real [B] "x" (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [B] "__veritile_load_0")))),
   .assign .real [B] "x" (.compute (.alg .fp32 (.where mask x ((Op.const 0.0).broadcast [B])))),
   .assign .real [B] "_var" (.compute (.alg .fp32
     (.add .real (.consSame .nil) (.ref .real [B] "_var") (.mul .real (.consSame .nil) x x))))]

theorem var_code (N B : Nat) : varBody N B=varCode N B := rfl

def postCode (N B : Nat) : List ComputeStmt :=
  [.assign .real [] "var" (.compute (.alg .fp32 (.div .real .nil
     (.reduceSum ⟨0,by simp⟩ Bool.false (.ref .real [B] "_var")) (.natToReal (.constNat N))))),
   .assign .real [] "rstd" (.compute (.alg .fp32 (.div .real .nil (.const 1)
     (.sqrt (.add .real .nil (.ref .real [] "var") (.ref .real [] "eps"))))))]

theorem post_code (N B : Nat) : post N B=postCode N B := rfl

private theorem var_run (M : Algebra α) (row N B off : Nat) (eps : α) (s : State α)
    (fixed : Fixed row N eps s) (acc : Values α .real [B]) (ha : s.regs .real [B] "_var"=some acc) :
    ∃ t,run M (varBody N B) (s.setReg "off" .nat [] (fun _=>off))=some t ∧
      Fixed row N eps t ∧ t.regs .real [B] "_var"=some (VStep M s row N B off acc) ∧
      t.mem=s.mem ∧ t.undef=s.undef := by
  rcases fixed with ⟨hx,hy,heps⟩
  refine ⟨?_,?_,?_⟩
  rotate_left
  · rw [var_code]
    simp only [varCode,run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,numericLt,bop,State.setReg_same,State.setReg_ne_name,
      Region.cast,Bind.bind,pure,Option.bind,ComputeDType.eraseDType,ofFloat,toFloat,hx,ha]
    all_goals simp [State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,hx,hy,ha,heps,Option.bind,natLt]
    all_goals rfl
  · simp [Fixed,VStep,Runtime.xload,Runtime.read,Runtime.lit,Runtime.add,Runtime.mul,Runtime.cast,
      State.setReg,hx,hy,heps,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,numericLt,show (0.0:ℝ)=0 by norm_num]
    funext i; rcases i with ⟨j,u⟩; cases u
    simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,VStep,Runtime.xload,Runtime.read,Runtime.lit,Runtime.add,Runtime.mul,Runtime.cast]

private theorem post_run (M : Algebra α) (row N B : Nat) (eps : α) (s : State α)
    (fixed : Fixed row N eps s) (acc : Values α .real [B]) (ha : s.regs .real [B] "_var"=some acc) :
    ∃ t,run M (post N B) s=some t ∧ Fixed row N eps t ∧
      t.regs .real [] "rstd"=some (fun _=>Runtime.div M (Runtime.lit M 1)
        (M.unary (some .fp32) .sqrt (Runtime.add M
          (Runtime.div M (M.reduceSum (some .fp32) (shape:=[B]) ⟨0,by simp⟩ Bool.false acc ()) (M.fromNat (some .fp32) N)) eps))) ∧
      t.mem=s.mem ∧ t.undef=s.undef := by
  rcases fixed with ⟨hx,hy,heps⟩
  refine ⟨?_,?_,?_⟩
  rotate_left
  · rw [post_code]
    simp only [postCode,run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg_same,State.setReg_ne_name,Region.cast,Bind.bind,pure,Option.bind,ha,heps]
    all_goals simp [State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,hx,hy,ha,heps,Option.bind,natLt]
    all_goals rfl
  · simp [Fixed,Runtime.div,Runtime.lit,Runtime.add,State.setReg,hx,hy,heps,bop,
      Broadcast.leftIndex,Broadcast.rightIndex]
    funext i; cases i; rfl


def outCode (N B : Nat) : List ComputeStmt :=
  let cols : Op .nat [B] := .ref .nat [B] "cols"
  let mask : Op .bool [B] := .ref .bool [B] "mask"
  [.assign .nat [B] "cols" (.alg (.add .nat .scalarL (.ref .nat [] "off") (.arange B))),
   .assign .bool [B] "mask" (.alg (.lt .nat .scalarR cols (.constNat N))),
   .assign .real [B] "w" (.compute (.load .fp32 (.region ⟨"W"⟩ cols) (.mask mask))),
   .assign .real [B] "__veritile_load_1" (.compute (.load .fp32
     (.ptr (.ptrAdd .scalarL (.ref .ptr [] "X") cols)) (.maskOther mask ((Op.const 0.0).broadcast [B])))),
   .assign .real [B] "x" (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [B] "__veritile_load_1")))),
   .assign .real [B] "x_hat" (.compute (.alg .fp32 (.mul .real .scalarR (.ref .real [B] "x") (.ref .real [] "rstd")))),
   .assign .real [B] "y" (.compute (.alg .fp32 (.mul .real (.consSame .nil) (.ref .real [B] "x_hat") (.ref .real [B] "w")))),
   .store .real [B] (.ptr (.ptrAdd .scalarL (.ref .ptr [] "Y") cols))
     (.compute (.alg .fp32 (.ref .real [B] "y"))) (.mask mask)]

theorem out_code (N B : Nat) : outBody N B=outCode N B := rfl

def OutVal (M : Algebra α) (s : State α) (row N : Nat) (std : α) (k : Nat) :=
  Runtime.mul M (Runtime.mul M (Runtime.xload M s "X" row N k) std) (Runtime.wload M s "W" N k)

def scatter (M : Algebra α) (s : State α) (row N B off : Nat) (std : α) : State α :=
  (TileShape.allIndices [B]).foldl
    (fun t i => if off+i.1.val < N then
      t.write "Y" (row*N+off+i.1.val) (Cell.mk .real (OutVal M s row N std (off+i.1.val))) else t) s

private theorem write_meta {ι : Type} (xs : List ι) (r : RegionName) (off : ι → Nat)
    (active : ι → Prop) [DecidablePred active] (v : ι → Cell α) (s : State α) :
    let t := xs.foldl (fun st i => if active i then st.write r (off i) (v i) else st) s
    t.regs=s.regs ∧ t.undef=s.undef := by
  induction xs generalizing s with
  | nil => exact ⟨rfl,rfl⟩
  | cons i rest ih =>
    simp only [List.foldl_cons]; split
    · exact ih _
    · exact ih _

private theorem write_regs {ι : Type} (xs : List ι) (r : RegionName) (off : ι → Nat)
    (active : ι → Prop) [DecidablePred active] (v : ι → Cell α) (s : State α) :
    (xs.foldl (fun st i => if active i then st.write r (off i) (v i) else st) s).regs=s.regs :=
  (write_meta xs r off active v s).1
private theorem write_undef {ι : Type} (xs : List ι) (r : RegionName) (off : ι → Nat)
    (active : ι → Prop) [DecidablePred active] (v : ι → Cell α) (s : State α) :
    (xs.foldl (fun st i => if active i then st.write r (off i) (v i) else st) s).undef=s.undef :=
  (write_meta xs r off active v s).2

private theorem out_run (M : Algebra α) (row N B off : Nat) (eps std : α) (s : State α)
    (fixed : Fixed row N eps s) (hs : s.regs .real [] "rstd"=some (fun _=>std)) :
    ∃ t,run M (outBody N B) (s.setReg "off" .nat [] (fun _=>off))=some t ∧
      Fixed row N eps t ∧ t.regs .real [] "rstd"=some (fun _=>std) ∧
      t.mem=(scatter M s row N B off std).mem ∧ t.undef=s.undef := by
  rcases fixed with ⟨hx,hy,heps⟩
  refine ⟨?_,?_,?_⟩
  rotate_left
  · rw [out_code]
    simp only [outCode,run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,numericLt,natLt,bop,State.setReg_same,State.setReg_ne_name,
      Region.cast,Bind.bind,pure,Option.bind,ComputeDType.eraseDType,ofFloat,toFloat,hx,hy,hs,store]
    all_goals simp [State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,hx,hy,hs,heps,Option.bind,natLt]
    all_goals rfl
  · simp [Fixed,write_regs,write_undef,State.setReg,hx,hy,heps,hs,Region.cast]
    unfold scatter OutVal
    simp only [Nat.add_assoc,Runtime.mul,Runtime.xload,Runtime.wload,Runtime.read,Runtime.cast,Runtime.lit,show (0.0:ℝ)=0 by norm_num]
    apply Runtime.write_congr
    rfl


private theorem prelude_safe (M : Algebra α) (N B : Nat) (bounds : RegionName→Nat) (s : State α) :
    Safety.traceSafeList M bounds (prelude N B) s := by
  simp only [prelude,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg_same,State.setReg_ne_name,
    Region.cast,Bind.bind,pure,Option.bind]
  all_goals simp [State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast]

private theorem var_safe (M : Algebra α) (row N B off : Nat) (eps : α) (bounds : RegionName→Nat)
    (s : State α) (fixed : Fixed row N eps s) (acc : Values α .real [B])
    (ha : s.regs .real [B] "_var"=some acc)
    (hx : ∀ k < N,row*N+k < bounds "X") :
    Safety.traceSafeList M bounds (varBody N B) (s.setReg "off" .nat [] (fun _=>off)) := by
  rcases fixed with ⟨regX,regY,heps⟩
  rw [var_code]
  simp only [varCode,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,numeric,numericLt,bop,
    State.setReg_same,State.setReg_ne_name,Region.cast,Bind.bind,pure,Option.bind,ComputeDType.eraseDType,ofFloat,toFloat,regX,ha]
  all_goals simp [State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,regX,ha,natLt,Option.bind]
  intro j active
  simpa [Nat.add_assoc] using hx (off+j.val) active

private theorem post_safe (M : Algebra α) (row N B : Nat) (eps : α) (bounds : RegionName→Nat)
    (s : State α) (fixed : Fixed row N eps s) (acc : Values α .real [B])
    (ha : s.regs .real [B] "_var"=some acc) :
    Safety.traceSafeList M bounds (post N B) s := by
  rcases fixed with ⟨hx,hy,heps⟩
  rw [post_code]
  simp only [postCode,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg_same,State.setReg_ne_name,
    Region.cast,Bind.bind,pure,Option.bind,ha,heps]
  all_goals simp [State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,ha,heps,Option.bind]

private theorem out_safe (M : Algebra α) (row N B off : Nat) (eps std : α) (bounds : RegionName→Nat)
    (s : State α) (fixed : Fixed row N eps s) (hs : s.regs .real [] "rstd"=some (fun _=>std))
    (hx : ∀ k < N,row*N+k < bounds "X") (hw : ∀ k < N,k < bounds "W")
    (hy : ∀ k < N,row*N+k < bounds "Y") :
    Safety.traceSafeList M bounds (outBody N B) (s.setReg "off" .nat [] (fun _=>off)) := by
  rcases fixed with ⟨regX,regY,heps⟩
  rw [out_code]
  simp only [outCode,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
    Safety.maskActive_unfold,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,numeric,numericLt,bop,
    State.setReg_same,State.setReg_ne_name,Region.cast,Bind.bind,pure,Option.bind,ComputeDType.eraseDType,ofFloat,toFloat,regX,regY,hs,store]
  all_goals simp [State.setReg,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,regX,regY,hs,natLt,Option.bind]
  refine ⟨?_,?_,?_⟩
  · intro j active; exact hw _ active
  · intro j active; simpa [Nat.add_assoc] using hx (off+j.val) active
  · intro j active; simpa [Nat.add_assoc] using hy (off+j.val) active


def Reads (ref s : State α) : Prop :=
  (∀ k,s.mem "X" k=ref.mem "X" k) ∧ (∀ k,s.mem "W" k=ref.mem "W" k) ∧ s.undef=ref.undef

private theorem vstep_congr (M : Algebra α) (s ref : State α) (h : Reads ref s)
    (row N B off : Nat) (acc : Values α .real [B]) :
    VStep M s row N B off acc=VStep M ref row N B off acc := by
  funext j; simp [VStep,Runtime.xload,Runtime.read,h.1]

private theorem outval_congr (M : Algebra α) (s ref : State α) (h : Reads ref s)
    (row N : Nat) (std : α) (k : Nat) :
    OutVal M s row N std k=OutVal M ref row N std k := by
  simp [OutVal,Runtime.xload,Runtime.wload,Runtime.read,h.1,h.2.1,h.2.2]

def accumulation (M : Algebra α) (ref : State α) (row N B cur : Nat) (acc : Values α .real [B]) :
    Values α .real [B] :=
  if B=0 then acc else if cur < N then
    accumulation M ref row N B (cur+B) (VStep M ref row N B cur acc)
  else acc
termination_by N-cur
decreasing_by omega

theorem var_range (M : Algebra α) (ref : State α) (row N B cur : Nat) (eps : α)
    (s : State α) (fixed : Fixed row N eps s) (read : Reads ref s)
    (acc : Values α .real [B]) (ha : s.regs .real [B] "_var"=some acc) :
    ∃ t,range M "off" cur N B (varBody N B) s=some t ∧ Fixed row N eps t ∧
      t.regs .real [B] "_var"=some (accumulation M ref row N B cur acc) ∧
      t.mem=s.mem ∧ t.undef=s.undef := by
  induction cur using (measure (fun i : Nat=>N-i)).wf.induction generalizing s acc with
  | h cur ih =>
    rw [range,accumulation]
    by_cases zero : B=0
    · simp only [if_pos zero]; exact ⟨s,rfl,fixed,ha,rfl,rfl⟩
    simp only [if_neg zero]
    by_cases inside : cur < N
    · simp only [if_pos inside]
      obtain ⟨t,ran,ft,at',mt,ut⟩ := var_run M row N B cur eps s fixed acc ha
      rw [vstep_congr M s ref read] at at'
      have near : Reads ref t := by rcases read with ⟨x,w,u⟩; exact ⟨fun k=>by rw [mt,x],fun k=>by rw [mt,w],ut.trans u⟩
      obtain ⟨u,ru,fu,au,mu,uu⟩ :=
        ih (cur+B) (by simp_wf; omega) t ft near _ at'
      exact ⟨u,by rw [ran]; exact ru,fu,au,mu.trans mt,uu.trans ut⟩
    · simp only [if_neg inside]; exact ⟨s,rfl,fixed,ha,rfl,rfl⟩

private theorem scatter_frame (M : Algebra α) (s : State α) (row N B off : Nat) (std : α)
    (r : RegionName) (o : Nat)
    (outside : r≠"Y" ∨ ∀ k,off≤k → k < off+B → k < N → o≠row*N+k) :
    (scatter M s row N B off std).mem r o=s.mem r o := by
  apply State.masked_scatter_frame
  rcases outside with h|h
  · exact Or.inl h
  · right; intro i _ active
    simpa [Nat.add_assoc] using h (off+i.1.val) (by omega) (by have := i.1.isLt; omega) active

private theorem scatter_cell (M : Algebra α) (s : State α) (row N B off : Nat) (std : α) (k : Nat)
    (hlo : off≤k) (hhi : k < off+B) (hk : k < N) :
    (scatter M s row N B off std).mem "Y" (row*N+k)=Cell.mk .real (OutVal M s row N std k) := by
  let i : TileIndex [B] := (⟨k-off,by omega⟩,())
  have eq : off+i.1.val=k := by change off+(k-off)=k; omega
  have inj : Function.Injective (fun j : TileIndex [B]=>row*N+off+j.1.val) := by
    intro a b h; change row*N+off+a.1.val=row*N+off+b.1.val at h
    exact Prod.ext (Fin.ext (by omega)) (Subsingleton.elim _ _)
  have act : off+i.1.val < N := by rw [eq]; exact hk
  have res := State.masked_scatter_readback "Y" (fun j : TileIndex [B]=>row*N+off+j.1.val)
    (fun j=>Cell.mk .real (OutVal M s row N std (off+j.1.val))) (fun j=>off+j.1.val < N) s i act inj
  simpa only [scatter,Nat.add_assoc,eq] using res

theorem output_range (M : Algebra α) (ref : State α) (row N B cur : Nat) (eps std : α)
    (s : State α) (fixed : Fixed row N eps s) (read : Reads ref s)
    (hs : s.regs .real [] "rstd"=some (fun _=>std)) :
    ∃ t, range M "off" cur N B (outBody N B) s=some t ∧ Fixed row N eps t ∧ Reads ref t ∧
      t.regs .real [] "rstd"=some (fun _=>std) ∧
      (∀ k, B≠0 → cur≤k → k < N → t.mem "Y" (row*N+k)=Cell.mk .real (OutVal M ref row N std k)) ∧
      (∀ (r : RegionName) o, (r≠"Y" ∨ B=0 ∨ ∀ k,cur≤k → k < N → o≠row*N+k) → t.mem r o=s.mem r o) := by
  induction cur using (measure (fun i : Nat=>N-i)).wf.induction generalizing s with
  | h cur ih =>
    rw [range]
    by_cases zero : B=0
    · simp only [if_pos zero]
      refine ⟨s,rfl,fixed,read,hs,?_,fun _ _ _=>rfl⟩
      intro k hb; exact False.elim (hb zero)
    simp only [if_neg zero]
    by_cases inside : cur < N
    · simp only [if_pos inside]
      obtain ⟨t,ran,ft,st,mt,ut⟩ := out_run M row N B cur eps std s fixed hs
      have frameT : ∀ (r : RegionName) o,(r≠"Y" ∨ ∀ k,cur≤k → k < cur+B → k < N → o≠row*N+k) → t.mem r o=s.mem r o := by
        intro r o h; rw [mt]; exact scatter_frame M s row N B cur std r o h
      have readT : Reads ref t :=
        ⟨fun k=>(frameT "X" k (.inl (by decide))).trans (read.1 k),
         fun k=>(frameT "W" k (.inl (by decide))).trans (read.2.1 k),ut.trans read.2.2⟩
      obtain ⟨u,ru,fu,readU,su,writeU,frameU⟩ :=
        ih (cur+B) (by simp_wf; omega) t ft readT st
      refine ⟨u,by rw [ran]; exact ru,fu,readU,su,?_,?_⟩
      · intro k hb hkc hk
        by_cases large : cur+B≤k
        · exact writeU k hb large hk
        · rw [frameU "Y" (row*N+k) (.inr (.inr (fun i hi hj eq=>by omega))),mt,
              scatter_cell M s row N B cur std k hkc (by omega) hk,outval_congr M s ref read]
      · intro r o outside
        apply (frameU r o ?_).trans (frameT r o ?_)
        · rcases outside with h|h|h
          · exact .inl h
          · exact .inr (.inl h)
          · exact .inr (.inr (fun k hk hn=>h k (by omega) hn))
        · rcases outside with h|h|h
          · exact .inl h
          · exact False.elim (zero h)
          · exact .inr (fun k hk _ hn=>h k hk hn)
    · simp only [if_neg inside]
      refine ⟨s,rfl,fixed,read,hs,?_,fun _ _ _=>rfl⟩
      intro k _ hkc hk; omega

private theorem join_safe {M : Algebra α} {bounds : RegionName→Nat} {x y : List ComputeStmt}
    {s t : State α} (safeX : Safety.traceSafeList M bounds x s) (ran : run M x s=some t)
    (safeY : Safety.traceSafeList M bounds y t) : Safety.traceSafeList M bounds (x++y) s := by
  apply (Safety.traceSafeList_append M bounds x y s).mpr
  refine ⟨safeX,?_⟩
  intro next execNext
  have eq : next=t := Option.some.inj (execNext.symm.trans ran)
  subst next
  exact safeY

private theorem loop_list_safe (M : Algebra α) (bounds : RegionName→Nat) (N B : Nat)
    (code : List ComputeStmt) (s : State α)
    (h : Safety.rangeSafe M bounds "off" 0 N B code s) :
    Safety.traceSafeList M bounds [.forRange "off" 0 N B code] s := by
  apply Safety.traceSafeList_cons_intro
  · simpa only [Safety.stepSafe_unfold] using h
  · intro t _; exact Safety.traceSafeList_nil M bounds t

def stdValue (M : Algebra α) (ref : State α) (row N B : Nat) (eps : α) : α :=
  Runtime.div M (Runtime.lit M 1)
    (M.unary (some .fp32) .sqrt (Runtime.add M
      (Runtime.div M (M.reduceSum (some .fp32) (shape:=[B]) ⟨0,by simp⟩ Bool.false
        (accumulation M ref row N B 0 (initAcc M B)) ()) (M.fromNat (some .fp32) N)) eps))

theorem complete (M : Algebra α) (ref s : State α) (N B : Nat) (eps : α)
    (read : Reads ref s) (heps : s.regs .real [] "eps"=some (fun _=>eps))
    (bounds : RegionName→Nat)
    (hx : ∀ k < N,s.pids 0*N+k < bounds "X")
    (hw : ∀ k < N,k < bounds "W")
    (hy : ∀ k < N,s.pids 0*N+k < bounds "Y") :
    TraceSafe M bounds (source N B) s ∧
    ∃ t, exec M (source N B) s=some t ∧ Reads ref t ∧
    (∀ k, B≠0 → k < N → t.mem "Y" (s.pids 0*N+k)=Cell.mk .real (OutVal M ref (s.pids 0) N (stdValue M ref (s.pids 0) N B eps) k)) ∧
    (∀ (r : RegionName) o, (r≠"Y" ∨ B=0 ∨ ∀ k < N,o≠s.pids 0*N+k) → t.mem r o=s.mem r o) := by
  let row := s.pids 0
  obtain ⟨s1,r1,f1,a1,m1,u1⟩ := prelude_run M N B eps s heps
  have q1 : Reads ref s1 := ⟨fun k=>by rw [m1,read.1],fun k=>by rw [m1,read.2.1],u1.trans read.2.2⟩
  obtain ⟨s2,r2,f2,a2,m2,u2⟩ := var_range M ref row N B 0 eps s1 f1 q1 _ a1
  let V := fun t : State α => Fixed row N eps t ∧ ∃ acc,t.regs .real [B] "_var"=some acc
  have sv : Safety.rangeSafe M bounds "off" 0 N B (varBody N B) s1 := by
    apply Safety.rangeSafe_of_invariant M bounds _ N B _ (fun _=>V)
    · rintro off _ t ⟨fixed,acc,ha⟩; exact var_safe M row N B off eps bounds t fixed acc ha hx
    · rintro off _ t ⟨fixed,acc,ha⟩ u ran
      obtain ⟨v,rv,fv,av,_,_⟩:=var_run M row N B off eps t fixed acc ha
      have eq := Option.some.inj (ran.symm.trans rv)
      subst u; exact ⟨fv,_,av⟩
    · exact ⟨f1,_,a1⟩
  obtain ⟨s3,r3,f3,a3,m3,u3⟩ := post_run M row N B eps s2 f2 _ a2
  have rstd : s3.regs .real [] "rstd"=some (fun _=> stdValue M ref row N B eps) := a3
  have q3 : Reads ref s3 := ⟨fun k=>by rw [m3,m2,q1.1],fun k=>by rw [m3,m2,q1.2.1],u3.trans (u2.trans q1.2.2)⟩
  obtain ⟨s4,r4,f4,q4,a4,w4,m4⟩ := output_range M ref row N B 0 eps _ s3 f3 q3 rstd
  let O := fun t : State α=>Fixed row N eps t ∧ t.regs .real [] "rstd"=some (fun _=>stdValue M ref row N B eps)
  have so : Safety.rangeSafe M bounds "off" 0 N B (outBody N B) s3 := by
    apply Safety.rangeSafe_of_invariant M bounds _ N B _ (fun _=>O)
    · rintro off _ t ⟨fixed,hs⟩; exact out_safe M row N B off eps _ bounds t fixed hs hx hw hy
    · rintro off _ t ⟨fixed,hs⟩ u ran
      obtain ⟨v,rv,fv,av,_,_⟩:=out_run M row N B off eps _ t fixed hs
      have eq := Option.some.inj (ran.symm.trans rv)
      subst u; exact ⟨fv,av⟩
    · exact ⟨f3,rstd⟩
  have shape : (source N B).surfaceBody =
    prelude N B ++ [.forRange "off" 0 N B (varBody N B)] ++
      post N B ++ [.forRange "off" 0 N B (outBody N B)] := rfl
  have r2' : run M [.forRange "off" 0 N B (varBody N B)] s1=some s2 := by
    simpa [run,step] using r2
  have s12 := join_safe (prelude_safe M N B bounds s) r1 (loop_list_safe M bounds N B _ s1 sv)
  have r12 : run M (prelude N B ++ [.forRange "off" 0 N B (varBody N B)]) s=some s2 := by
    rw [run_append,r1,Option.bind_some,r2']
  have s123 := join_safe s12 r12 (post_safe M row N B eps bounds s2 f2 _ a2)
  have r123 : run M (prelude N B ++ [.forRange "off" 0 N B (varBody N B)] ++ post N B) s=some s3 := by
    rw [run_append,r12,Option.bind_some,r3]
  refine ⟨?_,s4,?_,q4,?_,?_⟩
  · unfold TraceSafe; rw [shape]; exact join_safe s123 r123 (loop_list_safe M bounds N B _ s3 so)
  · change run M (source N B).surfaceBody s=some s4
    rw [shape,run_append,r123,Option.bind_some]; simpa [run,step] using r4
  · intro k hb hk; exact w4 k hb (Nat.zero_le _) hk
  · intro r o h
    have outside : r≠"Y" ∨ B=0 ∨ ∀ k,0≤k → k < N → o≠row*N+k := by
      rcases h with h|h|h
      · exact .inl h
      · exact .inr (.inl h)
      · exact .inr (.inr (fun k _ hkn=>h k hkn))
    rw [m4 r o outside,m3,m2,m1]

theorem candidate_congr (M : Algebra α) (N B : Nat) (bounds : RegionName→Nat) (s : State α) :
    exec M (rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" N B) s=exec M (source N B) s ∧
      (TraceSafe M bounds (rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" N B) s ↔ TraceSafe M bounds (source N B) s) := by
  let a := (source N B).surfaceBody
  let b := (rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" N B).surfaceBody
  have eqA : a=a.take 2++a.drop 2 := (List.take_append_drop 2 _).symm
  have eqB : b=b.take 2++a.drop 2 := rfl
  have e : run M (b.take 2) s=run M (a.take 2) s := by
    simp [a,b,source,rms_norm_fwd_fused_index_commutedKernel,rms_norm_fwd_fusedKernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg,Option.bind,Int.mul_comm]
  have safetyA : Safety.traceSafeList M bounds (a.take 2) s := by
    simp [a,source,rms_norm_fwd_fusedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg,Option.bind]
  have safetyB : Safety.traceSafeList M bounds (b.take 2) s := by
    simp [b,rms_norm_fwd_fused_index_commutedKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,State.setReg,Option.bind]
  constructor
  · change run M b s=run M a s
    rw [eqB]; conv_rhs => rw [eqA]
    rw [run_append,run_append,e]
  · change Safety.traceSafeList M bounds b s ↔ Safety.traceSafeList M bounds a s
    conv_lhs => rw [eqB]
    conv_rhs => rw [eqA]
    rw [Safety.traceSafeList_append,Safety.traceSafeList_append,e]
    simp [safetyA,safetyB]


#axiomsClean complete
#axiomsClean candidate_congr
#axiomsClean prelude_safe
#axiomsClean var_safe
#axiomsClean post_safe
#axiomsClean out_safe
#axiomsClean out_run
#axiomsClean var_run
#axiomsClean post_run
#axiomsClean prelude_run
end
end VeriTile.Bench.Repairs.RmsnormFused.General
