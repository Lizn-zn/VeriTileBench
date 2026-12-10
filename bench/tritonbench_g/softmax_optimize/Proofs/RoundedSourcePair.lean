import bench.tritonbench_g.softmax_optimize.FPEquiv
import bench.tritonbench_g.softmax_optimize.Proofs.SourceCandidate
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.SoftmaxOptimize.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 24000

def site (cand : Bool) (N B : Nat) : ComputeStmt :=
  let a : Op .int [] := .ref .int [] "pid_m"
  let b : Op .int [] := .constInt N
  .assign .int [B] "offset" (.alg (.add .int .scalarL
    (if cand then .mul .int .nil b a else .mul .int .nil a b)
    (.ref .int [B] "n_offsets")))

theorem site_pair (M : Algebra Ext) (N B : Nat) (s : State Ext) :
    step M (site Bool.false N B) s=step M (site Bool.true N B) s := by
  cases h : s.regs .int [] "pid_m" <;>
    cases h' : s.regs .int [B] "n_offsets" <;>
    simp [site,step,evalExpr,evalOp_unfold,numeric,bop,h,h',Broadcast.leftIndex,Broadcast.rightIndex]
  congr 1
  funext i
  simp [bop,Broadcast.leftIndex,Broadcast.rightIndex,Int.mul_comm]

theorem site_safe (M : Algebra Ext) (b : RegionBounds) (cand : Bool) (N B : Nat) (s : State Ext) :
    Safety.stepSafe M b (site cand N B) s := by
  cases cand <;> simp [site,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold]

def body (cand : Bool) (N B : Nat) (init : ComputeStmt) (rest : List ComputeStmt) :=
  init :: site cand N B :: rest

theorem body_pair (M : Algebra Ext) (N B : Nat) (init : ComputeStmt) (rest : List ComputeStmt) (s : State Ext) :
    run M (body Bool.false N B init rest) s=run M (body Bool.true N B init rest) s ∧
      ∀ b,Safety.traceSafeList M b (body Bool.false N B init rest) s ↔
        Safety.traceSafeList M b (body Bool.true N B init rest) s := by
  constructor
  · simp only [body,run,site_pair]
  · intro b
    simp only [body,Safety.traceSafeList_cons,site_safe,site_pair,true_and]

theorem range_pair (M : Algebra Ext) (N B : Nat) (init : ComputeStmt) (rest : List ComputeStmt)
    (idx : RegName) (start stop : Int) (stride : Nat) (s : State Ext) :
    rangeInt M idx start stop stride (body Bool.false N B init rest) s =
      rangeInt M idx start stop stride (body Bool.true N B init rest) s ∧
      ∀ b,Safety.rangeIntSafe M b idx start stop stride (body Bool.false N B init rest) s ↔
        Safety.rangeIntSafe M b idx start stop stride (body Bool.true N B init rest) s := by
  induction start using (measure (fun i : Int => (stop-i).toNat)).wf.induction generalizing s with
  | h cur ih =>
    by_cases hz : stride=0
    · simp [rangeInt,Safety.rangeIntSafe_unfold,hz]
    by_cases inside : cur<stop
    · have less : (stop-(cur+stride:Int)).toNat<(stop-cur).toNat := by omega
      have next := ih (cur+stride) less
      have body := body_pair M N B init rest (s.setReg idx .int [] (fun _=>cur))
      constructor
      · rw [rangeInt,rangeInt]
        simp only [hz,if_false,inside,if_true,body.1]
        cases hh : run M (SoftmaxOptimize.RoundedFP.body Bool.true N B init rest) (s.setReg idx .int [] (fun _=>cur)) <;> simp [Option.bind,(next _).1]
      · intro b
        rw [Safety.rangeIntSafe_unfold,Safety.rangeIntSafe_unfold]
        simp only [hz,if_false,inside,if_true,body.1,(body.2 b)]
        cases hh : run M (SoftmaxOptimize.RoundedFP.body Bool.true N B init rest) (s.setReg idx .int [] (fun _=>cur))
        · rfl
        · exact and_congr Iff.rfl ((next _).2 b)
    · simp [rangeInt,Safety.rangeIntSafe_unfold,hz,inside]

theorem loop_pair (M : Algebra Ext) (N B : Nat) (init : ComputeStmt) (rest : List ComputeStmt)
    (idx : RegName) (start stop : Op .int []) (stride : Op .nat []) (s : State Ext) :
    step M (.forRangeInt idx start stop stride (body Bool.false N B init rest)) s =
      step M (.forRangeInt idx start stop stride (body Bool.true N B init rest)) s ∧
      ∀ b,Safety.stepSafe M b (.forRangeInt idx start stop stride (body Bool.false N B init rest)) s ↔
        Safety.stepSafe M b (.forRangeInt idx start stop stride (body Bool.true N B init rest)) s := by
  constructor
  · simp only [step]
    cases hs : evalOp M none start s <;> cases ht : evalOp M none stop s <;> cases hd : evalOp M none stride s <;>
      simp [Option.bind,(range_pair M N B init rest idx _ _ _ s).1]
  · intro b
    simp only [Safety.stepSafe_unfold]
    cases hs : evalOp M none start s <;> cases ht : evalOp M none stop s <;> cases hd : evalOp M none stride s <;>
      simp [Option.bind,(range_pair M N B init rest idx _ _ _ s).2 b]

theorem source_pair (M : Algebra Ext) (Y X : RegionName) (m N B : Nat) (s : State Ext) :
    FP.Structural.exec M (softmax_kernel_online_v2_repairedKernel Y X m N B) s =
      FP.Structural.exec M (softmax_kernel_online_v2_index_commutedKernel Y X m N B) s ∧
      ∀ b,TraceSafe M b (softmax_kernel_online_v2_repairedKernel Y X m N B) s ↔
        TraceSafe M b (softmax_kernel_online_v2_index_commutedKernel Y X m N B) s := by
  have run_map (code : List ComputeStmt) : (∀ st ∈ code,∀ t,
        step M st t=step M (commuteLoop N B st) t ∧ ∀ b,Safety.stepSafe M b st t ↔ Safety.stepSafe M b (commuteLoop N B st) t) →
      ∀ t,run M code t=run M (code.map (commuteLoop N B)) t ∧
        ∀ b,Safety.traceSafeList M b code t ↔ Safety.traceSafeList M b (code.map (commuteLoop N B)) t := by
    induction code with
    | nil => intros; exact ⟨rfl,fun _=>Iff.rfl⟩
    | cons st rest ih =>
      intro same t
      have next := ih (fun st member=>same st (List.mem_cons_of_mem _ member))
      have eq := same st List.mem_cons_self t
      constructor
      · simp only [List.map_cons,run,eq.1]
        cases h : step M (commuteLoop N B st) t <;> simp [Option.bind,(next _).1]
      · intro b
        simp only [List.map_cons,Safety.traceSafeList_cons,eq.1,eq.2]
        exact and_congr Iff.rfl (forall_congr' fun u=>imp_congr_right fun _=>(next u).2 b)
  have same (st : ComputeStmt) (h : st∈(softmax_kernel_online_v2_repairedKernel Y X m N B).surfaceBody) (t : State Ext) :
      step M st t=step M (commuteLoop N B st) t ∧
      ∀ b,Safety.stepSafe M b st t ↔ Safety.stepSafe M b (commuteLoop N B st) t := by
    simp only [softmax_kernel_online_v2_repairedKernel,ComputeKernel.surfaceBody,List.mem_append,List.mem_cons,List.mem_nil_iff,or_false] at h
    rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    all_goals first | exact ⟨rfl,fun _=>Iff.rfl⟩ | exact loop_pair M N B _ _ _ _ _ _ t
  have pair := run_map _ same s
  unfold FP.Structural.exec TraceSafe
  rw [ReadableSource.candidate_body]
  exact pair

theorem no_strong_refutation (Y X : RegionName) (m N : Nat) :
    ¬ ((original Y X m N).pair (candidate Y X m N)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let a:=softmax_kernel_online_v2_repairedKernel Y X m N (Config.tile N)
  let z:=softmax_kernel_online_v2_index_commutedKernel Y X m N (Config.tile N)
  let g:LaunchProgram:={pids:=fun _=>0}
  have hx : xs=[(a,g)] := (serialization_single _ _).mp hxs
  have hy : Serialization ((candidate Y X m N).launches vals) [(z,g)] :=
    (serialization_single _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(z,g)] r plans) u := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (RoundedKernelPair.backend r plans) a ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some =
      (FP.Structural.exec (RoundedKernelPair.backend r plans) z ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some
    exact congrArg (fun x : Option (State Ext)=>x.bind some)
      (source_pair (RoundedKernelPair.backend r plans) Y X m N (Config.tile N) _).1
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean no_strong_refutation
#axiomsClean source_pair
end
end VeriTile.Bench.Repairs.SoftmaxOptimize.RoundedFP
