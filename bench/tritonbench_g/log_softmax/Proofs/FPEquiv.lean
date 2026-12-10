import bench.tritonbench_g.log_softmax.FPEquiv
import bench.tritonbench_g.log_softmax.Proofs.LegacyFPEquiv
import bench.tritonbench_g.log_softmax.Proofs.KernelSafety
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.LogSoftmax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Address
open VeriTile.Bench.Repairs.ApplyPenalty
open scoped VeriTile.Spec
noncomputable section
open Classical
set_option maxHeartbeats 9000000
set_option maxRecDepth 40000
set_option linter.unusedSimpArgs false

private def load (A : Algebra Ext) (fallback : Ext) (X : RegionName)
    (M N K BM C : Nat) (s : State Ext) : Values Ext .real [BM,C] :=
  fun i => A.cast (some .fp32) .real .real (A.fp32Load (Kernel.loaded fallback X M N K BM C s i))

private def actualValue (A : Algebra Ext) (d : Direction) (M N K BM C : Nat) (s : State Ext) :
    Values Ext .real [BM,C] :=
  let x := load A A.negInf "input" M N K BM C s
  let g := load A (A.literal (some .fp32) .real 0) "gradient" M N K BM C s
  let add := A.binary (some .fp32) .real
  match d with
  | .forward =>
    let maxs := A.reduceMax (some .fp32) (shape := [BM,C]) (1 : Fin 2) Bool.false x
    let delta : Values Ext .real [BM,C] := fun i => add .sub (x i) (maxs (i.1,()))
    let numerator : Values Ext .real [BM,C] := fun i => A.unary (some .fp32) (.exp) (delta i)
    let sums := A.reduceSum (some .fp32) (shape := [BM,C]) (1 : Fin 2) Bool.false numerator
    fun i => add .sub (delta i) (A.unary (some .fp32) .log (sums (i.1,())))
  | .backward =>
    let sums := A.reduceSum (some .fp32) (shape := [BM,C]) (1 : Fin 2) Bool.false g
    fun i => add .sub (g i) (add .mul (A.unary (some .fp32) .exp (A.cast (some .fp32) .real .real (x i))) (sums (i.1,())))

private theorem forward_exec (A : Algebra Ext) (M N K BM C : Nat) (s : State Ext) (hc : 0<C) :
    ∃ final,FP.Structural.exec A (KernelGrid.program .forward Bool.false M N K BM C) s=some final ∧
      final.mem=(Kernel.stores "output" M N K BM C s (actualValue A .forward M N K BM C s)).mem := by
  simp (config := { unfoldPartialApp := Bool.true }) [KernelGrid.program,Source.log_softmax_kernel_repairedKernel,FP.Structural.exec,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,ComputeDType.eraseDType,
    numeric,bop,natLt,numericLt,Region.cast,
    Kernel.active,Kernel.address,Kernel.signedClamp,Kernel.loaded,load,actualValue,Kernel.stores,TileShape.axisDim,TileShape.insertAxisIndex,
    TileShape.eraseAxis,TileShape.dropInsertedIndex,
    toFloat,ofFloat,hc,Nat.ne_of_gt hc,State.setReg,and_assoc,
    VeriTile.Bench.Repairs.MaxReduction.Source.masked_mem,
    -Nat.cast_mul, -Nat.cast_add, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt, Function.comp_def, show (0.0 : ℝ)=0 by norm_num]
  all_goals rfl

private theorem backward_exec (A : Algebra Ext) (M N K BM C : Nat) (s : State Ext) :
    ∃ final,FP.Structural.exec A (KernelGrid.program .backward Bool.false M N K BM C) s=some final ∧
      final.mem=(Kernel.stores "output" M N K BM C s (actualValue A .backward M N K BM C s)).mem := by
  simp (config := { unfoldPartialApp := Bool.true }) [KernelGrid.program,Source.log_softmax_backward_kernel_repairedKernel,FP.Structural.exec,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,ComputeDType.eraseDType,
    numeric,bop,natLt,numericLt,Region.cast,
    Kernel.active,Kernel.address,Kernel.signedClamp,Kernel.loaded,load,actualValue,Kernel.stores,TileShape.axisDim,TileShape.insertAxisIndex,
    TileShape.eraseAxis,TileShape.dropInsertedIndex,
    toFloat,ofFloat,State.setReg,and_assoc,
    VeriTile.Bench.Repairs.MaxReduction.Source.masked_mem,
    -Nat.cast_mul, -Nat.cast_add, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt, Function.comp_def, show (0.0 : ℝ)=0 by norm_num]
  all_goals rfl

private theorem forward_same [Inhabited A] (algebra : Algebra A) (O X : RegionName)
    (M N K BM C : Nat) (s : State A) :
    FP.Structural.exec algebra (Source.log_softmax_kernel_repairedKernel O X M N K BM C) s =
      FP.Structural.exec algebra (Source.log_softmax_kernel_repaired_index_commutedKernel O X M N K BM C) s := by
  have firstSteps : run algebra ((Source.log_softmax_kernel_repairedKernel O X M N K BM C).surfaceBody.take 3) s =
      run algebra ((Source.log_softmax_kernel_repaired_index_commutedKernel O X M N K BM C).surfaceBody.take 3) s := by
    simp [Source.log_softmax_kernel_repairedKernel,Source.log_softmax_kernel_repaired_index_commutedKernel,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalOp_unfold,numeric,ComputeDType.eraseDType,Option.bind]
    congr 1
    funext i
    simp [bop,Broadcast.leftIndex,Broadcast.rightIndex,Nat.mul_comm,Int.mul_comm]
  change run algebra (Source.log_softmax_kernel_repairedKernel O X M N K BM C).surfaceBody s =
    run algebra (Source.log_softmax_kernel_repaired_index_commutedKernel O X M N K BM C).surfaceBody s
  rw [←List.take_append_drop 3 (Source.log_softmax_kernel_repairedKernel O X M N K BM C).surfaceBody,
    ←List.take_append_drop 3 (Source.log_softmax_kernel_repaired_index_commutedKernel O X M N K BM C).surfaceBody]
  rw [run_append,run_append,firstSteps]
  rfl

private theorem backward_same [Inhabited A] (algebra : Algebra A) (Y G O : RegionName)
    (M N K BM C : Nat) (s : State A) :
    FP.Structural.exec algebra (Source.log_softmax_backward_kernel_repairedKernel Y G O M N K BM C) s =
      FP.Structural.exec algebra (Source.log_softmax_backward_kernel_repaired_index_commutedKernel Y G O M N K BM C) s := by
  have firstSteps : run algebra ((Source.log_softmax_backward_kernel_repairedKernel Y G O M N K BM C).surfaceBody.take 3) s =
      run algebra ((Source.log_softmax_backward_kernel_repaired_index_commutedKernel Y G O M N K BM C).surfaceBody.take 3) s := by
    simp [Source.log_softmax_backward_kernel_repairedKernel,Source.log_softmax_backward_kernel_repaired_index_commutedKernel,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalOp_unfold,numeric,ComputeDType.eraseDType,Option.bind]
    congr 1
    funext i
    simp [bop,Broadcast.leftIndex,Broadcast.rightIndex,Nat.mul_comm,Int.mul_comm]
  change run algebra (Source.log_softmax_backward_kernel_repairedKernel Y G O M N K BM C).surfaceBody s =
    run algebra (Source.log_softmax_backward_kernel_repaired_index_commutedKernel Y G O M N K BM C).surfaceBody s
  rw [←List.take_append_drop 3 (Source.log_softmax_backward_kernel_repairedKernel Y G O M N K BM C).surfaceBody,
    ←List.take_append_drop 3 (Source.log_softmax_backward_kernel_repaired_index_commutedKernel Y G O M N K BM C).surfaceBody]
  rw [run_append,run_append,firstSteps]
  rfl

private abbrev Ev (BM C : Nat) := (Nat × Nat) × TileIndex [BM,C]
private def events (M N K BM C : Nat) (p : Nat × Nat) : List (Ev BM C) :=
  ((TileShape.allIndices [BM,C]).filter fun i => decide (Kernel.active M N K BM p.1 p.2 i)).map (fun i => (p,i))
private def eventKey (M N K BM C : Nat) (e : Ev BM C) : RegionName × Nat :=
  ("output",Kernel.address M N K BM e.1.1 e.1.2 e.2)
private def eventValue (A : Algebra Ext) (d : Direction) (M N K BM C : Nat) (s : State Ext) (e : Ev BM C) : Cell Ext :=
  .mk .real (actualValue A d M N K BM C (KernelGrid.positioned s e.1.1 e.1.2) e.2)
private theorem event_active {M N K BM C : Nat} {p : Nat × Nat} {e : Ev BM C}
    (h : e∈events M N K BM C p) : Kernel.active M N K BM e.1.1 e.1.2 e.2 := by
  obtain ⟨i,hi,rfl⟩ := List.mem_map.mp h
  rw [List.mem_filter] at hi
  exact of_decide_eq_true hi.2
private theorem key_coord {M N K BM C : Nat} (e : Ev BM C) (h : Kernel.active M N K BM e.1.1 e.1.2 e.2) :
    eventKey M N K BM C e = KernelGrid.key (⟨e.1.1*BM+e.2.1.val,h.1⟩,⟨e.2.2.1.val,h.2.1⟩,⟨e.1.2,h.2.2⟩) := by
  simp [eventKey,KernelGrid.key,KernelGrid.address_active _ _ _ _ _ _ _ h,Address.linear]
private theorem key_unique {M N K BM C : Nat} (e f : Ev BM C)
    (he : Kernel.active M N K BM e.1.1 e.1.2 e.2) (hf : Kernel.active M N K BM f.1.1 f.1.2 f.2)
    (eq : eventKey M N K BM C e=eventKey M N K BM C f) : e=f := by
  have coord : ((⟨e.1.1*BM+e.2.1.val,he.1⟩,⟨e.2.2.1.val,he.2.1⟩,⟨e.1.2,he.2.2⟩)  : Coord M N K) =
      ((⟨f.1.1*BM+f.2.1.val,hf.1⟩,⟨f.2.2.1.val,hf.2.1⟩,⟨f.1.2,hf.2.2⟩) : Coord M N K) :=
    KernelGrid.key_injective ((key_coord e he).symm.trans (eq.trans (key_coord f hf)))
  have row : e.1.1*BM+e.2.1.val=f.1.1*BM+f.2.1.val := congrArg (fun q : Coord M N K => q.1.val) coord
  have col : e.2.2.1.val=f.2.2.1.val := congrArg (fun q : Coord M N K => q.2.1.val) coord
  have batch : e.1.2=f.1.2 := congrArg (fun q : Coord M N K => q.2.2.val) coord
  have bi := e.2.1.isLt
  have bj := f.2.1.isLt
  have pos : 0<BM := by omega
  have divrow (p : Nat) (i : Fin BM) : (p*BM+i.val)/BM=p := by
    rw [Nat.mul_comm p BM,Nat.mul_add_div pos,Nat.div_eq_of_lt i.isLt,Nat.add_zero]
  have pid : (e.1.1*BM+e.2.1.val)/BM=(f.1.1*BM+f.2.1.val)/BM := congrArg (fun k : Nat => k/BM) row
  rw [divrow,divrow] at pid
  apply Prod.ext
  · exact Prod.ext pid batch
  · apply Prod.ext
    · apply Fin.ext
      simp only [pid] at row; omega
    · apply Prod.ext
      · exact Fin.ext col
      · exact Subsingleton.elim _ _

private theorem value_stable (A : Algebra Ext) (d : Direction) (M N K BM C : Nat) (s t : State Ext)
    (input : ∀ i,t.mem "input" i=s.mem "input" i) (grad : ∀ i,t.mem "gradient" i=s.mem "gradient" i) :
    eventValue A d M N K BM C t=eventValue A d M N K BM C s := by
  funext e
  have hx : load A A.negInf "input" M N K BM C (KernelGrid.positioned t e.1.1 e.1.2) =
      load A A.negInf "input" M N K BM C (KernelGrid.positioned s e.1.1 e.1.2) := by
    funext i
    simp [load,Kernel.loaded,KernelGrid.positioned,input]
    all_goals split_ifs <;> rfl
  have hg : load A (A.literal (some .fp32) .real 0) "gradient" M N K BM C (KernelGrid.positioned t e.1.1 e.1.2) =
      load A (A.literal (some .fp32) .real 0) "gradient" M N K BM C (KernelGrid.positioned s e.1.1 e.1.2) := by
    funext i
    simp [load,Kernel.loaded,KernelGrid.positioned,grad]
    all_goals split_ifs <;> rfl
  simp only [eventValue,actualValue,hx,hg]

private theorem scatter (A : Algebra Ext) (d : Direction) (M N K BM C : Nat) (s t : State Ext)
    (p : Nat × Nat) (lanes : List (TileIndex [BM,C])) :
    KernelGrid.flatten (lanes.foldl (fun acc i => if Kernel.active M N K BM p.1 p.2 i then
      acc.write "output" (Kernel.address M N K BM p.1 p.2 i)
        (.mk .real (actualValue A d M N K BM C (KernelGrid.positioned s p.1 p.2) i)) else acc) t) =
      Scatter.run ((lanes.filter fun i => decide (Kernel.active M N K BM p.1 p.2 i)).map fun i => (p,i))
        (eventKey M N K BM C) (eventValue A d M N K BM C s) (KernelGrid.flatten t) := by
  induction lanes generalizing t with
  | nil => rfl
  | cons i rest ih =>
    by_cases h : Kernel.active M N K BM p.1 p.2 i
    · simp only [List.foldl_cons,if_pos h,List.filter_cons,decide_true,isTrue,if_true,List.map_cons]
      rw [ih,KernelGrid.flat_write]
      simp [h,Scatter.run,eventKey,eventValue]
      all_goals rfl
    · simp only [List.foldl_cons,if_neg h,List.filter_cons,decide_false,Bool.false_eq_true,if_false]
      simpa [h] using ih t

private theorem execution (A : Algebra Ext) (d : Direction) (M N K BM C : Nat)
    (hc : d=.forward → 0<C) (s : State Ext) (p : Nat × Nat) :
    ∃ t,FP.Structural.exec A (KernelGrid.program d Bool.false M N K BM C)
        (KernelGrid.positioned s p.1 p.2)=some t ∧
      KernelGrid.flatten t=Scatter.run (events M N K BM C p)
        (eventKey M N K BM C) (eventValue A d M N K BM C s) (KernelGrid.flatten s) := by
  have raw : ∃ t,FP.Structural.exec A (KernelGrid.program d Bool.false M N K BM C)
      (KernelGrid.positioned s p.1 p.2)=some t ∧
      t.mem=(Kernel.stores "output" M N K BM C (KernelGrid.positioned s p.1 p.2)
        (actualValue A d M N K BM C (KernelGrid.positioned s p.1 p.2))).mem := by
    cases d
    · exact forward_exec A M N K BM C _ (hc rfl)
    · exact backward_exec A M N K BM C _
  obtain ⟨t,ran,memory⟩ := raw
  refine ⟨t,ran,?_⟩
  change (fun q : RegionName × Nat => t.mem q.1 q.2)=_
  rw [memory]
  simpa only [Kernel.stores,KernelGrid.positioned,if_true,show (1 : Nat)≠0 by decide,if_false,
    events,KernelGrid.flatten] using scatter A d M N K BM C s (KernelGrid.positioned s p.1 p.2) p
      (TileShape.allIndices [BM,C])

private def runGrid (d : Direction) (A : Algebra Ext) (candidate : Bool)
    (M N K BM C : Nat) : List (Nat × Nat) → State Ext → Option (State Ext)
  | [],s => some s
  | p::rest,s => do
    let t ← FP.Structural.exec A (KernelGrid.program d candidate M N K BM C) (KernelGrid.positioned s p.1 p.2)
    runGrid d A candidate M N K BM C rest t
private theorem same_run (d : Direction) (A : Algebra Ext) (M N K BM C : Nat) (order : List (Nat × Nat)) (s : State Ext) :
    runGrid d A Bool.false M N K BM C order s=runGrid d A Bool.true M N K BM C order s := by
  induction order generalizing s with
  | nil => rfl
  | cons p rest ih =>
    have same : FP.Structural.exec A (KernelGrid.program d Bool.false M N K BM C) (KernelGrid.positioned s p.1 p.2)=
        FP.Structural.exec A (KernelGrid.program d Bool.true M N K BM C) (KernelGrid.positioned s p.1 p.2) := by
      cases d
      · exact forward_same A "output" "input" M N K BM C _
      · exact backward_same A "input" "gradient" "output" M N K BM C _
    simp only [runGrid,same]
    cases FP.Structural.exec A (KernelGrid.program d Bool.true M N K BM C) (KernelGrid.positioned s p.1 p.2)
    · rfl
    · exact ih _

private theorem chain (d : Direction) (A : Algebra Ext)
    (M N K BM C : Nat) (hc : d=.forward → 0<C) (order : List (Nat × Nat)) (s : State Ext) :
    ∃ t,runGrid d A Bool.false M N K BM C order s=some t ∧
      KernelGrid.flatten t=Scatter.run (order.flatMap (events M N K BM C))
        (eventKey M N K BM C) (eventValue A d M N K BM C s) (KernelGrid.flatten s) := by
  induction order generalizing s with
  | nil => exact ⟨s,rfl,rfl⟩
  | cons p rest ih =>
    obtain ⟨mid,hm,hmem⟩ := execution A d M N K BM C hc s p
    obtain ⟨t,ht,htmem⟩ := ih mid
    have inputs (r : RegionName) (hr : r≠"output") (i : Nat) : mid.mem r i=s.mem r i := by
      change KernelGrid.flatten mid (r,i)=KernelGrid.flatten s (r,i)
      rw [hmem]
      exact Scatter.frame _ _ _ _ _ (fun q _ same => hr (congrArg Prod.fst same))
    have values := value_stable A d M N K BM C s mid (inputs "input" (by decide)) (inputs "gradient" (by decide))
    refine ⟨t,by simp only [runGrid,hm]; exact ht,?_⟩
    rw [htmem,values,hmem]
    simp only [List.flatMap_cons,Scatter.run,List.foldl_append]


private theorem active_in_order {M N K BM C : Nat} {order : List (Nat × Nat)} {e : Ev BM C}
    (h : e∈order.flatMap (events M N K BM C)) : Kernel.active M N K BM e.1.1 e.1.2 e.2 := by
  obtain ⟨p,hp,he⟩ := List.mem_flatMap.mp h
  exact event_active he
private theorem map_agree (d : Direction) (A : Algebra Ext) (M N K BM C : Nat)
    (l r : List (Nat × Nat)) (perm : l.Perm r) (s : State Ext) :
    Scatter.run (l.flatMap (events M N K BM C)) (eventKey M N K BM C)
      (eventValue A d M N K BM C s) (KernelGrid.flatten s) =
    Scatter.run (r.flatMap (events M N K BM C)) (eventKey M N K BM C)
      (eventValue A d M N K BM C s) (KernelGrid.flatten s) := by
  have mem (e : Ev BM C) : e∈l.flatMap (events M N K BM C) ↔ e∈r.flatMap (events M N K BM C) := by
    simp only [List.mem_flatMap,perm.mem_iff]
  funext q
  by_cases found : ∃ e∈l.flatMap (events M N K BM C),q=eventKey M N K BM C e
  · obtain ⟨e,he,rfl⟩ := found
    have hr := (mem e).mp he
    rw [Scatter.readback_on _ _ _ _ _ he,Scatter.readback_on _ _ _ _ _ hr]
    · intro f hf eq
      rw [key_unique f e (active_in_order hf) (active_in_order hr) eq]
    · intro f hf eq
      rw [key_unique f e (active_in_order hf) (active_in_order he) eq]
  · rw [Scatter.frame _ _ _ _ _ (fun e he eq=>found ⟨e,he,eq⟩),
        Scatter.frame _ _ _ _ _ (fun e he eq=>found ⟨e,(mem e).mpr he,eq⟩)]

private def prog (d : Direction) (side : Bool) (M N K BM C : Nat) (p : Nat × Nat) : LaunchProgram :=
  programOf (IO.launch d Exact.back side M N K BM C p)

private theorem serialized (d : Direction) (side : Bool) (M N K BM C : Nat)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations (KernelGrid.program d side M N K BM C) (IO.schedule d Exact.back side M N K BM C)] order) :
    ∃ ids : List (Nat × Nat), ids.Perm (KernelGrid.programs M N K BM) ∧
      order=ids.map (fun i=>(KernelGrid.program d side M N K BM C,prog d side M N K BM C i)) := by
  exact serialization_mapped _ (KernelGrid.programs M N K BM) (prog d side M N K BM C)
    (fun j=>(j.pids 0,j.pids 1)) (fun p=>by cases p; simp [prog,programOf,IO.launch]) order
    (by simpa [KernelLaunch.ofInvocations,IO.schedule,prog,List.map_map] using h)

private theorem schedule_run (d : Direction) (A : Algebra Ext) (side : Bool) (M N K BM C : Nat)
    (order : List (Nat × Nat)) (s : State Ext) :
    runSchedule (order.map (IO.launch d A side M N K BM C)) s=runGrid d A side M N K BM C order s := by
  induction order generalizing s with
  | nil => rfl
  | cons p rest ih =>
    simp only [List.map_cons,runSchedule,runGrid]
    have eq : (IO.launch d A side M N K BM C p).run s =
      FP.Structural.exec A (KernelGrid.program d side M N K BM C) (KernelGrid.positioned s p.1 p.2) := rfl
    rw [eq]
    cases FP.Structural.exec A (KernelGrid.program d side M N K BM C) (KernelGrid.positioned s p.1 p.2)
    · rfl
    · exact ih _
private theorem safe (d : Direction) (A : Algebra Ext) (side : Bool) (M N K BM C : Nat) (hc : d=.forward → 0<C)
    (bounds : RegionName → Nat) (input : ∀ i,i<M*N*K → i<bounds "input")
    (grad : d=.backward → ∀ i,i<M*N*K → i<bounds "gradient")
    (out : ∀ i,i<M*N*K → i<bounds "output")
    (order : List (Nat × Nat)) (s : State Ext) :
    ScheduleSafe bounds (order.map (IO.launch d A side M N K BM C)) s := by
  induction order generalizing s with
  | nil => trivial
  | cons p rest ih =>
    refine ⟨?_,fun t _=>ih t⟩
    cases d
    · cases side
      · exact KernelSafety.forward_source A "output" "input" M N K BM C ((IO.launch .forward A Bool.false M N K BM C p).initial s) (hc rfl) Bool.false bounds input out
      · exact KernelSafety.forward_source A "output" "input" M N K BM C ((IO.launch .forward A Bool.true M N K BM C p).initial s) (hc rfl) Bool.true bounds input out
    · cases side
      · exact KernelSafety.backward_source A "input" "gradient" "output" M N K BM C ((IO.launch .backward A Bool.false M N K BM C p).initial s) Bool.false bounds input (grad rfl) out
      · exact KernelSafety.backward_source A "input" "gradient" "output" M N K BM C ((IO.launch .backward A Bool.true M N K BM C p).initial s) Bool.true bounds input (grad rfl) out

specification equivalence (d : Direction) (M N K BM C : Nat) (R : Rules) : original d M N K BM C ≡[R] candidate d M N K BM C := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original d M N K BM C) (candidate d M N K BM C) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized d Bool.false M N K BM C (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized d Bool.true M N K BM C (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=l.map (IO.launch d A Bool.false M N K BM C) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,IO.launch]
  have rs : runsOn (ys vals) A=r.map (IO.launch d A Bool.true M N K BM C) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,IO.launch]
  have hc : d=.forward → 0<C := by intro eq; subst d; exact dom.1
  have bio : (IO.FP.io d M N K BM C).InBounds bounds vals := bounded
  have input : ∀ i,i<M*N*K → i<bounds "input" := by
    intro i hi; cases d
    · exact bio.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
    · exact bio.2.1 (0 : Fin 2) (⟨i,hi⟩,()) trivial
  have grad : d=.backward → ∀ i,i<M*N*K → i<bounds "gradient" := by
    intro eq i hi; subst d
    exact bio.2.1 (1 : Fin 2) (⟨i,hi⟩,()) trivial
  have out : ∀ i,i<M*N*K → i<bounds "output" := by
    intro i hi; cases d <;> exact bio.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  obtain ⟨a,ha,ma⟩ := chain d A M N K BM C hc l initial
  obtain ⟨b,hb,mb⟩ := chain d A M N K BM C hc r initial
  have eq : KernelGrid.flatten a=KernelGrid.flatten b := by
    rw [ma,mb]; exact map_agree d A M N K BM C l r (lp.trans rp.symm) initial
  have frame (t : State Ext) (ids : List (Nat × Nat))
      (mem : KernelGrid.flatten t=Scatter.run (ids.flatMap (events M N K BM C))
        (eventKey M N K BM C) (eventValue A d M N K BM C initial) (KernelGrid.flatten initial)) :
      (IO.FP.io d M N K BM C).Frame vals initial t := by
    intro region off outside
    change KernelGrid.flatten t (region,off)=KernelGrid.flatten initial (region,off)
    rw [mem]
    apply Scatter.frame
    intro e he same
    have ae := active_in_order he
    rw [key_coord e ae] at same
    have rEq := congrArg Prod.fst same
    have oEq := congrArg Prod.snd same
    have ho := Address.linear_bound (M:=M) (N:=N) (K:=K) (⟨e.1.1*BM+e.2.1.val,ae.1⟩,⟨e.2.2.1.val,ae.2.1⟩,⟨e.1.2,ae.2.2⟩)
    change region="output" at rEq
    change off=Address.linear _ at oEq
    have lt : off<M*N*K := by rw [oEq]; exact ho
    cases d <;>
      exact (outside.1 (0 : Fin 1) (⟨off,lt⟩,()) trivial).elim (fun h=>h rEq) (fun h=>h rfl)
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l ma,frame b r mb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact safe d A Bool.false M N K BM C hc bounds input grad out l initial
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact safe d A Bool.true M N K BM C hc bounds input grad out r initial
  · change runSchedule (runsOn (xs vals) A) initial=some a; rw [ls,schedule_run]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial=some b; rw [rs,schedule_run,←same_run]; exact hb
  · intro o j active
    cases d <;> change Fin 1 at o <;> fin_cases o <;>
      exact congrArg (mapCell id) (congrFun eq ("output",j.1.val))

theorem legal_inputs (d : Direction) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io d 1 1 1 1 1).Inputs,
      IO.FP.admissible d 1 1 1 1 1 vals ∧ StandardInputs (IO.FP.io d 1 1 1 1 1) vals ∧
      ∃ bounds s, (IO.FP.io d 1 1 1 1 1).InBounds bounds vals ∧ (IO.FP.io d 1 1 1 1 1).InputCells vals s := by
  classical
  let vals : (IO.FP.io d 1 1 1 1 1).Inputs := fun i _ => defaultValue (IO.FP.io d 1 1 1 1 1).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io d 1 1 1 1 1).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · cases d
    · exact Nat.one_pos
    · trivial
  · intro i j _
    cases d
    · change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
    · change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      cases d
      · change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 2 at i; fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j _
      cases d <;> change Fin 1 at i <;> fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i; cases d <;> exact i.elim0
  · intro i j _
    cases d
    · change Fin 1 at i; fin_cases i; rfl
    · change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.LogSoftmax.RoundedFP
