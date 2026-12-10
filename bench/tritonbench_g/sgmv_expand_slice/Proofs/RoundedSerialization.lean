import bench.tritonbench_g.sgmv_expand_slice.FPEquiv
import bench.support.FP.Rounded.LaunchDomain
import bench.tritonbench_g.sgmv_expand_slice.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 20000

def program (j : Job) : LaunchProgram where
  pids := fun ax=>if ax=0 then j.pid else 0
  numPids := some fun ax=>if ax=0 then j.count else 1

def launchList (K : KernelArgs → ComputeKernel) (p : KernelArgs) (shape : Shape) (b : Nat) :
    List Segment → List KernelLaunch
  | []=>[]
  | s::ss=>⟨K {p with batch:=b},(batchJobs shape.columns b s).map program⟩::launchList K p shape (b+1) ss

private theorem batch_mem (c b : Nat) (s : Segment) (j : Job)
    (h : j∈batchJobs c b s) : j.batch=b := by
  unfold batchJobs at h
  split at h
  · obtain ⟨i,_,rfl⟩:=List.mem_map.mp h
    rfl
  · simp at h

private theorem jobs_ge (c b : Nat) (ss : List Segment) (j : Job)
    (h : j∈jobsFrom c b ss) : b≤j.batch := by
  induction ss generalizing b with
  | nil=>simp [jobsFrom] at h
  | cons s ss ih=>
    rw [jobsFrom,List.mem_append] at h
    rcases h with h|h
    · exact le_of_eq (batch_mem c b s j h).symm
    · exact Nat.le_of_succ_le (ih (b+1) h)

private theorem filter_batch (c b : Nat) (s : Segment) (ss : List Segment) :
    (jobsFrom c b (s::ss)).filter (fun j=>j.batch==b)=batchJobs c b s := by
  rw [jobsFrom,List.filter_append]
  have h1 : (batchJobs c b s).filter (fun j=>j.batch==b)=batchJobs c b s := by
    apply List.filter_eq_self.mpr
    intro j h
    simp [batch_mem c b s j h]
  have h2 : (jobsFrom c (b+1) ss).filter (fun j=>j.batch==b)=[] := by
    apply List.filter_eq_nil_iff.mpr
    intro j hj
    have h:=jobs_ge c (b+1) ss j hj
    simp [show j.batch≠b by omega]
  rw [h1,h2,List.append_nil]

private theorem filter_later (c b k : Nat) (s : Segment) (ss : List Segment) (h : b<k) :
    (jobsFrom c b (s::ss)).filter (fun j=>j.batch==k) =
      (jobsFrom c (b+1) ss).filter (fun j=>j.batch==k) := by
  rw [jobsFrom,List.filter_append]
  have hn : (batchJobs c b s).filter (fun j=>j.batch==k)=[] := by
    apply List.filter_eq_nil_iff.mpr
    intro j hj
    simp [batch_mem c b s j hj,show b≠k by omega]
  rw [hn,List.nil_append]

private theorem launchList_eq (K : KernelArgs → ComputeKernel) (p : KernelArgs) (shape : Shape)
    (b : Nat) (ss : List Segment) :
    (List.range' b ss.length).map (fun k=>
      (⟨K {p with batch:=k},((jobsFrom shape.columns b ss).filter (fun j=>j.batch==k)).map program⟩ : KernelLaunch)) =
      launchList K p shape b ss := by
  induction ss generalizing b with
  | nil=>rfl
  | cons s ss ih=>
    rw [List.length_cons,List.range'_succ,List.map_cons,launchList,filter_batch]
    congr 1
    rw [←ih (b+1)]
    apply List.map_congr_left
    intro k hk
    have h : b<k := by
      have h := List.mem_range'.mp hk
      omega
    rw [filter_later _ _ _ _ _ h]

theorem public_launches (K : KernelArgs → ComputeKernel) (p : KernelArgs) (shape : Shape)
    (ss : List Segment) : launches K p shape ss=launchList K p shape 0 ss := by
  have h := launchList_eq K p shape 0 ss
  simpa [launches,program,jobs,List.range_eq_range'] using h

inductive BatchOrder (columns : Nat) : Nat→List Segment→List Job→Prop
  | nil (b : Nat) : BatchOrder columns b [] []
  | cons {b : Nat} {s : Segment} {ss : List Segment} {js rest : List Job} :
      js.Perm (batchJobs columns b s) → BatchOrder columns (b+1) ss rest →
      BatchOrder columns b (s::ss) (js++rest)

theorem order_mem (c b : Nat) (ss : List Segment) (js : List Job)
    (h : BatchOrder c b ss js) : js.Perm (jobsFrom c b ss) := by
  induction h with
  | nil=>rfl
  | cons hp _ ih=>exact hp.append ih

def item (K : KernelArgs → ComputeKernel) (p : KernelArgs) (j : Job) : ComputeKernel × LaunchProgram :=
  (K {p with batch:=j.batch},program j)

theorem serial (K : KernelArgs → ComputeKernel) (p : KernelArgs) (shape : Shape)
    (b : Nat) (ss : List Segment) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization (launchList K p shape b ss) xs) :
    ∃ js,BatchOrder shape.columns b ss js ∧ xs=js.map (item K p) := by
  induction ss generalizing b xs with
  | nil=>cases h; exact ⟨[],BatchOrder.nil b,rfl⟩
  | cons s ss ih=>
    change Serialization (⟨K {p with batch:=b},(batchJobs shape.columns b s).map program⟩::launchList K p shape (b+1) ss) xs at h
    cases h with
    | @cons _ _ ps tail perm tailSerial =>
      obtain ⟨rest,ordered,rfl⟩:=ih (b+1) tail tailSerial
      have one : Serialization [⟨K {p with batch:=b},(batchJobs shape.columns b s).map program⟩]
          (ps.map (fun g=>(K {p with batch:=b},g))) :=
        (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
      obtain ⟨js,hp,eq⟩ := serialization_mapped_on (K {p with batch:=b})
        (batchJobs shape.columns b s) program (fun g=>⟨b,g.pids 0,(g.numPids.getD (fun _=>0)) 0⟩)
        (fun j hj=>by
          rcases j with ⟨batch,pid,count⟩
          have hb := batch_mem _ _ _ _ hj
          change batch=b at hb
          subst batch
          rfl) _ one
      refine ⟨js++rest,BatchOrder.cons hp ordered,?_⟩
      rw [List.map_append,eq]
      congr 1
      apply List.map_congr_left
      intro j hj
      simp [item,batch_mem _ _ _ _ (hp.subset hj)]

#axiomsClean public_launches
#axiomsClean serial
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
