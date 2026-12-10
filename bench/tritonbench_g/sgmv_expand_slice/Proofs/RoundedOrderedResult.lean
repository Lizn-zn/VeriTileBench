import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedValueLaw
import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedSerialization

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SourceGrid
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000

private theorem batch_order (columns b : Nat) (s : Segment) (live : s.active ∧ 0<columns)
    (js : List Job) (perm : js.Perm (batchJobs columns b s)) :
    ∃ ids : List Nat,ids.Perm (List.range (tiles s.length*tiles columns)) ∧
      js=ids.map (fun pid=>⟨b,pid,tiles s.length*tiles columns⟩) := by
  let f : Nat→Job := fun pid=>⟨b,pid,tiles s.length*tiles columns⟩
  let ids := js.map Job.pid
  have hp : js.Perm ((List.range (tiles s.length*tiles columns)).map f) := by
    simpa [batchJobs,live,f] using perm
  have hm := hp.map Job.pid
  have hf : Job.pid ∘ f = id := rfl
  rw [List.map_map,hf,List.map_id] at hm
  refine ⟨ids,hm,?_⟩
  rw [show ids.map f=js.map (f∘Job.pid) by simp [ids,List.map_map]]
  calc
    js=js.map id := (List.map_id _).symm
    _=js.map (f∘Job.pid) := by
      apply List.map_congr_left
      intro j hj
      obtain ⟨pid,_,rfl⟩ := List.mem_map.mp (hp.subset hj)
      rfl

private theorem fold_batch (shape : Shape) (s : Segment)
    (update : Nat→Nat→Ext→Ext) (ids : List Nat)
    (perm : ids.Perm (List.range (tiles s.length*tiles shape.columns))) (previous : Nat→Nat→Ext) :
    ids.foldl (fun y pid=>GridFold.step shape s update pid y) previous =
      fun r c=>if ActiveCell shape s r c then update r c (previous r c) else previous r c := by
  funext r c
  rw [GridFold.fold_once _ _ _ _ (perm.nodup_iff.mpr List.nodup_range)]
  by_cases h : ActiveCell shape s r c
  · simp [h,perm.mem_iff,List.mem_range.mpr (GridFold.owner_bound shape s r c h)]
  · simp [h]

private theorem one_batch (M : Algebra Ext) (D : SourceBody.DotImplementation Ext)
    (a : SourceABI) (p : KernelArgs) (shape : Shape) (s : Segment)
    (X : Nat→Nat→Ext) (W : Nat→Nat→Nat→Ext) (update : Nat→Nat→Ext→Ext)
    (law : ValueLaw M D a p shape s X W id update)
    (separation : PrivateRegions p) (fits : SegmentFits shape s) (live : s.active ∧ 0<shape.columns)
    (slice : p.slice=shape.slice) (capacity : shape.slice+shape.columns ≤ shape.outputColumns)
    (layout : GridStride.Contiguous shape.outputRows shape.outputColumns p.outputRowStride p.outputColumnStride)
    (js : List Job) (perm : js.Perm (batchJobs shape.columns p.batch s))
    (initial : State Ext) (previous : Nat→Nat→Ext)
    (memory : SourceMemory.Inputs a p shape initial X W)
    (output : SourceSuffix.OutputMemory a p shape initial previous) (metadata : Metadata p s initial) :
    ∃ final,runSourceJobs (SourceBody.install M D) a p js initial=some final ∧
      SourceSuffix.OutputMemory a p shape final (formulaStep shape (fun _=>update) s previous) ∧
      ReadFrame p initial final := by
  obtain ⟨ids,ip,rfl⟩ := batch_order shape.columns p.batch s live js perm
  obtain ⟨final,run,read,frame⟩:=run_pids M D a p shape s X W id update law separation fits live.1 slice live.2
      capacity layout ids (fun pid h=>List.mem_range.mp (ip.mem_iff.mp h)) initial previous memory output metadata
  rw [fold_batch shape s update ids ip previous] at read
  exact ⟨final,run,read,frame⟩

theorem ordered_result (M : Algebra Ext) (D : SourceBody.DotImplementation Ext)
    (a : SourceABI) (p : KernelArgs) (shape : Shape) (segments : List Segment)
    (X : Nat→Nat→Ext) (W : Nat→Nat→Nat→Ext)
    (update : Segment→Nat→Nat→Ext→Ext)
    (laws : ∀ batch segment,segment∈segments → segment.active → 0<shape.columns →
      ValueLaw M D a {p with batch:=batch} shape segment X W id (update segment))
    (separation : PrivateRegions p) (fits : ∀ segment∈segments,SegmentFits shape segment)
    (slice : p.slice=shape.slice) (capacity : shape.slice+shape.columns ≤ shape.outputColumns)
    (layout : GridStride.Contiguous shape.outputRows shape.outputColumns p.outputRowStride p.outputColumnStride)
    (first : Nat) (js : List Job) (order : BatchOrder shape.columns first segments js)
    (initial : State Ext) (previous : Nat→Nat→Ext)
    (memory : SourceMemory.Inputs a p shape initial X W)
    (output : SourceSuffix.OutputMemory a p shape initial previous) (metadata : MetadataList p first segments initial) :
    ∃ final, runSourceJobs (SourceBody.install M D) a p js initial=some final ∧
      SourceSuffix.OutputMemory a p shape final (segments.foldl (fun y segment=>formulaStep shape update segment y) previous) ∧
      ReadFrame p initial final := by
  induction order generalizing initial previous with
  | nil=>exact ⟨initial,rfl,output,fun _ _ _=>rfl⟩
  | @cons b segment tail jobs rest perm sorted ih=>
    have tailFits : ∀ seg∈tail,SegmentFits shape seg := fun seg hs=>fits seg (by simp [hs])
    have tailLaws : ∀ batch seg, seg∈tail → seg.active → 0<shape.columns →
      ValueLaw M D a {p with batch:=batch} shape seg X W id (update seg) :=
      fun batch seg hs=>laws batch seg (by simp [hs])
    by_cases live : segment.active ∧ 0<shape.columns
    · obtain ⟨next,ran,observed,fr⟩ := one_batch M D a {p with batch:=b} shape segment X W (update segment)
        (laws b segment (by simp) live.1 live.2) (separation_batch p b separation) (fits segment (by simp))
        live slice capacity layout jobs perm initial previous (input_batch a p b shape initial X W memory)
        output (metadata.1 live.1)
      have nextMem := inputs_frame a p shape initial next X W memory separation fr
      have nextMeta := metadataList_frame p (b+1) tail initial next separation metadata.2 fr
      obtain ⟨final,rr,obs,frame⟩:=ih tailLaws tailFits next (formulaStep shape update segment previous)
        nextMem observed nextMeta
      refine ⟨final,?_,obs,?_⟩
      · rw [source_jobs_append]
        rw [runner_batch] at ran
        rw [ran,Option.bind_some,rr]
      · intro reg hreg off
        exact (frame reg hreg off).trans (fr reg hreg off)
    · have empty : jobs=[] := List.perm_nil.mp (by simpa [batchJobs,live] using perm)
      subst jobs
      obtain ⟨final,rr,obs,frame⟩:=ih tailLaws tailFits initial previous memory output metadata.2
      refine ⟨final,rr,?_,frame⟩
      simpa only [List.foldl_cons,inactive_formula shape update segment previous live] using obs

#axiomsClean ordered_result
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
