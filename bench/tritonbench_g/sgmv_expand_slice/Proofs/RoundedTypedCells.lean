import bench.tritonbench_g.sgmv_expand_slice.FPEquiv
import bench.tritonbench_g.sgmv_expand_slice.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SourceGrid PublicIO
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 20000

def TypedOutput (p : KernelArgs) (shape : Shape) (s : State Ext) : Prop :=
  ∀ row col, row<shape.outputRows → col<shape.outputColumns →
    ∃ v:Ext,s.mem p.output (row*p.outputRowStride+col*p.outputColumnStride)=.mk .real v

private theorem written_typed (M : Algebra Ext) (a : SourceABI) (ho : a.output=.single)
    (p : KernelArgs) (c : SourceSuffix.Coordinates) (s : State Ext) (acc : Values Ext .real [32,32])
    (offset : Nat) (typed : ∃ v:Ext,s.mem p.output offset=.mk .real v) :
    ∃ v:Ext,(SourceSuffix.written M a p c s acc).mem p.output offset=.mk .real v := by
  rcases a with ⟨ai,aw,ao,sw,lw,dw,flag⟩
  change ao=.single at ho
  subst ao
  let a : SourceABI := ⟨ai,aw,.single,sw,lw,dw,flag⟩
  change ∃ v:Ext,(SourceSuffix.written M a p c s acc).mem p.output offset=.mk .real v
  unfold SourceSuffix.written
  let value : TileIndex [32,32] → Ext := fun i=>SourceSuffix.outputValues M a p c s acc i
  have go (xs : List (TileIndex [32,32])) (t : State Ext) (ht : ∃ v:Ext,t.mem p.output offset=.mk .real v) :
      ∃ v:Ext,(xs.foldl (fun u i=>if SourceSuffix.active p c i then u.write p.output (SourceSuffix.offset p c i)
        (.mk .real (value i)) else u) t).mem p.output offset=.mk .real v := by
    induction xs generalizing t with
    | nil=>exact ht
    | cons i xs ih=>
      simp only [List.foldl_cons]
      by_cases hi : SourceSuffix.active p c i
      · rw [if_pos hi]
        apply ih
        by_cases he : offset=SourceSuffix.offset p c i
        · refine ⟨value i,?_⟩
          rw [he,State.write_same]
        · simpa only [State.write_other _ _ _ _ _ _ (Or.inr he)] using ht
      · rw [if_neg hi]
        exact ih t ht
  exact go (TileShape.allIndices [32,32]) s typed

theorem typed_schedule (M : Algebra Ext) (D : SourceBody.DotImplementation Ext)
    (a : SourceABI) (ho : a.output=.single) (p : KernelArgs) (shape : Shape) (segments : List Segment)
    (separation : PrivateRegions p) (columns : p.columns=shape.columns)
    (bounds : RegionName→Nat) (js : List Job) (s : State Ext)
    (infos : ∀ j∈js,JobInfo bounds p shape segments s j)
    (typed : TypedOutput p shape s) (final : State Ext)
    (ran : runSchedule (js.map (PublicIO.invocation (SourceBody.install M D) a p)) s=some final) :
    TypedOutput p shape final := by
  induction js generalizing s with
  | nil => cases ran; exact typed
  | cons j js ih=>
    let job := PublicIO.invocation (SourceBody.install M D) a p j
    let initial := job.initial s
    obtain ⟨seg,member,live,positive,pid,meta0,bs,bl,ba⟩ := infos j (by simp)
    have hp : initial.pids 0=j.pid := by simp [initial,job,PublicIO.invocation,Invocation.initial,bindRegisters]
    have hstart : (initial.mem p.starts j.batch).read .int=(seg.start:Int) := meta0.start
    have hlength : (initial.mem p.lengths j.batch).read .int=(seg.length:Int) := meta0.length
    have hadapter : (initial.mem p.adapters j.batch).read .int=(seg.adapter.getD 0:Int) := meta0.adapter
    have tile : initial.pids 0/tiles p.columns*32<seg.length :=
      SourceTile.pid_guard p.columns seg.length (initial.pids 0) (by simpa [columns] using positive)
        (by simpa [hp,columns] using pid)
    obtain ⟨next,run,mem⟩ := SourceExecution.kernel_execution M D a {p with batch:=j.batch} initial
      seg.start (seg.adapter.getD 0) seg.length hstart hlength hadapter live.1 tile
    have jrun : job.run s=some next := run
    have frame : ReadFrame p s next := by
      intro reg ne off
      rw [mem]
      exact SourceSuffix.written_frame _ _ _ _ _ _ _ _ (Or.inl ne)
    have nextTyped : TypedOutput p shape next := by
      intro row col hr hc
      rw [mem]
      exact written_typed M a ho _ _ _ _ _ (typed row col hr hc)
    have tailInfo : ∀ q∈js,JobInfo bounds p shape segments next q :=
      fun q hq=>PublicIO.job_info_frame bounds p shape segments s next q separation frame (infos q (by simp [hq]))
    change (job.run s).bind _=some final at ran
    rw [jrun,Option.bind_some] at ran
    exact ih next tailInfo nextTyped ran

#axiomsClean typed_schedule
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
