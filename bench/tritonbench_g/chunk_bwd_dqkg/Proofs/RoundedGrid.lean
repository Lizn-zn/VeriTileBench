import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedConnection
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedMixedGrid
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.LaunchPermutation
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed KernelNativeCarrier AddressBounds
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 32000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

private def prg (c : Config) (a : CTA c) : LaunchProgram :=
  {clearRegisters:=Bool.true,
   pids:=fun i=>if i=0 then a.key.val else if i=1 then a.time.val else if i=2 then a.head.val else 0,
   numPids:=some (fun i=>if i=0 then c.NK else if i=1 then c.NT else if i=2 then c.heads else 1)}
private def inv (A : Algebra Ext) (k : ComputeKernel) (c : Config) (a : CTA c) : Invocation Ext :=
  (prg c a).on k A

private theorem serial (c : Config) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (hx : Serialization [launch k c] xs) :
    ∃ a : List (CTA c), a.Perm (allCTAs c) ∧ xs=a.map (fun i=>(k,prg c i)) := by
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hx
  change ps.Perm ((allCTAs c).map (prg c)) at perm
  have h : (fun x y=>x.Perm (List.map (prg c) y)) ps (allCTAs c) := perm
  rw [←List.eq_map_comp_perm] at h
  obtain ⟨work,he,hp⟩:=h
  refine ⟨work,hp,?_⟩
  rw [eq,he,List.map_map]
  rfl

private theorem initial (c : Config) (k : ComputeKernel) (A : Algebra Ext) (a : CTA c) (s : State Ext) :
    (inv A k c a).initial s=Typed.prepare (nativeConfig c) s (KernelNative.nativeCTA a) := rfl

private theorem scheduled (r : Rounding) (plans : Plans) (c : Config) (work : List (CTA c)) (s : State Ext) :
    runSchedule (work.map (inv (model r plans) (Whole.kernel (nativeConfig c)) c)) s =
      mixedGrid (adapted r plans) (storeModel r plans) (actualDot r plans) (nativeConfig c)
        (work.map KernelNative.nativeCTA) s := by
  induction work generalizing s with
  | nil=>rfl
  | cons a rest ih=>
    simp only [List.map_cons,runSchedule, Invocation.run,initial,mixedGrid]
    change (exec (model r plans) (Whole.kernel (nativeConfig c))
      (Typed.prepare (nativeConfig c) s (KernelNative.nativeCTA a))).bind _ = _
    rw [actual_run,Option.bind_some]
    exact ih _

private theorem linear_one (n : Nat) (j : TileIndex [n]) :
    TileShape.linearIndex [n] j=j.1.val := by
  rcases j with ⟨i,⟨⟩⟩
  simp [TileShape.linearIndex]

private theorem capacity (c : Config) (vals : (IO.FP.io c).Inputs) (bounds : RegionName → Nat)
    (h : (IO.FP.io c).InBounds bounds vals) : Capacity c bounds := by
  apply RealIOResults.capacity_of_windows c bounds
  · intro i
    fin_cases i
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.1 (0:Fin 7) (j,()) trivial
      change TileShape.linearIndex [IO.inputSize c 0] (j,()) < bounds (IO.inputRegion 0) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.1 (1:Fin 7) (j,()) trivial
      change TileShape.linearIndex [IO.inputSize c 1] (j,()) < bounds (IO.inputRegion 1) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.1 (2:Fin 7) (j,()) trivial
      change TileShape.linearIndex [IO.inputSize c 2] (j,()) < bounds (IO.inputRegion 2) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.1 (3:Fin 7) (j,()) trivial
      change TileShape.linearIndex [IO.inputSize c 3] (j,()) < bounds (IO.inputRegion 3) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.1 (4:Fin 7) (j,()) trivial
      change TileShape.linearIndex [IO.inputSize c 4] (j,()) < bounds (IO.inputRegion 4) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.1 (5:Fin 7) (j,()) trivial
      change TileShape.linearIndex [IO.inputSize c 5] (j,()) < bounds (IO.inputRegion 5) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.1 (6:Fin 7) (j,()) trivial
      change TileShape.linearIndex [IO.inputSize c 6] (j,()) < bounds (IO.inputRegion 6) at hb
      simpa only [linear_one] using hb
  · intro o
    fin_cases o
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.2.1 (0:Fin 3) (j,()) trivial
      change TileShape.linearIndex [IO.outputSize c 0] (j,()) < bounds (IO.outputRegion 0) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.2.1 (1:Fin 3) (j,()) trivial
      change TileShape.linearIndex [IO.outputSize c 1] (j,()) < bounds (IO.outputRegion 1) at hb
      simpa only [linear_one] using hb
    · apply NativeImplements.length_bound
      intro j
      have hb:=h.2.2.1 (2:Fin 3) (j,()) trivial
      change TileShape.linearIndex [IO.outputSize c 2] (j,()) < bounds (IO.outputRegion 2) at hb
      simpa only [linear_one] using hb

private theorem safe (r : Rounding) (plans : Plans) (c : Config) (work : List (CTA c)) (s : State Ext)
    (bounds : RegionName → Nat) (cap : Capacity c bounds) :
    ScheduleSafe bounds (work.map (inv (model r plans) (Whole.kernel (nativeConfig c)) c)) s := by
  induction work generalizing s with
  | nil=>trivial
  | cons a rest ih=>
    refine ⟨?_,fun t _=>ih t⟩
    change TraceSafe _ _ _ ((inv _ _ c a).initial s)
    rw [initial]
    exact actual_safe r plans (nativeConfig c) s (KernelNative.nativeCTA a) bounds cap

private theorem same (A : Algebra Ext) (c : Config) (work : List (CTA c)) (s : State Ext) :
    runSchedule (work.map (inv A (Whole.kernel (nativeConfig c)) c)) s =
      runSchedule (work.map (inv A (PairConnection.kernel (nativeConfig c)) c)) s ∧
    ∀ bounds,ScheduleSafe bounds (work.map (inv A (Whole.kernel (nativeConfig c)) c)) s ↔
      ScheduleSafe bounds (work.map (inv A (PairConnection.kernel (nativeConfig c)) c)) s :=
  schedule_congruence (inv A (Whole.kernel (nativeConfig c)) c) (inv A (PairConnection.kernel (nativeConfig c)) c)
    (fun a t=>(PairConnection.source_pair A (nativeConfig c)).run (Typed.prepare (nativeConfig c) t (KernelNative.nativeCTA a)))
    (fun a t b=>(PairConnection.source_pair A (nativeConfig c)).safe b (Typed.prepare (nativeConfig c) t (KernelNative.nativeCTA a))) work s

private theorem frame (c : Config) (vals : (IO.FP.io c).Inputs) (s t : State Ext)
    (hf : ∀ region off,¬gridWrites (nativeConfig c) (allCTAs (nativeConfig c)) (region,off) → t.mem region off=s.mem region off) :
    (IO.FP.io c).Frame vals s t := by
  rw [←KernelNative.all_native,KernelNative.native_writes] at hf
  intro r i outside
  apply hf
  rintro ⟨a,_,writes⟩
  rcases (writes_cases c a r i).mp writes with ⟨rfl,row,e,active,rfl⟩|⟨rfl,row,e,active,rfl⟩|⟨rfl,row,active,rfl⟩
  · have h:=outside.1 (0 : Fin 3) (⟨_,q_address_bound c a row e active⟩,PUnit.unit) trivial
    exact h.elim (fun hn=>hn rfl) (fun hn=>hn (by change _ = TileShape.linearIndex [IO.outputSize c 0] _; rw [linear_one]))
  · have h:=outside.1 (1 : Fin 3) (⟨_,q_address_bound c a row e active⟩,PUnit.unit) trivial
    exact h.elim (fun hn=>hn rfl) (fun hn=>hn (by change _ = TileShape.linearIndex [IO.outputSize c 1] _; rw [linear_one]))
  · have h:=outside.1 (2 : Fin 3) (⟨_,g_address_bound c a row active⟩,PUnit.unit) trivial
    exact h.elim (fun hn=>hn rfl) (fun hn=>hn (by change _ = TileShape.linearIndex [IO.outputSize c 2] _; rw [linear_one]))

theorem complete (c : Config) (R : Rules) : original c ≡[R] candidate c := by
  apply RoundedKernelPair.of_equivalent R (p:=original c) (q:=candidate c) rfl
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨a,ap,ae⟩:=serial c (Whole.kernel (nativeConfig c)) xs hxs
  obtain ⟨b,bp,be⟩:=serial c (PairConnection.kernel (nativeConfig c)) ys hys
  let M:=adapted r plans
  let W:=storeModel r plans
  let D:=actualDot r plans
  let C:=nativeConfig c
  have al : runs xs r plans=a.map (inv (model r plans) (Whole.kernel C) c) := by
    rw [runs_eq_runsOn,ae]; simp [runsOn,List.map_map,Function.comp_def,inv,C,model]
  have br : runs ys r plans=b.map (inv (model r plans) (PairConnection.kernel C) c) := by
    rw [runs_eq_runsOn,be]; simp [runsOn,List.map_map,Function.comp_def,inv,C,model]
  rw [al,br]
  have cap:=capacity c vals bounds inb
  have aq : (a.map KernelNative.nativeCTA).Perm (allCTAs C) := by
    rw [←KernelNative.all_native]; exact ap.map _
  have bq : (b.map KernelNative.nativeCTA).Perm (allCTAs C) := by
    rw [←KernelNative.all_native]; exact bp.map _
  obtain ⟨fa,ra,qa,ka,ga,fra⟩:=mixed_whole_result M W (round_compatible r plans) D C s (a.map KernelNative.nativeCTA) aq
  obtain ⟨fb,rb,qb,kb,gb,frb⟩:=mixed_whole_result M W (round_compatible r plans) D C s (b.map KernelNative.nativeCTA) bq
  have peer:=same (model r plans) c b s
  refine ⟨safe r plans c a s bounds cap,(peer.2 bounds).mp (safe r plans c b s bounds cap),fa,fb,
    (scheduled r plans c a s).trans ra,peer.1.symm.trans ((scheduled r plans c b s).trans rb),?_,frame c vals s fa fra,frame c vals s fb frb⟩
  intro o j active
  change Fin 3 at o
  fin_cases o
  · change mapCell id (fa.mem "dq" (TileShape.linearIndex [IO.outputSize c 0] j))=mapCell id (fb.mem "dq" (TileShape.linearIndex [IO.outputSize c 0] j))
    simp only [linear_one]
    have bound : j.1.val<c.heads*c.T*c.K:=j.1.isLt
    let p:=Target.qCoordinates c j.1.val bound
    have hv:=qa p.1 p.2.1 p.2.2
    have hw:=qb p.1 p.2.1 p.2.2
    change fa.mem "dq" ((p.1.val*c.T+p.2.1.val)*c.K+p.2.2.val)=_ at hv
    change fb.mem "dq" ((p.1.val*c.T+p.2.1.val)*c.K+p.2.2.val)=_ at hw
    rw [RealIOResults.q_coordinates c j.1.val bound] at hv hw
    rw [hv,hw]
  · change mapCell id (fa.mem "dk" (TileShape.linearIndex [IO.outputSize c 1] j))=mapCell id (fb.mem "dk" (TileShape.linearIndex [IO.outputSize c 1] j))
    simp only [linear_one]
    have bound : j.1.val<c.heads*c.T*c.K:=j.1.isLt
    let p:=Target.qCoordinates c j.1.val bound
    have hv:=ka p.1 p.2.1 p.2.2
    have hw:=kb p.1 p.2.1 p.2.2
    change fa.mem "dk" ((p.1.val*c.T+p.2.1.val)*c.K+p.2.2.val)=_ at hv
    change fb.mem "dk" ((p.1.val*c.T+p.2.1.val)*c.K+p.2.2.val)=_ at hw
    rw [RealIOResults.q_coordinates c j.1.val bound] at hv hw
    rw [hv,hw]
  · change mapCell id (fa.mem "dg" (TileShape.linearIndex [IO.outputSize c 2] j))=mapCell id (fb.mem "dg" (TileShape.linearIndex [IO.outputSize c 2] j))
    simp only [linear_one]
    have bound : j.1.val<c.NK*c.heads*c.T:=j.1.isLt
    let p:=Target.gCoordinates c j.1.val bound
    have hv:=ga p.1 p.2.1 p.2.2
    have hw:=gb p.1 p.2.1 p.2.2
    change fa.mem "dg" ((p.1.val*c.heads+p.2.1.val)*c.T+p.2.2.val)=_ at hv
    change fb.mem "dg" ((p.1.val*c.heads+p.2.1.val)*c.T+p.2.2.val)=_ at hw
    rw [RealIOResults.g_coordinates c j.1.val bound] at hv hw
    rw [hv,hw]
#axiomsClean complete
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
