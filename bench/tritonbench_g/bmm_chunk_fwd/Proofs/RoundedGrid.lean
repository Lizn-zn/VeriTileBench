import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedMainGrid
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedCleanupGrid
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface SourcePointers BmmIO.Native
open scoped VeriTile.Spec
open Classical
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000

private theorem serial_main (p : Parameters) (c : Host.Config) (k : ComputeKernel)
    (xs : List (ComputeKernel×LaunchProgram)) (hs : Serialization [main k p c] xs) :
    ∃ ids : List (PID p c),ids.Perm (FPGrid.allPrograms (parameters p) c) ∧
      xs=ids.map (fun i=>(k,prg p c i)) := by
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hs
  change ps.Perm ((FPGrid.allPrograms (parameters p) c).map (prg p c)) at perm
  have h : (fun x y=>x.Perm (List.map (prg p c) y)) ps (FPGrid.allPrograms (parameters p) c) := perm
  rw [←List.eq_map_comp_perm] at h
  obtain ⟨ids,ei,hp⟩:=h
  refine ⟨ids,hp,?_⟩
  rw [eq,ei,List.map_map]
  rfl

private theorem serial_cleanup (p : Parameters) (xs : List (ComputeKernel×LaunchProgram))
    (hs : Serialization [cleanup p] xs) :
    ∃ ids : List (CPID p),ids.Perm (Finset.univ.toList : List (CPID p)) ∧
      xs=ids.map (fun i=>(cleanKernel p,cleanPrg p i)) := by
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hs
  change ps.Perm ((Finset.univ.toList : List (CPID p)).map (cleanPrg p)) at perm
  have h : (fun x y=>x.Perm (List.map (cleanPrg p) y)) ps (Finset.univ.toList : List (CPID p)) := perm
  rw [←List.eq_map_comp_perm] at h
  obtain ⟨ids,ei,hp⟩:=h
  refine ⟨ids,hp,?_⟩
  rw [eq,ei,List.map_map]
  rfl

private theorem serial_both (p : Parameters) (c : Host.Config) (k : ComputeKernel)
    (xs : List (ComputeKernel×LaunchProgram)) (hs : Serialization [main k p c,cleanup p] xs) :
    ∃ ids : List (PID p c), ∃ cs : List (CPID p),
      ids.Perm (FPGrid.allPrograms (parameters p) c) ∧ cs.Perm (Finset.univ.toList : List (CPID p)) ∧
        xs=ids.map (fun i=>(k,prg p c i)) ++ cs.map (fun i=>(cleanKernel p,cleanPrg p i)) := by
  obtain ⟨ps,tail,hp,ht,eq⟩ := (serialization_cons_iff _ _ _).mp hs
  have first : Serialization [main k p c] (ps.map fun g=>(k,g)) :=
    (serialization_launch _ _).mpr ⟨ps,hp,rfl⟩
  obtain ⟨ids,hi,hei⟩:=serial_main p c k _ first
  obtain ⟨cs,hc,hec⟩:=serial_cleanup p _ ht
  change xs=ps.map (fun g=>(k,g)) ++ tail at eq
  exact ⟨ids,cs,hi,hc,by rw [eq,hei,hec]⟩

private theorem runs_main (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config) (ids : List (PID p c)) :
    runs (ids.map (fun i=>(Kernels.fp32Source (parameters p) c,prg p c i))) r plans =
      ids.map (inv (model r plans) p c) := by
  simp [runs_eq_runsOn,runsOn,List.map_map,Function.comp_def,inv]

private theorem runs_candidate (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config) (ids : List (PID p c)) :
    runs (ids.map (fun i=>(Kernels.indexCommutedKernel (parameters p) c,prg p c i))) r plans =
      ids.map (candidateInv (model r plans) p c) := by
  simp [runs_eq_runsOn,runsOn,List.map_map,Function.comp_def,candidateInv]

private theorem runs_cleanup (r : Rounding) (plans : Plans) (p : Parameters) (ids : List (CPID p)) :
    runs (ids.map (fun i=>(cleanKernel p,cleanPrg p i))) r plans = ids.map (cleanInv (model r plans) p) := by
  simp [runs_eq_runsOn,runsOn,List.map_map,Function.comp_def,cleanInv]

private theorem frame_main (p : Parameters) (c : Host.Config) (vals : (IO.FP.io p c).Inputs)
    (nonempty : p.shape.outputSize≠0) (ids : List (PID p c)) (s t : State Ext)
    (frame : ∀ q o,(∀ pid∈ids,¬writes p c pid q o)→t.mem q o=s.mem q o) :
    (IO.FP.io p c).Frame vals s t := by
  intro q o outside
  apply frame
  intro pid _ hw
  have bound : o < p.shape.outputSize := (writes_bound p c pid q o hw).2
  obtain ⟨hr,i,hi,eq⟩:=hw
  have mask : writeMask p c o:=⟨nonempty,Or.inl ⟨pid,hi.1,i.1,i.2.1,hi.2,eq.symm⟩⟩
  have h:=outside.1 (0:Fin 1) (⟨o,bound⟩,()) mask
  exact h.elim (fun ne=>ne hr) (fun ne=>ne rfl)

private theorem frame_clean (p : Parameters) (c : Host.Config) (vals : (IO.FP.io p c).Inputs)
    (nonempty : p.shape.outputSize≠0) (causal : p.causal=Bool.true) (s mid t : State Ext)
    (hframe : (IO.FP.io p c).Frame vals s mid)
    (clean : ∀ q o,t.mem q o=if q=p.Out ∧ Cleanup.Upper (parameters p) o then .mk .fp32 (.fin 0) else mid.mem q o) :
    (IO.FP.io p c).Frame vals s t := by
  intro q o outside
  have hn : ¬(q=p.Out ∧ Cleanup.Upper (parameters p) o) := by
    rintro ⟨hr,hu⟩
    have h:=outside.1 (0:Fin 1) (⟨o,upper_bound p o hu⟩,()) ⟨nonempty,Or.inr ⟨causal,hu⟩⟩
    exact h.elim (fun ne=>ne hr) (fun ne=>ne rfl)
  rw [clean,if_neg hn]
  exact hframe q o outside

private theorem cells_equal (p : Parameters) (c : Host.Config) (vals : (IO.FP.io p c).Inputs) (a b : State Ext)
    (eq : a.mem=b.mem) : ∀ o j,(IO.FP.io p c).outputMask o vals j →
      outputCell (IO.FP.io p c) vals o j a=outputCell (IO.FP.io p c) vals o j b := by
  intro o j _
  unfold outputCell
  rw [eq]

theorem complete (p : Parameters) (c : Host.Config) (R : Rules) : original p c ≡[R] candidate p c := by
  apply RoundedKernelPair.of_equivalent R (p:=original p c) (q:=candidate p c) rfl
  intro r ok plans vals adm std bounds inb s cells xs hx ys hy
  let M:=model r plans
  have sep:=disjoint_of_cells p c vals s cells
  by_cases empty : p.shape.outputSize=0
  · have ex : xs=[] := (serialization_nil_iff _).mp (by simpa [original,launches,empty] using hx)
    have ey : ys=[] := (serialization_nil_iff _).mp (by simpa [candidate,launches,empty] using hy)
    subst xs
    subst ys
    exact ⟨trivial,trivial,s,s,rfl,rfl,fun _ _ _=>rfl,fun _ _ _=>rfl,fun _ _ _=>rfl⟩
  · cases causal : p.causal
    · have hx' : Serialization [main (Kernels.fp32Source (parameters p) c) p c] xs := by
        simpa [original,launches,empty,causal] using hx
      have hy' : Serialization [main (Kernels.indexCommutedKernel (parameters p) c) p c] ys := by
        simpa [candidate,launches,empty,causal] using hy
      obtain ⟨as,ap,ae⟩:=serial_main p c _ _ hx'
      obtain ⟨bs,bp,be⟩:=serial_main p c _ _ hy'
      rw [ae,be,runs_main,runs_candidate]
      obtain ⟨a,ar,ao,af⟩:=main_run r plans p c empty s sep as
      obtain ⟨b,br,bo,bf⟩:=main_run r plans p c empty s sep bs
      have eq:=main_equal r plans p c s a b as bs (ap.trans bp.symm) ao bo af bf
      have peer:=schedules_same M p c bs s
      exact ⟨map_safe as _ bounds (actual_main_safe r plans p c vals bounds inb empty) s,
        (peer.2 bounds).mp (map_safe bs _ bounds (actual_main_safe r plans p c vals bounds inb empty) s),
        a,b,ar,peer.1.symm.trans br,cells_equal p c vals a b eq,
        frame_main p c vals empty as s a af,frame_main p c vals empty bs s b bf⟩
    · have hx' : Serialization [main (Kernels.fp32Source (parameters p) c) p c,cleanup p] xs := by
        simpa [original,launches,empty,causal] using hx
      have hy' : Serialization [main (Kernels.indexCommutedKernel (parameters p) c) p c,cleanup p] ys := by
        simpa [candidate,launches,empty,causal] using hy
      obtain ⟨as,acs,ap,acp,ae⟩:=serial_both p c _ _ hx'
      obtain ⟨bs,bcs,bp,bcp,be⟩:=serial_both p c _ _ hy'
      rw [ae,be,runs_append,runs_append,runs_main,runs_candidate,runs_cleanup,runs_cleanup]
      simp only [runSchedule_append,scheduleSafe_append]
      obtain ⟨am,amr,amo,amf⟩:=main_run r plans p c empty s sep as
      obtain ⟨bm,bmr,bmo,bmf⟩:=main_run r plans p c empty s sep bs
      obtain ⟨a,ar,ac⟩:=clean_run r plans p acs acp am
      obtain ⟨b,br,bc⟩:=clean_run r plans p bcs bcp bm
      have eqm:=main_equal r plans p c s am bm as bs (ap.trans bp.symm) amo bmo amf bmf
      have eq : a.mem=b.mem := by
        funext q o
        rw [ac,bc,eqm]
      have peer:=schedules_same M p c bs s
      refine ⟨⟨map_safe as _ bounds (actual_main_safe r plans p c vals bounds inb empty) s,
          fun t _=>map_safe acs _ bounds (clean_safe r plans p c vals bounds inb) t⟩,
        ⟨(peer.2 bounds).mp (map_safe bs _ bounds (actual_main_safe r plans p c vals bounds inb empty) s),
          fun t _=>map_safe bcs _ bounds (clean_safe r plans p c vals bounds inb) t⟩,
        a,b,?_,?_,cells_equal p c vals a b eq,
        frame_clean p c vals empty causal s am a (frame_main p c vals empty as s am amf) ac,
        frame_clean p c vals empty causal s bm b (frame_main p c vals empty bs s bm bmf) bc⟩
      · rw [amr];exact ar
      · rw [peer.1.symm,bmr];exact br

#axiomsClean complete
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
