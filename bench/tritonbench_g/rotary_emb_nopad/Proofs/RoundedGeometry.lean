import bench.tritonbench_g.rotary_emb_nopad.Proofs.RoundedCachedMemory
import bench.tritonbench_g.rotary_emb_nopad.Proofs.RoundedUncachedMemory
import bench.tritonbench_g.rotary_emb_nopad.Proofs.RoundedSafety
import bench.tritonbench_g.rotary_emb_nopad.Proofs.UncachedInterface
import bench.tritonbench_g.rotary_emb_nopad.Proofs.CachedInterface
namespace VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
open VeriTile Triton FP.Structural KernelInterface RotationIO
open VeriTile.Bench.TritonBenchG.RotaryEmbNopad
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]
theorem actual_u_safe (rest : Algebra α) (ops : Ops α) (g : Geometry) (p q : Nat)
    (v : ChannelValues α (uInputs g)) (bounds : RegionName → Nat)
    (hb : (uncachedIO rest ops g p q).InBounds bounds v) (s : State α) :
    TraceSafe rest bounds (Kernels.rotary_embedding_kernel (Typed.uLayout g.request)) ((uInvocation rest ops g p q).initial s) := by
  let t := (uInvocation rest ops g p q).initial s
  have hp : t.pids 0=p := u_pid0 rest ops g p q s
  have hq : t.pids 1=q := u_pid1 rest ops g p q s
  apply uncached_safe rest (Typed.uLayout g.request) t bounds
  · intro sine i ht hd
    have live : uCoeffMask g q i := by
      simpa [uCoeffMask,uToken,Typed.uToken,Typed.uLayout,Typed.half_width,hq,Geometry.request] using And.intro ht hd
    rw [u_coefficient g q t hq]
    cases sine
    · exact hb.2.1 (4 : Fin 6) i live
    · exact hb.2.1 (5 : Fin 6) i live
  · intro odd i active
    have live : uMask g p q Bool.false i := (u_live g p q t hp hq Bool.false i).mp ⟨active,by simp⟩
    rw [u_offset g p q t hp hq]
    cases odd
    · exact hb.2.1 (0 : Fin 6) i live
    · exact hb.2.1 (1 : Fin 6) i live
  · intro leader odd i active
    have live : uMask g p q Bool.true i := (u_live g p q t hp hq Bool.true i).mp ⟨active,fun _ => leader⟩
    rw [u_offset g p q t hp hq]
    cases odd
    · exact hb.2.1 (2 : Fin 6) i live
    · exact hb.2.1 (3 : Fin 6) i live


theorem actual_c_safe (rest : Algebra α) (ops : Ops α) (g : Geometry) (p q : Nat)
    (token : q<g.tokens) (v : ChannelValues α (cInputs g)) (bounds : RegionName → Nat)
    (hb : (cachedIO rest ops g p q).InBounds bounds v) (s : State α)
    (h : (cachedIO rest ops g p q).InputBinding v s) :
    TraceSafe rest bounds (Kernels.fused_rotary_embedding_kernel_v2Kernel (Typed.cLayout g.request)) ((cInvocation rest ops g p q).initial s) := by
  let t := (cInvocation rest ops g p q).initial s
  have hp : t.pids 0=p := c_pid0 rest ops g p q s
  have hq : t.pids 1=q := c_pid1 rest ops g p q s
  apply cached_safe rest (Typed.cLayout g.request) t bounds
  · simpa [hq,Typed.cLayout,Geometry.request] using token
  · intro head
    have head' : p<g.qHeads := by simpa [hp,Typed.cLayout,Geometry.request] using head
    simpa [hq] using hb.2.1 (6 : Fin 8) PUnit.unit head'
  · intro head
    have head' : p<g.qHeads := by simpa [hp,Typed.cLayout,Geometry.request] using head
    have md := c_metadata rest ops g p q v s h head'
    rw [md.1]
    simpa [Typed.cLayout,Geometry.request,hq,tableOffset] using hb.2.1 (7 : Fin 8) PUnit.unit head'
  · intro head sine i hd
    have live : cCoeffMask g p i := by
      simpa [cCoeffMask,Typed.cLayout,Typed.half_width,hp,Geometry.request] using And.intro head hd
    rw [c_coefficient g q t hq]
    cases sine
    · exact hb.2.1 (4 : Fin 8) i live
    · exact hb.2.1 (5 : Fin 8) i live
  · intro head key odd i active
    have head' : p<g.qHeads := by simpa [hp,Typed.cLayout,Geometry.request] using head
    have live : cMask g p key i := (c_active g p t hp key i).mp ⟨head',active⟩
    rw [c_input_offset g p q t hp hq]
    cases key <;> cases odd
    all_goals first
      | exact hb.2.1 (0 : Fin 8) i live
      | exact hb.2.1 (1 : Fin 8) i live
      | exact hb.2.1 (2 : Fin 8) i live
      | exact hb.2.1 (3 : Fin 8) i live
  · intro head key odd i active
    have head' : p<g.qHeads := by simpa [hp,Typed.cLayout,Geometry.request] using head
    have live : cMask g p key i := (c_active g p t hp key i).mp ⟨head',active⟩
    have md := c_metadata rest ops g p q v s h head'
    rw [c_output_offset g p q t hp hq v md.1 md.2]
    cases key <;> cases odd
    all_goals first
      | exact hb.2.2.1 (0 : Fin 4) i live
      | exact hb.2.2.1 (1 : Fin 4) i live
      | exact hb.2.2.1 (2 : Fin 4) i live
      | exact hb.2.2.1 (3 : Fin 4) i live


theorem actual_u_frame (rest : Algebra α) (ops : Ops α) (g : Geometry) (p q : Nat)
    (v : ChannelValues α (uInputs g)) (s : State α) :
    (uncachedIO rest ops g p q).Frame v s
      (uReference rest (Typed.uLayout g.request) ((uInvocation rest ops g p q).initial s)) := by
  let t := (uInvocation rest ops g p q).initial s
  have hp : t.pids 0=p := u_pid0 rest ops g p q s
  have hq : t.pids 1=q := u_pid1 rest ops g p q s
  intro r o outside
  have away (key : Bool) (leader : key=Bool.true → p%g.request.groups=0) :
      Pair.Outside (Typed.uRegion (Typed.uLayout g.request) key)
        (Typed.uActive (Typed.uLayout g.request) t key) (Typed.uOffset (Typed.uLayout g.request) t key) r o := by
    by_cases hr : r=Typed.uRegion (Typed.uLayout g.request) key
    · right
      intro odd i active
      have live : uMask g p q key i := (u_live g p q t hp hq key i).mp
        ⟨active,by simpa [hp] using leader⟩
      rw [u_offset g p q t hp hq]
      cases key <;> cases odd
      all_goals first
        | simpa [uncachedIO,uMemory,uOutputs,uInputs,hr,Typed.uRegion,Typed.uLayout] using outside.1 (0 : Fin 4) i live
        | simpa [uncachedIO,uMemory,uOutputs,uInputs,hr,Typed.uRegion,Typed.uLayout] using outside.1 (1 : Fin 4) i live
        | simpa [uncachedIO,uMemory,uOutputs,uInputs,hr,Typed.uRegion,Typed.uLayout] using outside.1 (2 : Fin 4) i live
        | simpa [uncachedIO,uMemory,uOutputs,uInputs,hr,Typed.uRegion,Typed.uLayout] using outside.1 (3 : Fin 4) i live
    · exact Or.inl hr
  change (uReference rest (Typed.uLayout g.request) t).mem r o=s.mem r o
  unfold uReference
  by_cases lead : t.pids 0%g.request.groups=0
  · have lead' : t.pids 0%(Typed.uLayout g.request).KV_GROUP_NUM=0 := lead
    simp only [lead',if_true]
    unfold uBranch
    rw [Pair.frame _ _ _ _ _ _ _ (away Bool.true (by simpa [hp] using lead)),
      Pair.frame _ _ _ _ _ _ _ (away Bool.false (by simp))]
    exact Invocation.initial_mem _ _ |> fun hmem => congrFun (congrFun hmem r) o
  · have lead' : ¬t.pids 0%(Typed.uLayout g.request).KV_GROUP_NUM=0 := lead
    simp only [lead',if_false]
    unfold uBranch
    rw [Pair.frame _ _ _ _ _ _ _ (away Bool.false (by simp))]
    exact Invocation.initial_mem _ _ |> fun hmem => congrFun (congrFun hmem r) o


theorem actual_c_frame (rest : Algebra α) (ops : Ops α) (g : Geometry) (p q : Nat)
    (v : ChannelValues α (cInputs g)) (s : State α)
    (h : (cachedIO rest ops g p q).InputBinding v s) :
    (cachedIO rest ops g p q).Frame v s
      (cReference rest (Typed.cLayout g.request) ((cInvocation rest ops g p q).initial s)) := by
  let t := (cInvocation rest ops g p q).initial s
  have hp : t.pids 0=p := c_pid0 rest ops g p q s
  have hq : t.pids 1=q := c_pid1 rest ops g p q s
  intro r o outside
  by_cases head : p<g.qHeads
  · have md := c_metadata rest ops g p q v s h head
    have away (key : Bool) :
        Pair.Outside (Typed.cRegion (Typed.cLayout g.request) key)
          (Typed.cActive (Typed.cLayout g.request) t key) (Typed.cOffset (Typed.cLayout g.request) t key) r o := by
      by_cases hr : r=Typed.cRegion (Typed.cLayout g.request) key
      · right
        intro odd i active
        have live : cMask g p key i := (c_active g p t hp key i).mp ⟨head,active⟩
        rw [c_output_offset g p q t hp hq v md.1 md.2]
        cases key <;> cases odd
        all_goals first
          | simpa [cachedIO,cMemory,cOutputs,hr,Typed.cRegion,Typed.cLayout] using outside.1 (0 : Fin 4) i live
          | simpa [cachedIO,cMemory,cOutputs,hr,Typed.cRegion,Typed.cLayout] using outside.1 (1 : Fin 4) i live
          | simpa [cachedIO,cMemory,cOutputs,hr,Typed.cRegion,Typed.cLayout] using outside.1 (2 : Fin 4) i live
          | simpa [cachedIO,cMemory,cOutputs,hr,Typed.cRegion,Typed.cLayout] using outside.1 (3 : Fin 4) i live
      · exact Or.inl hr
    change (cReference rest (Typed.cLayout g.request) t).mem r o=s.mem r o
    have ht : t.pids 0<(Typed.cLayout g.request).Q_HEAD_NUM := by simpa [hp,Typed.cLayout,Geometry.request] using head
    unfold cReference
    rw [if_pos ht]
    unfold cBranch
    rw [Pair.frame _ _ _ _ _ _ _ (away Bool.false),Pair.frame _ _ _ _ _ _ _ (away Bool.true)]
    exact Invocation.initial_mem _ _ |> fun hmem => congrFun (congrFun hmem r) o
  · change (cReference rest (Typed.cLayout g.request) t).mem r o=s.mem r o
    have ht : ¬t.pids 0<(Typed.cLayout g.request).Q_HEAD_NUM := by simpa [hp,Typed.cLayout,Geometry.request] using head
    simp only [cReference,ht,↓reduceIte]
    exact Invocation.initial_mem _ _ |> fun hmem => congrFun (congrFun hmem r) o


#axiomsClean actual_u_safe
#axiomsClean actual_c_safe
#axiomsClean actual_u_frame
#axiomsClean actual_c_frame
end
end VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
