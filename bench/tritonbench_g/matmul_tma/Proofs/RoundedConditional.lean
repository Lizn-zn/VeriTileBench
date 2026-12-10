import bench.tritonbench_g.matmul_tma.Proofs.RoundedMemory
namespace VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPValue Host
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def CastSlots (r : Rounding) : Prop :=
  ∀ x : Ext, r.apply none none .fp16 x = r.apply none (some .fp32) .fp16 x

theorem actual_safe (r : Rounding) (plans : Plans) (p : Parameters) (half cand : Bool)
    (s : State Ext) (bounds : RegionName → Nat)
    (ha : ∀ i : AIndex p, aOffset p i < bounds p.a)
    (hb : ∀ i : BIndex p, bOffset p i < bounds p.b)
    (hc : ∀ i : CIndex p, cOffset p i < bounds p.c) :
    TraceSafe (model r plans) bounds (if cand then sourceDirectOutput p half else source p half) s := by
  cases half <;> cases cand
  all_goals
    simp [TraceSafe,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
      Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
      Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,Safety.safeAlg_unfold,source,sourceDirectOutput,
      matmul_tma_load_storeKernel,matmul_tma_direct_outputKernel,FP.Structural.exec,
      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,store,
      Option.bind,ComputeDType.eraseDType,numeric,bop,Region.cast,BlockPtr.inBounds,
      BlockPtr.address_2d_zero_offsets,TileShape.indexToList,dot_actual,outputValues,
      aValues,bValues,aOffset,bOffset,cOffset,outputDType,ofFloat,toFloat]
  all_goals exact ⟨fun i k => ha (i,k,PUnit.unit),fun k j => hb (k,j,PUnit.unit),fun i j => hc (i,j,PUnit.unit)⟩

/-- Full original IO for both independent serializations at the actual cast
slots. The half-output case needs a cross-precision conversion equality;
FP32 output does not. -/
theorem conditional_pair (h : Shape) (f : Flags) :
    ((original h f).pair (candidate h f)).EquivalentFor
      (fun r => AdmitsTable r ∧ (f.half=Bool.false ∨ CastSlots r)) := by
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let p := params h f
  let a := source p f.half
  let z := sourceDirectOutput p f.half
  let g : LaunchProgram := {pids:=axis0 0}
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=model r plans
  let i:State Ext := (g.on a M).initial s
  have ha (j : AIndex p) : aOffset p j<bounds p.a := hb.2.1 (0:Fin 2) j trivial
  have hbb (j : BIndex p) : bOffset p j<bounds p.b := hb.2.1 (1:Fin 2) j trivial
  have hc (j : CIndex p) : cOffset p j<bounds p.c := hb.2.2.1 (0:Fin 1) j trivial
  obtain ⟨u,ru,mu⟩:=original_memory r plans p f.half i
  obtain ⟨v,rv,mv⟩:=candidate_memory r plans p f.half i
  have valueEq : outputValues M (dot r plans) p f.half i=candidateValues r plans p f.half i := by
    rcases ok.2 with fp32 | slot
    · rw [fp32]; rfl
    · funext j
      simp only [outputValues,outputValue,candidateValues,candidateValue,M]
      cases f.half
      · rfl
      · change r.apply none none .fp16 (r.apply none none .fp16 _) =
          r.apply none none .fp16 (r.apply none (some .fp32) .fp16 _)
        exact congrArg (r.apply none none .fp16) (slot _)
  have eq : u.mem=v.mem := by rw [mu,mv,valueEq]
  have frame : (IO.FP.io h f).Frame vals s u := by
    intro rg off outside
    rw [mu]
    apply State.scatter_frame
    by_cases hr : rg=p.c
    · right; intro j _
      exact (outside.1 (0:Fin 1) j trivial).resolve_left (fun no=>no hr)
    · exact Or.inl hr
  refine ⟨⟨actual_safe r plans p f.half Bool.false i bounds ha hbb hc,fun _ _=>trivial⟩,
    ⟨actual_safe r plans p f.half Bool.true i bounds ha hbb hc,fun _ _=>trivial⟩,u,v,?_,?_,?_,frame,?_⟩
  · change (FP.Structural.exec M a i).bind some=some u
    rw [ru];rfl
  · change (FP.Structural.exec M z i).bind some=some v
    rw [rv];rfl
  · intro o j active
    change mapCell id (u.mem _ _) = mapCell id (v.mem _ _)
    rw [eq]
  · intro rg off outside;rw [←eq];exact frame rg off outside

theorem fp32_equivalence (R : Rules) (h : Shape) (f : Flags) (fp32 : f.half=Bool.false) :
    original h f ≡[R] candidate h f := by
  apply RoundedKernelPair.of_equivalent R (p:=original h f) (q:=candidate h f) rfl
  intro r ok
  exact conditional_pair h f r ⟨ok,Or.inl fp32⟩

#axiomsClean actual_safe
#axiomsClean conditional_pair
#axiomsClean fp32_equivalence
end
end VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP
