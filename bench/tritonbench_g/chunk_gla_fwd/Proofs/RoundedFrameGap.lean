import bench.tritonbench_g.chunk_gla_fwd.FPEquiv
import bench.tritonbench_g.chunk_gla_fwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ChunkGlaFwd
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 30000

def large : Host.Dimensions := ⟨1,1,1,257,1,16,by decide,⟨0,by decide⟩⟩
private def vals : (IO.FP.io .producer large).Inputs := fun i => match i with
  | ⟨0,_⟩=>fun _=>Ext.fin 1
  | ⟨1,_⟩=>fun _=>Ext.fin 0
  | ⟨2,_⟩=>fun _=>Ext.fin 0
  | ⟨3,_⟩=>fun _=>Ext.fin 0
  | ⟨4,_⟩=>fun _=>Ext.fin 0
private def bounds (r : RegionName) : Nat := if r∈(IO.FP.io .producer large).buffers then 1024 else 0
private def initial : State Ext where
  mem := fun r _=>.mk .fp32 (if r="q" then .fin 1 else .fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem legal_large : AdmitsTable nearestExactSingle ∧ IO.FP.admissible .producer large vals ∧
    StandardInputs (IO.FP.io .producer large) vals ∧ (IO.FP.io .producer large).InBounds bounds vals ∧
    (IO.FP.io .producer large).InputCells vals initial ∧ 0<scratchCells large ∧
    (initial.mem "q" 0).read .real≠Ext.fin 1 := by
  refine ⟨nearestExactSingle_admitsTable,⟨fun _=>rfl,fun _=>rfl⟩,?_,?_,?_,by decide,?_⟩
  · intro i j _
    change Fin 5 at i;fin_cases i
    · exact ⟨1,rfl,by norm_num [standardBound]⟩
    all_goals exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active
      change Fin 5 at i;fin_cases i
      all_goals have h := j.1.isLt
      all_goals simp [IO.FP.io,flat,TileShape.linearIndex,TileShape.product,bounds]
      all_goals change TileShape.linearIndex [_] j<1024
      all_goals simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
      all_goals norm_num [large,Host.Dimensions.heads,Host.attentionSize,scratchCells,Host.scratchSize,Host.Dimensions.NK,Geometry.ceilDiv] at h
      all_goals omega
    · intro i j active;change Fin 1 at i;fin_cases i
      have h:=j.1.isLt
      simp [IO.FP.io,flat,TileShape.linearIndex,TileShape.product,bounds]
      change TileShape.linearIndex [_] j<1024
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
      norm_num [large,Host.attentionSize,Host.Dimensions.heads] at h
      omega
    · intro i;exact i.elim0
  · intro i j active;change Fin 5 at i;fin_cases i <;> rfl
  · change (Ext.fin 0)≠Ext.fin 1
    norm_num

theorem producer_frame_scratch (c : Host.Dimensions) (xs : (IO.FP.io .producer c).Inputs) (s t : State Ext)
    (frame : (IO.FP.io .producer c).Frame xs s t) (off : Nat) : t.mem "scratch" off=s.mem "scratch" off := by
  apply frame
  constructor
  · intro o j active
    have h : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    exact Or.inl (by change ("scratch":RegionName)≠"attention";decide)
  · intro k;exact k.elim0

/-- The nonempty public large-K pipeline really launches the split stage. -/
theorem large_split_second : (launches .producer large 1 none)[1]? =
    some (gridLaunch (splitKernel large 1 none) (SplitGeometry.grid large.split)) := rfl

/-- The previous physical-memory proof imports Q through the `.real` view,
whereas the public exact-cell binding above is `.fp32`. -/
theorem legacy_import_q (v : Ext) (off : Nat) :
    (FPStorage.importMemory (fun _ _=>v) "q" off).read .real=v := FPStorage.import_real _ _ _ (by decide)

#axiomsClean legal_large
#axiomsClean producer_frame_scratch
#axiomsClean large_split_second
#axiomsClean legacy_import_q
end
end VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP
