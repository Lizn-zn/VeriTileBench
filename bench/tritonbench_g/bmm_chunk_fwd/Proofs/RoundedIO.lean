import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedMainPost
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedSafety
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface SourcePointers BmmIO BmmIO.Native
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000

private def cellTag : Cell Ext → TileDType | .mk d _ => d
def DisjointReads (p : Parameters) (c : Host.Config) : Prop :=
  ∀ off, off < p.shape.outputSize →
    (p.A=p.Out → ¬readMask p c 0 off) ∧
    (p.B=p.Out → ¬readMask p c 1 off) ∧
    (Region.cast p.Seq=p.Out → ¬readMask p c 2 off)

theorem a_read_bound (p : Parameters) (c : Host.Config) (off : Nat) (h : readMask p c 0 off) :
    off < dataExtent p := by
  obtain ⟨_,pid,active,q,i,e,hm,rfl⟩:=h
  exact a_address_bound p c pid q i e hm

theorem b_read_bound (p : Parameters) (c : Host.Config) (off : Nat) (h : readMask p c 1 off) :
    off < dataExtent p := by
  obtain ⟨_,pid,active,q,e,j,hm,rfl⟩:=h
  exact b_address_bound p c pid q e j hm

theorem seq_read_bound (p : Parameters) (c : Host.Config) (off : Nat) (h : readMask p c 2 off) :
    off < seqExtent p := by
  obtain ⟨_,_,pid,active,h⟩:=h
  rcases h with ⟨i,hi,rfl⟩|⟨j,hj,rfl⟩
  · exact sequence_address_bound p c pid _ hi
  · exact sequence_address_bound p c pid _ hj

/-- The public exact initial output cell tags rule out aliasing an *active*
input cell, even when the raw region names are equal. No extra region
separation assumption is inserted into the public theorem. -/
theorem disjoint_of_cells (p : Parameters) (c : Host.Config) (vals : (IO.FP.io p c).Inputs)
    (s : State Ext) (hc : (IO.FP.io p c).InputCells vals s) : DisjointReads p c := by
  intro off ho
  have out := hc (3:Fin 4) (⟨off,ho⟩,()) trivial
  have outTag : cellTag (s.mem p.Out off) = .fp32 := congrArg cellTag out
  refine ⟨?_,?_,?_⟩
  · intro eq rm
    have read := hc (0:Fin 4) (⟨off,a_read_bound p c off rm⟩,()) rm
    have tag : cellTag (s.mem p.A off) = .real := congrArg cellTag read
    rw [eq,outTag] at tag
    contradiction
  · intro eq rm
    have read := hc (1:Fin 4) (⟨off,b_read_bound p c off rm⟩,()) rm
    have tag : cellTag (s.mem p.B off) = .real := congrArg cellTag read
    rw [eq,outTag] at tag
    contradiction
  · intro eq rm
    have read := hc (2:Fin 4) (⟨off,seq_read_bound p c off rm⟩,()) rm
    have tag : cellTag (s.mem (Region.cast p.Seq) off) = .int := congrArg cellTag read
    rw [eq,outTag] at tag
    contradiction

theorem preserve_reads (p : Parameters) (c : Host.Config) (sep : DisjointReads p c)
    (pid : PID p c) (s t initial : State Ext) (hs : ReadStable p c initial s)
    (frame : ∀ r o,¬writes p c pid r o→t.mem r o=s.mem r o) : ReadStable p c initial t := by
  refine ⟨?_,?_,?_⟩
  · intro o rm
    apply Eq.trans (frame _ _ ?_) (hs.1 o rm)
    intro hw
    have h:=writes_bound p c pid _ _ hw
    exact (sep o h.2).1 h.1 rm
  · intro o rm
    apply Eq.trans (frame _ _ ?_) (hs.2.1 o rm)
    intro hw
    have h:=writes_bound p c pid _ _ hw
    exact (sep o h.2).2.1 h.1 rm
  · intro o rm
    apply Eq.trans (frame _ _ ?_) (hs.2.2 o rm)
    intro hw
    have h:=writes_bound p c pid _ _ hw
    exact (sep o h.2).2.2 h.1 rm

theorem bounds_from_io (p : Parameters) (c : Host.Config) (vals : (IO.FP.io p c).Inputs)
    (bounds : RegionName→Nat) (hb : (IO.FP.io p c).InBounds bounds vals)
    (nonempty : p.shape.outputSize≠0) (pid : PID p c)
    (active : NativeReference.activeBlock (parameters p) c (coordinates p c pid)=Bool.true) :
    BmmIO.Native.SourceSafety.Bounds (parameters p) c (coordinates p c pid) bounds := by
  constructor
  · intro q hq i e m
    let off:=aOffset (parameters p) c (coordinates p c pid) q i e
    have rm : readMask p c 0 off:=⟨nonempty,pid,active,⟨q,hq⟩,i,e,m,rfl⟩
    exact hb.2.1 (0:Fin 4) (⟨off,a_read_bound p c off rm⟩,()) rm
  · intro q hq e j m
    let off:=bOffset (parameters p) c (coordinates p c pid) q e j
    have rm : readMask p c 1 off:=⟨nonempty,pid,active,⟨q,hq⟩,e,j,m,rfl⟩
    exact hb.2.1 (1:Fin 4) (⟨off,b_read_bound p c off rm⟩,()) rm
  · intro seq i hi
    let off:=seqOffset (parameters p) (coordinates p c pid) (row c (coordinates p c pid) i)
    have rm : readMask p c 2 off:=⟨nonempty,seq,pid,active,Or.inl ⟨i,hi,rfl⟩⟩
    exact hb.2.1 (2:Fin 4) (⟨off,seq_read_bound p c off rm⟩,()) rm
  · intro seq j hj
    let off:=seqOffset (parameters p) (coordinates p c pid) (col c (coordinates p c pid) j)
    have rm : readMask p c 2 off:=⟨nonempty,seq,pid,active,Or.inr ⟨j,hj,rfl⟩⟩
    exact hb.2.1 (2:Fin 4) (⟨off,seq_read_bound p c off rm⟩,()) rm
  · intro i j m
    let off:=outOffset (parameters p) c (coordinates p c pid) i j
    exact hb.2.1 (3:Fin 4) (⟨off,output_address_bound p c pid active i j m⟩,()) trivial

theorem actual_main_safe (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (vals : (IO.FP.io p c).Inputs) (bounds : RegionName→Nat) (hb : (IO.FP.io p c).InBounds bounds vals)
    (nonempty : p.shape.outputSize≠0) (pid : PID p c) (s : State Ext) :
    (inv (model r plans) p c pid).Safe bounds s := by
  change TraceSafe (model r plans) bounds (Kernels.fp32Source (parameters p) c) ((inv (model r plans) p c pid).initial s)
  rw [Kernels.fp32Source_eq _ _ rfl rfl]
  exact actual_program_safe r plans (parameters p) c bounds _ (bounds_from_io p c vals bounds hb nonempty pid) rfl rfl

#axiomsClean disjoint_of_cells
#axiomsClean preserve_reads
#axiomsClean bounds_from_io
#axiomsClean actual_main_safe
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
