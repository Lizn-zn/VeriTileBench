import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedProgram
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.NativeGeometry
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface SourcePointers BmmIO.Native
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000

def ReadStable (p : Parameters) (c : Host.Config) (initial current : State Ext) : Prop :=
  (∀ o,readMask p c 0 o → current.mem p.A o=initial.mem p.A o) ∧
  (∀ o,readMask p c 1 o → current.mem p.B o=initial.mem p.B o) ∧
  (∀ o,readMask p c 2 o → current.mem (Region.cast p.Seq) o=initial.mem (Region.cast p.Seq) o)

theorem readStable_refl (p : Parameters) (c : Host.Config) (s : State Ext) :
    ReadStable p c s s := ⟨fun _ _=>rfl,fun _ _=>rfl,fun _ _=>rfl⟩

private theorem aTile_eq (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (nonempty : p.shape.outputSize≠0) (pid : Host.PID (parameters p) c)
    (active : NativeReference.activeBlock (parameters p) c (coordinates p c pid)=Bool.true)
    (s t : State Ext) (same : ReadStable p c s t) (q : Fin (Host.cdiv p.shape.K c.K)) :
    aTile r plans (parameters p) c (coordinates p c pid) (capture (parameters p) t.mem) q.val =
      aTile r plans (parameters p) c (coordinates p c pid) (capture (parameters p) s.mem) q.val := by
  funext i
  unfold aTile
  by_cases m : SourceAccess.aMask (parameters p) c (coordinates p c pid) q.val i.1 i.2.1 = Bool.true
  · simp only [m,if_true,capture]
    have h:=same.1 _ ⟨nonempty,pid,active,q,i.1,i.2.1,m,rfl⟩
    exact congrArg (fun cell => (model r plans).cast (some .fp32) .real .real ((model r plans).fp32Load (cell.read .real))) h
  · simp [m]

private theorem bTile_eq (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (nonempty : p.shape.outputSize≠0) (pid : Host.PID (parameters p) c)
    (active : NativeReference.activeBlock (parameters p) c (coordinates p c pid)=Bool.true)
    (s t : State Ext) (same : ReadStable p c s t) (q : Fin (Host.cdiv p.shape.K c.K)) :
    bTile r plans (parameters p) c (coordinates p c pid) (capture (parameters p) t.mem) q.val =
      bTile r plans (parameters p) c (coordinates p c pid) (capture (parameters p) s.mem) q.val := by
  funext i
  unfold bTile
  by_cases m : SourceAccess.bMask (parameters p) c (coordinates p c pid) q.val i.1 i.2.1 = Bool.true
  · simp only [m,if_true,capture]
    have h:=same.2.1 _ ⟨nonempty,pid,active,q,i.1,i.2.1,m,rfl⟩
    exact congrArg (fun cell => (model r plans).cast (some .fp32) .real .real ((model r plans).fp32Load (cell.read .real))) h
  · simp [m]

private theorem accumulator_eq (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (nonempty : p.shape.outputSize≠0) (pid : Host.PID (parameters p) c)
    (active : NativeReference.activeBlock (parameters p) c (coordinates p c pid)=Bool.true)
    (s t : State Ext) (same : ReadStable p c s t) (q : Nat) (hq : q ≤ Host.cdiv p.shape.K c.K) :
    accumulator r plans (parameters p) c (coordinates p c pid) (capture (parameters p) t.mem) q =
      accumulator r plans (parameters p) c (coordinates p c pid) (capture (parameters p) s.mem) q := by
  induction q with
  | zero=>rfl
  | succ q ih=>
    funext i
    have lt : q < Host.cdiv p.shape.K c.K := by omega
    have ea:=aTile_eq r plans p c nonempty pid active s t same ⟨q,lt⟩
    have eb:=bTile_eq r plans p c nonempty pid active s t same ⟨q,lt⟩
    have ee:=congrFun (ih (by omega)) i
    simp only [accumulator,ee,ea,eb]

theorem output_stable (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (nonempty : p.shape.outputSize≠0) (pid : Host.PID (parameters p) c)
    (active : NativeReference.activeBlock (parameters p) c (coordinates p c pid)=Bool.true)
    (s t : State Ext) (same : ReadStable p c s t) (i : TileIndex [c.M,c.N]) :
    output r plans (parameters p) c (coordinates p c pid) (capture (parameters p) t.mem) i =
      output r plans (parameters p) c (coordinates p c pid) (capture (parameters p) s.mem) i := by
  have ea:=congrFun (accumulator_eq r plans p c nonempty pid active s t same (Host.cdiv p.shape.K c.K) (Nat.le_refl _)) i
  have shapeK : (parameters p).shape.K = p.shape.K := rfl
  have eseq : p.hasSeq=Bool.true →
      sequence (parameters p) (coordinates p c pid) (capture (parameters p) t.mem)
        (row c (coordinates p c pid) i.1) (-1) =
      sequence (parameters p) (coordinates p c pid) (capture (parameters p) s.mem)
        (row c (coordinates p c pid) i.1) (-1) ∧
      sequence (parameters p) (coordinates p c pid) (capture (parameters p) t.mem)
        (col c (coordinates p c pid) i.2.1) (-2) =
      sequence (parameters p) (coordinates p c pid) (capture (parameters p) s.mem)
        (col c (coordinates p c pid) i.2.1) (-2) := by
    intro seq
    constructor
    · unfold sequence
      split
      · rename_i h
        have e:=same.2.2 _ ⟨nonempty,seq,pid,active,Or.inl ⟨i.1,h,rfl⟩⟩
        exact congrArg (Cell.read .int) e
      · rfl
    · unfold sequence
      split
      · rename_i h
        have e:=same.2.2 _ ⟨nonempty,seq,pid,active,Or.inr ⟨i.2.1,h,rfl⟩⟩
        exact congrArg (Cell.read .int) e
      · rfl
  cases seq : p.hasSeq
  · have seq' : (parameters p).hasSeq=Bool.false:=seq
    simp only [output,seq',shapeK,Bool.false_eq_true,↓reduceIte]
    rw [ea]
  · obtain ⟨er,ec⟩:=eseq seq
    have seq' : (parameters p).hasSeq=Bool.true:=seq
    simp only [output,seq',shapeK,↓reduceIte]
    rw [er,ec,ea]

#axiomsClean output_stable
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
