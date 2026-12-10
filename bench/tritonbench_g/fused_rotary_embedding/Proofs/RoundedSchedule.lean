import bench.tritonbench_g.fused_rotary_embedding.Proofs.RoundedLocal
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Actual
open VeriTile.Triton FP.Structural FusedRotaryEmbedding
open Source
open VeriTile.Bench.RoundedExt
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
variable {α : Type} [Inhabited α]

theorem write_member (c : Config) (hc : c.Valid) (ops : Ops α) (pid : Program)
    (hp : pid∈programs c.shape) (m : Memory α) (x : Stores.Write α) :
    x∈programWrites c ops pid m ↔
      ∃ w∈programWork c.shape pid, ∃ odd,
        x=((w.kind.output,c.output w odd),component (pairValues c.shape (fun _=>ops) w m) odd) := by
  have rot (key : Bool) (guard : key=Bool.false ∨ pid.1%c.shape.groups=0) :
      rotationWrites c ops pid key Bool.false m ++ rotationWrites c ops pid key Bool.true m =
        vectorWrites c (fun _=>ops) (branchWork c.shape pid (if key then .k else .q)) m := by
    rw [branchWork_explicit c.shape hc.shape pid hp]
    cases key <;> simp_all [rotationWrites,vectorWrites,work,programHead,List.map_map,Function.comp_def]
  have q := rot Bool.false (Or.inl rfl)
  simp only [Bool.false_eq_true,if_false] at q
  have v := fullVWrites_eq c hc (fun _=>ops) pid hp m
  by_cases leader : pid.1%c.shape.groups=0
  · have k := rot Bool.true (Or.inr leader)
    simp only [if_true] at k
    have v' : vWrites c pid m=vectorWrites c (fun _=>ops) (branchWork c.shape pid .v) m := by
      simpa [fullVWrites,leader,masked_range _ _ (full_covered c.shape),vWrites] using v
    simp only [programWrites,leader,if_true,q,k,v',List.mem_append,vectorWrites_mem,programWork]
    aesop
  · have k : branchWork c.shape pid .k=[] := by simp [branchWork_explicit c.shape hc.shape pid hp,leader]
    have vnil : branchWork c.shape pid .v=[] := by simp [branchWork_explicit c.shape hc.shape pid hp,leader]
    simp only [programWrites,leader,if_false,q,List.append_nil,programWork,k,vnil,vectorWrites_mem]

theorem work_active (c : Config) (pid : Program) (hp : pid∈programs c.shape)
    (w : Work) (hw : w∈programWork c.shape pid) : c.shape.Active w := by
  apply schedule_active
  rw [schedule_flat]
  exact List.mem_flatMap.mpr ⟨pid,hp,hw⟩

def writes (c : Config) (w : Work) (r : RegionName) (o : Nat) : Prop :=
  r=region w.kind.output ∧ (o=c.output w Bool.false ∨ o=c.output w Bool.true)

def after (M : Algebra α) (c : Config) (pid : Program) (m : Mem α) : Mem α :=
  rawCommit (programWrites c (ops M) pid (view M m)) m

theorem after_frame (M : Algebra α) (c : Config) (hc : c.Valid) (pid : Program)
    (hp : pid∈programs c.shape) (m : Mem α) (r : RegionName) (o : Nat)
    (outside : ∀ w∈programWork c.shape pid, ¬writes c w r o) :
    after M c pid m r o=m r o := by
  apply rawCommit_frame
  intro x hx hit
  obtain ⟨w,hw,odd,rfl⟩ := (write_member c hc (ops M) pid hp (view M m) x).mp hx
  exact outside w hw ⟨hit.1,by cases odd <;> simp_all⟩

theorem after_readback (M : Algebra α) (c : Config) (hc : c.Valid) (pid : Program)
    (hp : pid∈programs c.shape) (m : Mem α) (w : Work) (hw : w∈programWork c.shape pid) (odd : Bool) :
    after M c pid m (region w.kind.output) (c.output w odd)=
      .mk .real (component (pairValues c.shape (fun _=>ops M) w (view M m)) odd) := by
  let ws := programWrites c (ops M) pid (view M m)
  let value := component (pairValues c.shape (fun _=>ops M) w (view M m)) odd
  let x : Stores.Write α := ((w.kind.output,c.output w odd),value)
  have hx : x∈ws := (write_member c hc (ops M) pid hp (view M m) x).mpr ⟨w,hw,odd,rfl⟩
  have good : Stores.Coherent ws := by
    intro a ha b hb eq
    rcases (write_member c hc (ops M) pid hp (view M m) a).mp ha with ⟨u,hu,ou,rfl⟩
    rcases (write_member c hc (ops M) pid hp (view M m) b).mp hb with ⟨v,hv,ov,rfl⟩
    have e := Prod.mk.inj eq
    obtain ⟨rfl,rfl⟩ := output_injective c hc u v ou ov (work_active c pid hp u hu)
      (work_active c pid hp v hv) e.1 e.2
    rfl
  have h := Stores.readback ws (rawValues m) good x hx
  have proj := rawCommit_values ws
    (programWrites_outputs c (ops M) pid (view M m)) m
  have obs := congrFun (congrFun proj w.kind.output) (c.output w odd)
  change (after M c pid m (region w.kind.output) (c.output w odd)).read .real =
    Stores.commit ws (rawValues m) w.kind.output (c.output w odd) at obs
  have read : (after M c pid m (region w.kind.output) (c.output w odd)).read .real=value := obs.trans h
  obtain ⟨a,ha⟩ := rawCommit_written ws m (region w.kind.output) (c.output w odd) ⟨x,hx,rfl,rfl⟩
  change after M c pid m (region w.kind.output) (c.output w odd)=.mk .real a at ha
  rw [ha,Cell.read_same] at read
  rw [ha,read]

def program (c : Config) (pid : Program) : LaunchProgram :=
  {clearRegisters:=Bool.true
   pids:=fun ax=>if ax=0 then pid.1 else if ax=1 then pid.2 else 0
   numPids:=some fun _=>1}

def job (M : Algebra Ext) (c : Config) (pid : Program) : Invocation Ext :=
  (program c pid).on (decoding_fused_rotary_embedding_kernel (parameters c.shape)) M

theorem program_data (M : Algebra Ext) (c : Config) (hc : c.Valid) (pid : Program)
    (hp : pid∈programs c.shape) (s : State Ext) (md : MetadataBinding c s.mem) :
    ∃ t, (job M c pid).run s=some t ∧ t.mem=after M c pid s.mem ∧ MetadataBinding c t.mem := by
  let entry := (job M c pid).initial s
  let t := (execution M (parameters c.shape) entry).val
  have ran : (job M c pid).run s=some t := (execution M (parameters c.shape) entry).property
  have mem : t.mem=after M c pid s.mem := by
    rw [show t.mem=(written M (parameters c.shape) entry).mem from execution_memory M _ entry]
    rw [written_mem_congr M (parameters c.shape) entry (state pid s.mem) rfl rfl]
    exact raw_written_memory M c hc pid (List.mem_range.mp (List.mem_product.mp hp).2) s.mem md
  exact ⟨t,ran,mem,by rw [mem]; exact rawCommit_metadata c _ (programWrites_outputs c (ops M) pid (view M s.mem)) s.mem md⟩


theorem disjoint (c : Config) (hc : c.Valid) (v w : Work)
    (hv : c.shape.Active v) (hw : c.shape.Active w) (ne : v≠w) (odd : Bool) :
    ¬writes c v (region w.kind.output) (c.output w odd) := by
  intro hit
  exact disjoint_cell c hc v w hv hw ne odd ⟨(region_output_eq _ _).mp hit.1,hit.2⟩

theorem preserves (M : Algebra Ext) (c : Config) (hc : c.Valid) (pid : Program)
    (hp : pid∈programs c.shape) (w : Work) (hw : c.shape.Active w)
    (ne : w∉programWork c.shape pid) (m : Mem Ext) :
    pairValues c.shape (fun _=>ops M) w (view M (after M c pid m))=
      pairValues c.shape (fun _=>ops M) w (view M m) := by
  have hinput (odd : Bool) :
      after M c pid m (region w.kind.input) (c.shape.input w odd)=m (region w.kind.input) (c.shape.input w odd) := by
    apply after_frame M c hc pid hp
    intro v hv hit
    have old : Writes c v w.kind.input (c.shape.input w odd) := ⟨(region_output_eq _ _).mp hit.1,hit.2⟩
    have apart : v≠w := fun eq=>ne (eq ▸ hv)
    cases kw : w.kind
    · have eq : c.output w odd=c.shape.input w odd := by simp [Config.output,kw]
      have h := disjoint_cell c hc v w (work_active c pid hp v hv) hw apart odd
      exact h (by simpa [eq,kw,Kind.input,Kind.output] using old)
    · cases kv : v.kind <;> simp [Writes,kw,kv,Kind.input,Kind.output] at old
    · cases kv : v.kind <;> simp [Writes,kw,kv,Kind.input,Kind.output] at old
  have hcos : after M c pid m (region .cos) (c.shape.coeff Bool.false w.token w.pair)=m (region .cos) (c.shape.coeff Bool.false w.token w.pair) := by
    apply after_frame M c hc pid hp
    intro v hv hit
    have bad := (region_output_eq _ _).mp hit.1
    cases kv:v.kind <;> simp [kv,Kind.output] at bad
  have hsin : after M c pid m (region .sin) (c.shape.coeff Bool.true w.token w.pair)=m (region .sin) (c.shape.coeff Bool.true w.token w.pair) := by
    apply after_frame M c hc pid hp
    intro v hv hit
    have bad := (region_output_eq _ _).mp hit.1
    cases kv:v.kind <;> simp [kv,Kind.output] at bad
  simp only [pairValues,view,rawValues,hinput,hcos,hsin]

theorem complete (M : Algebra Ext) (c : Config) (hc : c.Valid)
    (ids : List Program) (legal : ∀ i∈ids, i∈programs c.shape)
    (unique : (ids.flatMap (programWork c.shape)).Nodup) (initial : State Ext) (md : MetadataBinding c initial.mem) :
    ∃ final, runSchedule (ids.map (job M c)) initial=some final ∧
      (∀ r o,(∀ w∈ids.flatMap (programWork c.shape), ¬writes c w r o) → final.mem r o=initial.mem r o) ∧
      (∀ w∈ids.flatMap (programWork c.shape),∀ odd,
        final.mem (region w.kind.output) (c.output w odd)=
          Cell.mk .real (component (pairValues c.shape (fun _=>ops M) w (view M initial.mem)) odd)) := by
  induction ids generalizing initial with
  | nil => exact ⟨initial,rfl,by intros; rfl,by simp⟩
  | cons p ids ih =>
    simp only [List.flatMap_cons] at unique ⊢
    have hp := legal p (by simp)
    obtain ⟨t,ran,mt,mdt⟩ := program_data M c hc p hp initial md
    have uniq := List.nodup_append.mp unique
    obtain ⟨u,rest,frameU,readU⟩ := ih (fun p h=>legal p (by simp [h])) uniq.2.1 t mdt
    refine ⟨u,by simp only [List.map_cons,runSchedule,ran,Option.bind_some,rest],?_,?_⟩
    · intro r o outside
      rw [frameU r o (fun v hv=>outside v (List.mem_append_right _ hv)),mt]
      exact after_frame M c hc p hp initial.mem r o (fun v hv=>outside v (List.mem_append_left _ hv))
    · intro w hw odd
      rcases List.mem_append.mp hw with hw|hw
      · have activeW := work_active c p hp w hw
        rw [frameU _ _ (fun v hv=>disjoint c hc v w
          (by obtain ⟨pid,hpid,hv⟩:=List.mem_flatMap.mp hv; exact work_active c pid (legal pid (by simp [hpid])) v hv)
          activeW (fun eq=>uniq.2.2 w hw v hv eq.symm) odd),mt]
        exact after_readback M c hc p hp initial.mem w hw odd
      · have activeW : c.shape.Active w := by
          obtain ⟨pid,hpid,hm⟩:=List.mem_flatMap.mp hw
          exact work_active c pid (legal pid (by simp [hpid])) w hm
        rw [readU w hw odd,mt,preserves M c hc p hp w activeW (fun hm=>uniq.2.2 w hm w hw rfl) initial.mem]

#axiomsClean complete
#axiomsClean write_member
#axiomsClean after_readback
#axiomsClean program_data
end
end VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Actual
