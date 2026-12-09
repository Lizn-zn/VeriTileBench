import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtRun
import bench.bug_detection.tasks.attn_qknorm_wrong_dim.FPEquiv

/-! `attn_qknorm_wrong_dim` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Query row 1 of head 0 holds `1024` in lanes 0 and 1, key 1 of head 0
holds `1024` in lanes 0 and 2, value `v[0]` is `1`, both weight vectors are
`2`, and everything else is zero.

The original normalises over the 128 lanes of one head and gets `16` in those
lanes; the candidate normalises over all 2048 lanes of the row and gets `64`.
Row 1 then scores key 1 at about `22.6` (original) or `362` (candidate) above
key 0. The output in row 1, lane 0 of head 0 is the weight of key 0: at least
`2^-35` in the original, and exactly `0` in the candidate, where
`exp(-362)` rounds to zero in fp32. -/
namespace VeriTile.Bench.BugDetection.attn_qknorm_wrong_dim.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.QKNormDimension.Rounded (SampleMemory Bounds Observed run_source source original_source
  candidate_source)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def qWord (a : Nat) : ℝ := if a = 128 ∨ a = 129 then 1024 else 0
def kWord (a : Nat) : ℝ := if a = 128 ∨ a = 130 then 1024 else 0
def vWord (a : Nat) : ℝ := if a = 0 then 1 else 0

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))))
  · exact fun j => Ext.fin (qWord j.1.val)
  · exact fun j => Ext.fin (kWord j.1.val)
  · exact fun j => Ext.fin (vWord j.1.val)
  · exact fun _ => Ext.fin 2
  · exact fun _ => Ext.fin 2

def start : State Ext where
  mem := fun q a =>
    if q = "q" then Cell.mk .bf16 (Ext.fin (qWord a))
    else if q = "k" then Cell.mk .bf16 (Ext.fin (kWord a))
    else if q = "v" then Cell.mk .bf16 (Ext.fin (vWord a))
    else if q = "qw" then Cell.mk .real (Ext.fin 2)
    else if q = "kw" then Cell.mk .real (Ext.fin 2)
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem sample : SampleMemory start.mem :=
  ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl⟩

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem bound (q : RegionName) (h : q ∈ (IO.FP.io Ext).buffers) : bounds q = 32768 := by
  simp [bounds, h]

theorem bounded : Bounds bounds := by
  refine ⟨?_,?_,?_,?_,?_,?_⟩ <;>
    (rw [bound _ (by simp [IO.FP.io, IO.core])]; try norm_num)

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [16*16*128] at j
      change TileShape.linearIndex [16*16*128] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "q" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [16*16*128] at j
      change TileShape.linearIndex [16*16*128] j < bounds "k"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "k" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [16*16*128] at j
      change TileShape.linearIndex [16*16*128] j < bounds "v"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "v" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [128] at j
      change TileShape.linearIndex [128] j < bounds "qw"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "qw" (by simp [IO.FP.io, IO.core])]
      exact Nat.lt_trans j.1.isLt (by decide)
    · change TileIndex [128] at j
      change TileShape.linearIndex [128] j < bounds "kw"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "kw" (by simp [IO.FP.io, IO.core])]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [16*16*128] at j
    change TileShape.linearIndex [16*16*128] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
      bound "out" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro s
    exact Fin.elim0 s

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨_, rfl, by unfold qWord; split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by unfold kWord; split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by unfold vWord; split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by norm_num [standardBound]⟩
  · exact ⟨_, rfl, by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [16*16*128] at j
    change start.mem "q" (TileShape.linearIndex [16*16*128] j) = Cell.mk .bf16 (Ext.fin (qWord j.1.val))
    rw [show TileShape.linearIndex [16*16*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · change TileIndex [16*16*128] at j
    change start.mem "k" (TileShape.linearIndex [16*16*128] j) = Cell.mk .bf16 (Ext.fin (kWord j.1.val))
    rw [show TileShape.linearIndex [16*16*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · change TileIndex [16*16*128] at j
    change start.mem "v" (TileShape.linearIndex [16*16*128] j) = Cell.mk .bf16 (Ext.fin (vWord j.1.val))
    rw [show TileShape.linearIndex [16*16*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · rfl
  · rfl

theorem observed_ne (a b : State Ext)
    (hl : Observed Bool.false (a.mem "out" 2048)) (hr : Observed Bool.true (b.mem "out" 2048)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨2048, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨2048, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 2048) ≠ mapCell id (b.mem "out" 2048)
  obtain ⟨z, hz, lo⟩ := hl
  have hr' : b.mem "out" 2048 = Cell.mk .bf16 (Ext.fin 0) := hr
  rw [hz, hr']
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  have : (0 : ℝ) < (2 : ℝ) ^ (-35 : ℤ) := two_zpow_pos _
  linarith

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨left, runL, safeL, obsL⟩ := run_source back Bool.false bounds bounded start sample
  obtain ⟨right, runR, safeR, obsR⟩ := run_source back Bool.true bounds bounded start sample
  refine ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, ?_, ?_, ?_, ?_, ⟨0, by decide⟩, (⟨2048, by decide⟩, PUnit.unit), trivial,
    observed_ne left right obsL obsR⟩
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
    rw [original_source]
    exact safeL
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
    rw [candidate_source]
    exact safeR
  · rw [runSchedule_singleton]
    show run back Kernels.original.surfaceBody start = some left
    rw [original_source]
    exact runL
  · rw [runSchedule_singleton]
    show run back Kernels.candidate.surfaceBody start = some right
    rw [candidate_source]
    exact runR

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.attn_qknorm_wrong_dim.Rounded
