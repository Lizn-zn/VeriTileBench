import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GBase

namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 5000000
set_option linter.unusedVariables false


def xWord (off : Nat) := if off%2048=0 then one16 else zero16
def singleWord (word : Ext) (off : Nat) := if off=0 then word else zero16

/-- The router weight of hidden unit 0 for expert 5 is `1024`; all others are 0. -/
def routerWord (off : Nat) : Ext := if off = 10240 then Ext.fin 1024 else zero32

/-- Every expert's gate and up projection is `1` on hidden unit 0 and
intermediate unit 0. -/
def gateWord (off : Nat) : Ext := if off % 1310720 = 0 then one16 else zero16

/-- The down projection of expert `e` on intermediate unit 0 and hidden unit 0. -/
def downReal (e : Nat) : ℝ := if e = 5 then 27 / 16 else if e < 2 then 27 / 2048 else 0

def downWord (off : Nat) : Ext :=
  if off % 1310720 = 0 then Ext.fin (downReal (off / 1310720)) else zero16

structure SampleMemory (mem : RegionName → Nat → Cell Ext) : Prop where
  token : ∀ i, mem "x" i=Cell.mk .bf16 (value16 (xWord i))
  router : ∀ i, mem "router" i=Cell.mk .real (value32 (routerWord i))
  gate : ∀ i, mem "gate" i=Cell.mk .bf16 (value16 (gateWord i))
  up : ∀ i, mem "up" i=Cell.mk .bf16 (value16 (gateWord i))
  down : ∀ i, mem "down" i=Cell.mk .bf16 (value16 (downWord i))
  sharedGate : ∀ i, mem "shared_gate" i=Cell.mk .bf16 (value16 zero16)
  sharedUp : ∀ i, mem "shared_up" i=Cell.mk .bf16 (value16 zero16)
  sharedDown : ∀ i, mem "shared_down" i=Cell.mk .bf16 (value16 zero16)

theorem preserve_sample (a b : RegionName → Nat → Cell Ext) (sample : SampleMemory a)
    (frame : ∀ (r : RegionName) i, r≠"out" → r≠"route_index" → r≠"route_score" → r≠"route_prob" → b r i=a r i) :
    SampleMemory b := by
  constructor
  · intro i; rw [frame "x" i (by decide) (by decide) (by decide) (by decide)]; exact sample.token i
  · intro i; rw [frame "router" i (by decide) (by decide) (by decide) (by decide)]; exact sample.router i
  · intro i; rw [frame "gate" i (by decide) (by decide) (by decide) (by decide)]; exact sample.gate i
  · intro i; rw [frame "up" i (by decide) (by decide) (by decide) (by decide)]; exact sample.up i
  · intro i; rw [frame "down" i (by decide) (by decide) (by decide) (by decide)]; exact sample.down i
  · intro i; rw [frame "shared_gate" i (by decide) (by decide) (by decide) (by decide)]; exact sample.sharedGate i
  · intro i; rw [frame "shared_up" i (by decide) (by decide) (by decide) (by decide)]; exact sample.sharedUp i
  · intro i; rw [frame "shared_down" i (by decide) (by decide) (by decide) (by decide)]; exact sample.sharedDown i

structure Axes (s : State Ext) : Prop where
  tokens : s.regs .nat [16] "t"=some (fun i=>i.1.val)
  hidden : s.regs .nat [2048] "h"=some (fun i=>i.1.val)
  experts : s.regs .nat [128] "e"=some (fun i=>i.1.val)
  slots : s.regs .nat [6] "j"=some (fun i=>i.1.val)
  intermediate : s.regs .nat [640] "k"=some (fun i=>i.1.val)

def xValues (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,2048] :=
  fun i=>(mem "x" (i.1.val*2048+i.2.1.val)).read .bf16

def routerValues (M : Algebra Ext) (mem : RegionName → Nat → Cell Ext) : Values Ext .real [2048,128] :=
  fun i=>M.fp32Load ((mem "router" (i.2.1.val*2048+i.1.val)).read .real)

def widenX (M : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [16,2048] :=
  fun i=>M.cast p32 .bf16 .real (xValues mem i)

theorem read_word {α : Type} [Inhabited α] {d : TileDType} (a : FP.Structural.Value α d) :
    (Cell.mk d a).read d=a := by simp [Cell.read]

theorem x_lane (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (row : Fin 16) (lane : Fin 2048) :
    xValues mem (row,lane,PUnit.unit)=value16 (if lane.val=0 then one16 else zero16) := by
  have key : (row.val*2048+lane.val)%2048=lane.val := by omega
  simp only [xValues,sample.token,read_word,xWord,key]

theorem router_lane (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (i : TileIndex [2048,128]) :
    routerValues (profile rest) mem i=Ext.fin (if i.1.val=0 ∧ i.2.1.val=5 then 1024 else 0) := by
  have index : i.2.1.val*2048+i.1.val=10240 ↔ i.1.val=0 ∧ i.2.1.val=5 := by
    have := i.1.isLt; omega
  simp only [routerValues,sample.router,read_word,routerWord,index]
  by_cases h : i.1.val=0 ∧ i.2.1.val=5
  · rw [if_pos h, if_pos h]
    exact (VeriTile.Bench.RoundedExt.Single.back_load _).trans
      (VeriTile.Bench.RoundedExt.Single.near24 1 10 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num))
  · rw [if_neg h, if_neg h]
    exact (VeriTile.Bench.RoundedExt.Single.back_load 0).trans (VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)

end
end VeriTile.Triton.FP.GroupedMoE.OnG
