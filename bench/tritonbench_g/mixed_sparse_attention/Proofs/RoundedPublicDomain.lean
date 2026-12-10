import bench.tritonbench_g.mixed_sparse_attention.Proofs.RoundedFootprint
import bench.tritonbench_g.mixed_sparse_attention.Proofs.RoundedBackend
namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Whole002 Source Whole Checked
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

theorem within_bound (c : Config) (caps : Fin (KernelIO.inputs c).length→Nat)
    (xs : (IO.FP.io c caps).Inputs) (b : RegionName→Nat) (hb : (IO.FP.io c caps).InBounds b xs)
    (i : Fin (KernelIO.inputs c).length) (off : Nat) (h : off<caps i) : off<b (KernelIO.inputs c)[i].buf := by
  let j : Fin (List.ofFn (ArrayIO.whole (KernelIO.inputs c) caps)).length := i.cast List.length_ofFn.symm
  let k : TileIndex ((List.ofFn (ArrayIO.whole (KernelIO.inputs c) caps))[j]).shape :=
    Eq.mpr (by rw [Algorithm.get_ofFn];rfl) ((⟨off,h⟩,()) : TileIndex [caps i])
  have bound := hb.2.1 j k trivial
  fin_cases i <;> exact bound

theorem batch_mem (c : Config) (hb : 0<c.BM) (hh : 0<c.H) (ht : 0<c.T) (b : Nat) (hin : b<c.Z) :
    b∈KernelIO.reads c (3:Fin 8) (fun i j=>defaultValue (KernelIO.inputs c)[i].dtype : KernelIO.Values Ext c) := by
  apply List.mem_map.mpr
  refine ⟨(0,b*c.H,0),?_,?_⟩
  · apply (mem_programs (grid c) 0 (b*c.H) 0).mpr
    refine ⟨?_,Nat.mul_lt_mul_of_pos_right hin hh,by change 0<1; decide⟩
    change 0<(c.T+c.BM-1)/c.BM
    exact Nat.div_pos (by omega) hb
  · exact Nat.mul_div_cancel _ hh

theorem lengths_eq (c : Config) (xs ys : KernelIO.Values Ext c)
    (hbm : 0<c.BM) (hh : 0<c.H) (ht : 0<c.T)
    (same : ∀ i off, off∈KernelIO.reads c i xs → ys i off=xs i off) :
    ∀ b<c.Z,KernelIO.length c ys b=KernelIO.length c xs b := by
  intro b hb
  exact same (3:Fin 8) b (batch_mem c hbm hh ht b hb)

theorem active_eq (c : Config) (xs ys : KernelIO.Values Ext c)
    (hbm : 0<c.BM) (hh : 0<c.H) (ht : 0<c.T)
    (same : ∀ i off, off∈KernelIO.reads c i xs → ys i off=xs i off)
    (j : TileIndex [c.Z*c.H,c.T,c.BD]) :
    KernelIO.active c ys j=KernelIO.active c xs j := by
  unfold KernelIO.active
  rw [lengths_eq c xs ys hbm hh ht same]
  exact (Nat.div_lt_iff_lt_mul hh).mpr j.1.isLt

theorem old_bounds (c : Config) (caps : Fin (KernelIO.inputs c).length→Nat)
    (xs : (IO.FP.io c caps).Inputs) (b : RegionName→Nat) (hb : (IO.FP.io c caps).InBounds b xs)
    (adm : IO.FP.admissible c caps xs) (s : State Ext) (cells : (IO.FP.io c caps).InputCells xs s)
    (M : Algebra Ext) (D : Dot Ext) (work : List Program) (hh : 0<c.H) (ht : 0<c.T) :
    (KernelIO.io M D c work).InBounds b (readArrays c s) := by
  have same i off h := within c caps xs s cells i off (adm.1 i off h)
  have eqR := reads_eq c (arrays c caps xs) (readArrays c s) same
  refine ⟨hb.1,?_,?_,?_⟩
  · intro i off active
    have h : off∈KernelIO.reads c i (readArrays c s) := active
    rw [eqR i] at h
    exact within_bound c caps xs b hb i off (adm.1 i off h)
  · intro o j live
    have ho : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    have act : KernelIO.active c (readArrays c s) j := live
    rw [active_eq c (arrays c caps xs) (readArrays c s) adm.2.2.2.2.1 hh ht same] at act
    exact hb.2.2.1 (0:Fin 1) j act
  · intro i;exact i.elim0
#axiomsClean within_bound
#axiomsClean lengths_eq
#axiomsClean active_eq
#axiomsClean old_bounds
end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
