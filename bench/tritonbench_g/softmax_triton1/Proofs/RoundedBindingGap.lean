import bench.tritonbench_g.softmax_triton1.FPEquiv
namespace VeriTile.Bench.Repairs.SoftmaxTriton1.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section

def inputOp (n B : Nat) : ComputeOp .fp32 [B] :=
  .load .fp32 (.ptr (.ref .ptr [B] "input_ptrs"))
    (.maskOther (.lt .int .scalarR (.ref .int [B] "col_offsets") (.constInt n)) ((Op.negInf).broadcast [B]))

theorem actual_input_load (cand : Bool) (out inp : RegionName) (ib ob ir ic orow oc n B : Nat) :
    ((if cand then reciprocal_kernel out inp ib ob ir ic orow oc n B
      else softmax_kernel out inp ib ob ir ic orow oc n B).surfaceBody[4]?) =
      some (.assign .real [B] "row" (.compute (inputOp n B))) := by
  cases cand <;> rfl

theorem actual_load_uses_real_cells (M : Algebra Ext) (n B : Nat) (s : State Ext) :
    evalComputeOp M (inputOp n B) s = (do
      let v ← FP.Structural.evalOp M (some .fp32)
        (.load .real (.ptr (.ref .ptr [B] "input_ptrs"))
          (.maskOther (.lt .int .scalarR (.ref .int [B] "col_offsets") (.constInt n)) ((Op.negInf).broadcast [B]))) s
      return fun i=>M.fp32Load (v i)) := rfl

theorem input_channel_dtype (out inp : RegionName) (ib ob ir ic orow oc n B pid : Nat) (i : Fin 1) :
    (IO.FP.io out inp ib ob ir ic orow oc n B pid).inputs[i].dtype=.fp32 := by
  fin_cases i
  rfl

theorem public_input_reads_default (out inp : RegionName) (ib ob ir ic orow oc n B pid : Nat)
    (vals : (IO.FP.io out inp ib ob ir ic orow oc n B pid).Inputs)
    (s : State Ext) (bound : (IO.FP.io out inp ib ob ir ic orow oc n B pid).InputCells vals s)
    (i : Fin 1) (j : TileIndex [B])
    (act : j.1.val<n) :
    (s.mem inp (ib+pid*ir+j.1.val*ic)).read .real=defaultValue .real := by
  fin_cases i
  have h := bound (0:Fin 1) j act
  change s.mem inp (ib+pid*ir+j.1.val*ic) = Cell.mk .fp32 (vals (0:Fin 1) j) at h
  rw [h]
  rfl

#axiomsClean actual_input_load
#axiomsClean actual_load_uses_real_cells
#axiomsClean public_input_reads_default
end
end VeriTile.Bench.Repairs.SoftmaxTriton1.RoundedFP
