import bench.tritonbench_g.fp4_to_bf16.Kernels
import VeriTile.Meta.StatementAudit
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IntCast.BitVec
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt

namespace VeriTile.Bench.Repairs.Fp4ToBf16.SignedIndex
alias add_nat := VeriTile.Bench.Lemmas.IntCast.natCast_add
alias mul_nat := VeriTile.Bench.Lemmas.IntCast.natCast_mul
alias twice_nat := VeriTile.Bench.Lemmas.IntCast.natCast_mul_two
alias lt_nat := VeriTile.Bench.Lemmas.IntCast.natCast_lt_iff
#axiomsClean add_nat
#axiomsClean mul_nat
#axiomsClean twice_nat
#axiomsClean lt_nat
end VeriTile.Bench.Repairs.Fp4ToBf16.SignedIndex
