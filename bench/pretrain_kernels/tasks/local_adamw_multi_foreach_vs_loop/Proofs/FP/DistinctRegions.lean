import VeriTile.Triton.Core.Types
import VeriTile.Meta.StatementAudit
import Mathlib.Data.List.Nodup

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph

open VeriTile Triton

def regionNameCode (region : RegionName) : Nat :=
  region.name.toList.foldl (fun code c => (257 * code + c.toNat) % 4294967291) 0

theorem nodup_of_region_name_codes (regions : List RegionName)
    (codes : (regions.map regionNameCode).Nodup) : regions.Nodup :=
  List.Nodup.of_map regionNameCode codes

#axiomsClean nodup_of_region_name_codes

end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
