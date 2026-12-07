import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafePhaseInterval
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original_phase_safe_128 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 128 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 128 32 (by decide) i).val) := by
  fin_cases i
  · exact original128_safe M bounds wide.b129 wide.b131 (t.states 128)
  · exact original129_safe M bounds wide.b132 (t.states 129)
  · exact original130_safe M bounds wide.b132 wide.b129 wide.b133 (t.states 130)
  · exact original131_safe M bounds wide.b133 wide.b134 (t.states 131)
  · exact original132_safe M bounds wide.b134 wide.b135 (t.states 132)
  · exact original133_safe M bounds wide.b135 wide.b136 (t.states 133)
  · exact original134_safe M bounds wide.b130 wide.b131 wide.b136 wide.b137 (t.states 134)
  · exact original135_safe M bounds wide.b1 wide.b138 (t.states 135)
  · exact original136_safe M bounds wide.b0 wide.b139 (t.states 136)
  · exact original137_safe M bounds wide.b138 wide.b140 (t.states 137)
  · exact original138_safe M bounds wide.b141 (t.states 138)
  · exact original139_safe M bounds wide.b141 wide.b138 wide.b142 (t.states 139)
  · exact original140_safe M bounds wide.b142 wide.b143 (t.states 140)
  · exact original141_safe M bounds wide.b143 wide.b144 (t.states 141)
  · exact original142_safe M bounds wide.b144 wide.b145 (t.states 142)
  · exact original143_safe M bounds wide.b139 wide.b140 wide.b145 wide.b146 (t.states 143)
  · exact original144_safe M bounds wide.b1 wide.b147 (t.states 144)
  · exact original145_safe M bounds wide.b0 wide.b148 (t.states 145)
  · exact original146_safe M bounds wide.b147 wide.b149 (t.states 146)
  · exact original147_safe M bounds wide.b150 (t.states 147)
  · exact original148_safe M bounds wide.b150 wide.b147 wide.b151 (t.states 148)
  · exact original149_safe M bounds wide.b151 wide.b152 (t.states 149)
  · exact original150_safe M bounds wide.b152 wide.b153 (t.states 150)
  · exact original151_safe M bounds wide.b153 wide.b154 (t.states 151)
  · exact original152_safe M bounds wide.b148 wide.b149 wide.b154 wide.b155 (t.states 152)
  · exact original153_safe M bounds wide.b1 wide.b156 (t.states 153)
  · exact original154_safe M bounds wide.b0 wide.b157 (t.states 154)
  · exact original155_safe M bounds wide.b156 wide.b158 (t.states 155)
  · exact original156_safe M bounds wide.b159 (t.states 156)
  · exact original157_safe M bounds wide.b159 wide.b156 wide.b160 (t.states 157)
  · exact original158_safe M bounds wide.b160 wide.b161 (t.states 158)
  · exact original159_safe M bounds wide.b161 wide.b162 (t.states 159)

#axiomsClean original_phase_safe_128

theorem original_phase_safe_160 {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (wide : Capacity bounds) (initial : State α)
    (t : OriginalTrace M initial) (i : Fin 32) :
    Safety.traceSafeList (model M) bounds
      (originalKernels.get (phaseIn 160 32 (by decide) i)).surfaceBody
      (t.states (phaseIn 160 32 (by decide) i).val) := by
  fin_cases i
  · exact original160_safe M bounds wide.b162 wide.b163 (t.states 160)
  · exact original161_safe M bounds wide.b157 wide.b158 wide.b163 wide.b164 (t.states 161)
  · exact original162_safe M bounds wide.b1 wide.b165 (t.states 162)
  · exact original163_safe M bounds wide.b0 wide.b166 (t.states 163)
  · exact original164_safe M bounds wide.b165 wide.b167 (t.states 164)
  · exact original165_safe M bounds wide.b168 (t.states 165)
  · exact original166_safe M bounds wide.b168 wide.b165 wide.b169 (t.states 166)
  · exact original167_safe M bounds wide.b169 wide.b170 (t.states 167)
  · exact original168_safe M bounds wide.b170 wide.b171 (t.states 168)
  · exact original169_safe M bounds wide.b171 wide.b172 (t.states 169)
  · exact original170_safe M bounds wide.b166 wide.b167 wide.b172 wide.b173 (t.states 170)
  · exact original171_safe M bounds wide.b1 wide.b174 (t.states 171)
  · exact original172_safe M bounds wide.b0 wide.b175 (t.states 172)
  · exact original173_safe M bounds wide.b174 wide.b176 (t.states 173)
  · exact original174_safe M bounds wide.b177 (t.states 174)
  · exact original175_safe M bounds wide.b177 wide.b174 wide.b178 (t.states 175)
  · exact original176_safe M bounds wide.b178 wide.b179 (t.states 176)
  · exact original177_safe M bounds wide.b179 wide.b180 (t.states 177)
  · exact original178_safe M bounds wide.b180 wide.b181 (t.states 178)
  · exact original179_safe M bounds wide.b175 wide.b176 wide.b181 wide.b182 (t.states 179)
  · exact original180_safe M bounds wide.b1 wide.b183 (t.states 180)
  · exact original181_safe M bounds wide.b0 wide.b184 (t.states 181)
  · exact original182_safe M bounds wide.b183 wide.b185 (t.states 182)
  · exact original183_safe M bounds wide.b186 (t.states 183)
  · exact original184_safe M bounds wide.b186 wide.b183 wide.b187 (t.states 184)
  · exact original185_safe M bounds wide.b187 wide.b188 (t.states 185)
  · exact original186_safe M bounds wide.b188 wide.b189 (t.states 186)
  · exact original187_safe M bounds wide.b189 wide.b190 (t.states 187)
  · exact original188_safe M bounds wide.b184 wide.b185 wide.b190 wide.b191 (t.states 188)
  · exact original189_safe M bounds wide.b1 wide.b192 (t.states 189)
  · exact original190_safe M bounds wide.b0 wide.b193 (t.states 190)
  · exact original191_safe M bounds wide.b192 wide.b194 (t.states 191)

#axiomsClean original_phase_safe_160

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
