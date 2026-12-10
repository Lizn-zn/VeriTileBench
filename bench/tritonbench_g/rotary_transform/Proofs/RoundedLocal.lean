import bench.tritonbench_g.rotary_transform.Proofs.RoundedExecution
import bench.tritonbench_g.rotary_transform.Proofs.ProgramCorrespondence
import bench.tritonbench_g.rotary_transform.Proofs.ScheduleSafety
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.RotaryTransformTileChecked.Actual
open VeriTile.Bench.Repairs.RotaryTransform
open VeriTile.Triton FP.Structural TypedExecution
open VeriTile.Bench.RoundedExt
open ProgramModel (sequenceLength shift dataBase row dataOffset coefficientOffset active hasCoefficient swapped scatter MetadataBinding pid work length_eq shift_eq base_eq offset_eq coefficient_eq live_eq hasCoefficient_eq offset_dim not_early work_member_live program_active scatter_frame scatter_readback data_injective active_col_bound region_output)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
variable {α : Type} [Inhabited α]

def ops (M : Algebra α) : Ops α :=
  ⟨loadCast M (lit M 0),loadCast M (lit M 1),M.unary (some .fp32) (.neg .real),
    M.binary (some .fp32) .real .mul,M.binary (some .fp32) .real .sub,M.binary (some .fp32) .real .add⟩

def view (M : Algebra α) (u : State α) : Memory α :=
  fun r o=>loadCast M (KernelAlgebra.memory u r o)

theorem split_value (c : Config) (valid : c.Valid) (M : Algebra α) (u : State α)
    (md : MetadataBinding c u) (batch : u.pids 1<c.shape.batches)
    (head : u.pids 2<c.shape.heads) (split : c.shape.interleaved=Bool.false)
    (lane pair : Nat) (live : active c.shape u lane pair Bool.false) (second : Bool) :
    splitValue c.shape M u lane pair second=
      component (pairValues c (ops M) (work c.shape u lane pair) (view M u)) second := by
  have coeff := hasCoefficient_eq c u md batch lane pair live.2
  have low := offset_dim c u md batch lane pair Bool.false
  have high := offset_dim c u md batch lane pair Bool.true
  simp only [Shape.dim,split,Bool.false_eq_true,if_false,if_true,Nat.add_zero] at low high
  have high' : dataOffset c.shape u lane pair+c.shape.half=
      c.cell (work c.shape u lane pair) Bool.true := by
    rw [←high]
    simp [dataOffset,Nat.add_assoc]
  have high'' : c.cell (work c.shape u lane pair) Bool.false+c.shape.half=
      c.cell (work c.shape u lane pair) Bool.true := by rw [←low];exact high'
  cases second <;>
    simp [splitValue,live,cosine,sine,coeff,coefficient_eq c u md batch,
      low,high'',pairValues,sourcePair,component,split,
      view,ops,KernelAlgebra.memory,KernelAlgebra.regionName] <;> split_ifs <;> rfl

theorem interleaved_value (c : Config) (M : Algebra α) (u : State α)
    (md : MetadataBinding c u) (batch : u.pids 1<c.shape.batches)
    (inter : c.shape.interleaved=Bool.true) (lane pair : Nat)
    (live : active c.shape u lane pair Bool.false) (second : Bool) :
    interleavedValue c.shape M u lane (c.shape.dim pair second)=
      component (pairValues c (ops M) (work c.shape u lane pair) (view M u)) second := by
  have coeff := hasCoefficient_eq c u md batch lane pair live.2
  have repeated : c.shape.dim pair second/2=pair := by
    simpa only [Shape.dim,inter,if_true] using adjacent_repeat pair second
  have swap : swapped (c.shape.dim pair second)=c.shape.dim pair (!second) := by
    cases second
    · simpa only [Shape.dim,inter,if_true,Bool.not_false,Bool.not_true,
        Bool.false_eq_true,if_false,swapped] using adjacent_swap pair Bool.false
    · simpa only [Shape.dim,inter,if_true,Bool.not_false,Bool.not_true,
        Bool.false_eq_true,if_false,swapped] using adjacent_swap pair Bool.true
  have selfLive : active c.shape u lane (c.shape.dim pair second) Bool.true :=
    ⟨live.1,dim_bound _ _ live.2 second⟩
  have otherLive : active c.shape u lane (c.shape.dim pair (!second)) Bool.true :=
    ⟨live.1,dim_bound _ _ live.2 (!second)⟩
  have parity : (c.shape.dim pair second)%2=(if second then 1 else 0) := by
    cases second <;> simp only [Shape.dim,inter,if_true,Bool.false_eq_true,if_false] <;> omega
  simp only [interleavedValue,swap,selfLive,otherLive,if_true,repeated,
    offset_dim c u md batch,cosine,sine,coeff,coefficient_eq c u md batch,parity]
  cases second <;> simp [pairValues,sourcePair,component,inter,
    view,ops,KernelAlgebra.memory,KernelAlgebra.regionName] <;> split_ifs <;> rfl

theorem split_readback (s : VeriTile.Bench.Repairs.RotaryTransform.Shape) (heads : 0<s.heads) (rotary : Nat.le (2*s.half) s.width)
    (M : Algebra α) (u : State α) (split : s.interleaved=Bool.false)
    (i : TileIndex [s.blockM,s.blockK/2])
    (live : active s u i.1.val i.2.1.val Bool.false) (second : Bool) :
    (result s M u).mem (KernelAlgebra.regionName s.output)
      (dataOffset s u i.1.val i.2.1.val+(if second then s.half else 0))=
      Cell.mk .real (splitValue s M u i.1.val i.2.1.val second) := by
  unfold result
  rw [if_neg (not_early s u _ _ live),split]
  simp only [Bool.false_eq_true,if_false]
  cases second
  · simp only [Bool.false_eq_true,if_false,Nat.add_zero]
    rw [scatter_frame _ _ _ _ _ _ _ _ _ (Or.inr ?_)]
    · exact scatter_readback s heads rotary u u _ Bool.false 0 _ i live
    · intro j hj eq
      have eq' : dataOffset s u i.1.val i.2.1.val=
          dataOffset s u j.1.val (j.2.1.val+s.half) := by simpa [dataOffset,Nat.add_assoc] using eq
      have colj : j.2.1.val+s.half<s.width := by
        have h : j.2.1.val<s.half := hj.2
        exact lt_of_lt_of_le (Nat.add_lt_add_right h s.half) (by simpa [two_mul] using rotary)
      have col := (data_injective s heads u _ _ _ _
        (active_col_bound s rotary u _ _ Bool.false live) colj eq').2
      have hi:=live.2
      dsimp at hi
      omega
  · simp only [if_true]
    exact scatter_readback s heads rotary u _ _ Bool.false s.half _ i live

theorem interleaved_readback (s : VeriTile.Bench.Repairs.RotaryTransform.Shape) (heads : 0<s.heads) (rotary : Nat.le (2*s.half) s.width)
    (M : Algebra α) (u : State α) (inter : s.interleaved=Bool.true)
    (i : TileIndex [s.blockM,s.blockK])
    (live : active s u i.1.val i.2.1.val Bool.true) :
    (result s M u).mem (KernelAlgebra.regionName s.output) (dataOffset s u i.1.val i.2.1.val)=
      Cell.mk .real (interleavedValue s M u i.1.val i.2.1.val) := by
  have early : ¬((u.pids 0*s.blockM : Nat) : Int) ≥ sequenceLength s u := by
    have less := live.1
    unfold row at less
    omega
  unfold result
  simp only [if_neg early,inter,↓reduceIte]
  exact scatter_readback s heads rotary u u _ Bool.true 0 _ i live

theorem result_pair (c : Config) (valid : c.Valid) (M : Algebra α) (u : State α)
    (md : MetadataBinding c u) (batch : u.pids 1<c.shape.batches)
    (head : u.pids 2<c.shape.heads) (lane pair : Nat) (hl : lane<c.shape.blockM)
    (live : active c.shape u lane pair Bool.false) (second : Bool) :
    (result c.shape M u).mem (KernelAlgebra.regionName c.shape.output)
      (c.cell (work c.shape u lane pair) second)=Cell.mk .real
        (component (pairValues c (ops M) (work c.shape u lane pair) (view M u)) second) := by
  inline_lets =>
    have hp : pair<c.shape.half := live.2
    cases hi : c.shape.interleaved
    · let i : TileIndex [c.shape.blockM,c.shape.blockK/2] :=
        (⟨lane,hl⟩,⟨pair,lt_of_lt_of_le hp (blockK_covers c valid)⟩,PUnit.unit)
      have read := split_readback c.shape valid.heads valid.rotary M u hi i live second
      have off : dataOffset c.shape u lane pair+(if second then c.shape.half else 0)=
          c.cell (work c.shape u lane pair) second := by
        rw [←offset_dim c u md batch lane pair second]
        simp [Shape.dim,hi,dataOffset,Nat.add_assoc]
      simpa only [i,off,split_value c valid M u md batch head hi lane pair live second] using read
    · have bound : c.shape.dim pair second<c.shape.blockK := by
        have dim := dim_bound c.shape pair hp second
        have covers := blockK_covers c valid
        omega
      let i : TileIndex [c.shape.blockM,c.shape.blockK] :=
        (⟨lane,hl⟩,⟨c.shape.dim pair second,bound⟩,PUnit.unit)
      have activeI : active c.shape u i.1.val i.2.1.val Bool.true :=
        ⟨live.1,dim_bound _ _ hp second⟩
      have read := interleaved_readback c.shape valid.heads valid.rotary M u hi i activeI
      simpa only [i,offset_dim c u md batch,
        interleaved_value c M u md batch hi lane pair live second] using read


theorem result_other (s : VeriTile.Bench.Repairs.RotaryTransform.Shape) (M : Algebra α) (u : State α) (r : RegionName) (o : Nat)
    (other : r≠KernelAlgebra.regionName s.output) : (result s M u).mem r o=u.mem r o := by
  unfold result
  split
  · rfl
  · split
    · exact scatter_frame _ _ _ _ _ _ _ _ _ (Or.inl other)
    · rw [scatter_frame _ _ _ _ _ _ _ _ _ (Or.inl other),
        scatter_frame _ _ _ _ _ _ _ _ _ (Or.inl other)]

theorem result_work (c : Config) (valid : c.Valid) (M : Algebra α) (u : State α)
    (md : MetadataBinding c u) (batch : u.pids 1<c.shape.batches)
    (head : u.pids 2<c.shape.heads) (w : Work) (hw : w∈programWork c (pid u)) (odd : Bool) :
    (result c.shape M u).mem (KernelAlgebra.regionName c.shape.output) (c.cell w odd)=
      Cell.mk .real (component (pairValues c (ops M) w (view M u)) odd) := by
  obtain ⟨mapped,live⟩ := List.mem_filter.mp hw
  obtain ⟨⟨lane,pair⟩,hl,rfl⟩ := List.mem_map.mp mapped
  have activeW : c.Active (work c.shape u lane pair) := of_decide_eq_true live
  have laneBound : lane<c.shape.blockM := (List.mem_product.mp hl).1 |> List.mem_range.mp
  exact result_pair c valid M u md batch head lane pair laneBound
    ((live_eq c valid u md batch head lane pair).mpr activeW) odd

theorem result_frame (c : Config) (valid : c.Valid) (M : Algebra α) (u : State α)
    (md : MetadataBinding c u) (batch : u.pids 1<c.shape.batches)
    (head : u.pids 2<c.shape.heads) (r : RotaryTransform.Region) (o : Nat)
    (outside : ∀ w∈programWork c (pid u),¬Writes c w r o) :
    (result c.shape M u).mem (KernelAlgebra.regionName r) o=u.mem (KernelAlgebra.regionName r) o := by
  by_cases region : r=c.shape.output
  swap
  · exact result_other c.shape M u _ o (fun eq => region ((region_output _ _).mp eq))
  subst r
  unfold result
  split
  · rfl
  · split
    · rename_i inter
      apply scatter_frame
      right
      intro i live eq
      have bound : i.2.1.val<2*c.shape.half := live.2
      obtain ⟨hp,back⟩ := column_inverse c.shape i.2.1.val bound
      let pair := c.shape.pairOf i.2.1.val
      let w := work c.shape u i.1.val pair
      have live' : active c.shape u i.1.val pair Bool.false := ⟨live.1,hp⟩
      have hw := work_member_live c valid u md batch head _ _ i.1.isLt live'
      apply outside w hw
      refine ⟨rfl,?_⟩
      have cell : o=c.cell w (c.shape.second i.2.1.val) := by
        rw [←offset_dim c u md batch]
        simpa only [pair,back,Nat.add_zero] using eq
      cases sec : c.shape.second i.2.1.val
      · exact Or.inl (by simpa only [sec] using cell)
      · exact Or.inr (by simpa only [sec] using cell)
    · rename_i split
      have split' : c.shape.interleaved=Bool.false := Bool.eq_false_iff.mpr split
      have miss (second : Bool) :
          ∀ i : TileIndex [c.shape.blockM,c.shape.blockK/2],
            active c.shape u i.1.val i.2.1.val Bool.false →
              o≠dataOffset c.shape u i.1.val i.2.1.val+(if second then c.shape.half else 0) := by
        intro i live eq
        have hw := work_member_live c valid u md batch head _ _ i.1.isLt live
        apply outside _ hw
        refine ⟨rfl,?_⟩
        have cell : o=c.cell (work c.shape u i.1.val i.2.1.val) second := by
          rw [←offset_dim c u md batch]
          simpa [Shape.dim,split',dataOffset,Nat.add_assoc] using eq
        cases second
        · exact Or.inl cell
        · exact Or.inr cell
      dsimp only
      rw [scatter_frame c.shape u _ _ Bool.false c.shape.half _ _ _
        (Or.inr (by simpa using miss Bool.true)),
        scatter_frame c.shape u _ _ Bool.false 0 _ _ _ (Or.inr (by simpa using miss Bool.false))]


#axiomsClean result_work
#axiomsClean result_frame
end
end VeriTile.Bench.Repairs.RotaryTransformTileChecked.Actual
