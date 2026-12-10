import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedDotBridge
import bench.tritonbench_g.sgmv_expand_slice.Proofs.NativeAccumulation
import bench.tritonbench_g.sgmv_expand_slice.Proofs.TileCoordinates

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000

def step (M : Algebra Ext) (D : SourceBody.DotImplementation Ext) (a : SourceABI)
    (shape : Shape) (c : SourceBody.Coordinates) (X : Nat→Nat→Ext) (W : Nat→Nat→Nat→Ext)
    (block : Nat) (acc : Values Ext .real [32,32]) : Values Ext .real [32,32] :=
  D.apply (some .fp32) a.weight.scalar.dtype a.weight.scalar.dtype .real {}
    (batch := []) (m := 32) (k := 16) (n := 32)
    (fun i=>
      let v := if block*16+i.2.1.val<shape.inner then X (c.start+c.rows i.1) (block*16+i.2.1.val)
        else M.cast none .real a.input.dtype (M.literal none .real 0)
      if a.input=a.weight.scalar then v else M.cast none a.input.dtype a.weight.scalar.dtype v)
    (fun i=>if block*16+i.1.val<shape.inner then
      W c.adapter (c.columns i.2.1) (block*16+i.1.val)
      else M.cast none .real a.weight.scalar.dtype (M.literal none .real 0))
    acc

def accumulated (M : Algebra Ext) (D : SourceBody.DotImplementation Ext) (a : SourceABI)
    (p : KernelArgs) (shape : Shape) (segment : Segment) (X : Nat→Nat→Ext) (W : Nat→Nat→Nat→Ext)
    (pid : Nat) : Values Ext .real [32,32] :=
  (List.range ((shape.inner+15)/16)).foldl
    (fun acc block=>step M D a shape
      (SourceInit.coordinates p segment.start (segment.adapter.getD 0) segment.length pid) X W block acc)
    (SourceInit.zero M)

theorem accumulated_eq (M : Algebra Ext) (D : SourceBody.DotImplementation Ext) (a : SourceABI)
    (p : KernelArgs) (shape : Shape) (segment : Segment) (X : Nat→Nat→Ext) (W : Nat→Nat→Nat→Ext)
    (s : State Ext) (memory : SourceMemory.Inputs a p shape s X W)
    (fits : SegmentFits shape segment) (live : segment.active) (positive : 0<shape.columns) (pid : Nat) :
    SourceBody.accumulated M D a p (SourceInit.coordinates p segment.start (segment.adapter.getD 0) segment.length pid)
        s 0 (SourceInit.zero M)=accumulated M D a p shape segment X W pid := by
  unfold SourceBody.accumulated accumulated
  rw [foldRange_range,←memory.inner]
  apply List.foldl_rel (r := Eq)
  · rfl
  · intro block hb u v h
    subst v
    let c := SourceInit.coordinates p segment.start (segment.adapter.getD 0) segment.length pid
    have ha := funext (SourceMemory.a_values M a p shape s X W memory c
      (SourceMemory.coordinates_rows p shape segment fits live pid) block (List.mem_range.mp hb))
    have hb' := funext (SourceMemory.b_values M a p shape s X W memory c
      (SourceMemory.coordinates_adapter shape segment fits live)
      (SourceMemory.coordinates_columns p shape segment memory.columns positive pid) block (List.mem_range.mp hb))
    unfold SourceBody.update step
    rw [ha,hb']
    rfl

def cellUpdate (M : Algebra Ext) (D : SourceBody.DotImplementation Ext) (a : SourceABI)
    (p : KernelArgs) (shape : Shape) (segment : Segment) (X : Nat→Nat→Ext) (W : Nat→Nat→Nat→Ext)
    (row col : Nat) (old : Ext) : Ext :=
  SourceSuffix.finish M a
    (accumulated M D a p shape segment X W (GridFold.owner shape segment row col)
      (⟨(row-segment.start)%32,Nat.mod_lt _ (by decide)⟩,⟨(col-shape.slice)%32,Nat.mod_lt _ (by decide)⟩,()))
    (if a.output=.single then M.fp32Load old else old)

theorem value_law (M : Algebra Ext) (D : SourceBody.DotImplementation Ext) (a : SourceABI)
    (p : KernelArgs) (shape : Shape) (segment : Segment) (X : Nat→Nat→Ext) (W : Nat→Nat→Nat→Ext)
    (fits : SegmentFits shape segment) (live : segment.active) (positive : 0<shape.columns)
    (slice : p.slice=shape.slice) (capacity : shape.slice+shape.columns ≤ shape.outputColumns) :
    SourceGrid.ValueLaw M D a p shape segment X W id (cellUpdate M D a p shape segment X W) := by
  intro s previous memory output i hi
  have hr := Nat.lt_of_lt_of_le hi.1 (fits.output live)
  have hc : SourceSuffix.column p (SourceExecution.outputCoordinates p segment.start segment.length (s.pids 0)) i <
      shape.outputColumns := by have h := hi.2; rw [slice,memory.columns] at h; omega
  rw [SourceSuffix.outputValues_active _ _ _ _ _ _ i hi]
  unfold SourceExecution.accumulated
  rw [accumulated_eq M D a p shape segment X W s memory fits live positive]
  rw [output _ _ hr hc]
  simp only [id_eq,cellUpdate,GridFold.owner,←slice,←memory.columns,
    TileCoordinates.row_div,TileCoordinates.row_mod,TileCoordinates.column_div,TileCoordinates.column_mod]
  have eq : s.pids 0 / tiles p.columns * tiles p.columns + s.pids 0 % tiles p.columns=s.pids 0 := by
    simpa only [Nat.mul_comm,Nat.add_comm] using Nat.mod_add_div (s.pids 0) (tiles p.columns)
  rw [eq]

#axiomsClean accumulated_eq
#axiomsClean value_law
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
