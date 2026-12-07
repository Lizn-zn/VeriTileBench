import bench.support.FP.Lemmas.StableTopK.Trace
namespace VeriTile.Triton.FP.FA4NativeNorm
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section

structure RegionPair where
  original : RegionName
  candidate : RegionName
  cells : Nat
deriving DecidableEq

def RegionPair.ReadsAgree {α : Type} (p : RegionPair) (s t : State α) : Prop :=
  ∀ i, i < p.cells → s.mem p.original i = t.mem p.candidate i

def ReadsAgree {α : Type} (pairs : List RegionPair) (s t : State α) : Prop :=
  ∀ p ∈ pairs, p.ReadsAgree s t

def RegionPair.OutsideOriginal (p : RegionPair) (r : RegionName) (i : Nat) : Prop :=
  r ≠ p.original ∨ p.cells ≤ i

def RegionPair.OutsideCandidate (p : RegionPair) (r : RegionName) (i : Nat) : Prop :=
  r ≠ p.candidate ∨ p.cells ≤ i

def FrameOriginal {α : Type} (pairs : List RegionPair) (s t : State α) : Prop :=
  ∀ r i, (∀ p ∈ pairs, p.OutsideOriginal r i) → t.mem r i = s.mem r i

def FrameCandidate {α : Type} (pairs : List RegionPair) (s t : State α) : Prop :=
  ∀ r i, (∀ p ∈ pairs, p.OutsideCandidate r i) → t.mem r i = s.mem r i

structure StageResult {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (original candidate : List ComputeStmt) (write : RegionPair)
    (s t a b : State α) : Prop where
  originalTrace : Trace M bounds original s a
  candidateTrace : Trace M bounds candidate t b
  sameResult : write.ReadsAgree a b
  originalFrame : ∀ r i, write.OutsideOriginal r i → a.mem r i=s.mem r i
  candidateFrame : ∀ r i, write.OutsideCandidate r i → b.mem r i=t.mem r i

theorem capture {α : Type} [Inhabited α] {M : Algebra α} {bounds : RegionName→Nat}
    {code : List ComputeStmt} {s : State α}
    (runResult : {u : State α // run M code s=some u}) (safe : Safety.traceSafeList M bounds code s) :
    ∃ u, Trace M bounds code s u ∧ u=runResult.val :=
  ⟨runResult.val,⟨runResult.property,safe⟩,rfl⟩

theorem prepend {α : Type} (p : RegionPair) (pairs : List RegionPair)
    (noOriginal : p.original ∉ pairs.map RegionPair.original)
    (noCandidate : p.candidate ∉ pairs.map RegionPair.candidate)
    (s t a b : State α) (prior : ReadsAgree pairs s t)
    (now : p.ReadsAgree a b)
    (fa : ∀ r i, p.OutsideOriginal r i → a.mem r i = s.mem r i)
    (fb : ∀ r i, p.OutsideCandidate r i → b.mem r i = t.mem r i) :
    ReadsAgree (p::pairs) a b := by
  intro q present
  rcases List.mem_cons.mp present with rfl|earlier
  · exact now
  · intro i inRegion
    have oldA : q.original ≠ p.original := fun eq=>noOriginal (List.mem_map.mpr ⟨q,earlier,eq⟩)
    have oldB : q.candidate ≠ p.candidate := fun eq=>noCandidate (List.mem_map.mpr ⟨q,earlier,eq⟩)
    rw [fa _ _ (Or.inl oldA),fb _ _ (Or.inl oldB)]
    exact prior q earlier i inRegion

theorem prepend_frame_original {α : Type} (p : RegionPair) (pairs : List RegionPair)
    (s t u : State α) (before : FrameOriginal pairs s t)
    (single : ∀ r i, p.OutsideOriginal r i → u.mem r i=t.mem r i) :
    FrameOriginal (p::pairs) s u := by
  intro r i outside
  exact (single r i (outside p (by simp))).trans
    (before r i (fun q h=>outside q (List.mem_cons_of_mem _ h)))

theorem prepend_frame_candidate {α : Type} (p : RegionPair) (pairs : List RegionPair)
    (s t u : State α) (before : FrameCandidate pairs s t)
    (single : ∀ r i, p.OutsideCandidate r i → u.mem r i=t.mem r i) :
    FrameCandidate (p::pairs) s u := by
  intro r i outside
  exact (single r i (outside p (by simp))).trans
    (before r i (fun q h=>outside q (List.mem_cons_of_mem _ h)))

#axiomsClean prepend
#axiomsClean prepend_frame_original
#axiomsClean prepend_frame_candidate
end
end VeriTile.Triton.FP.FA4NativeNorm
