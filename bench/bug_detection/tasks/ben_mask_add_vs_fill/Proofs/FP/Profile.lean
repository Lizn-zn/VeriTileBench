import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.GenericStages
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.Words
import bench.support.FP.Lemmas.MaskFill.Profile
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

theorem cast_real (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).cast p .real .real a=a := rfl
theorem cast_narrow (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).cast p .real .bf16 a=value16 (FP.cast .bf16 .ieeeValue a.2) := rfl
theorem cast_widen (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).cast p .bf16 .real a=value32 (FP.cast .fp32 .ieeeValue a.1) := rfl
theorem add_value (rest : Algebra Carrier) (p : Option ComputeDType) (a b : Carrier) :
    (model rest).binary p .real .add a b=value32 (FP.add .ieeeValue a.2 b.2) := rfl
theorem mul_value (rest : Algebra Carrier) (p : Option ComputeDType) (a b : Carrier) :
    (model rest).binary p .real .mul a b=value32 (FP.mul .ieeeValue a.2 b.2) := rfl
theorem sub_value (rest : Algebra Carrier) (p : Option ComputeDType) (a b : Carrier) :
    (model rest).binary p .real .sub a b=value32 (FP.sub .ieeeValue a.2 b.2) := rfl
theorem div_value (rest : Algebra Carrier) (p : Option ComputeDType) (a b : Carrier) :
    (model rest).binary p .real .div a b=value32 (FP.div .ieeeValue a.2 b.2) := rfl
theorem exp_value (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).unary p .exp a=value32 (FP.ExponentialExact.tlExp (expResidual rest) a.2) := rfl
#axiomsClean cast_real
#axiomsClean cast_narrow
#axiomsClean cast_widen
#axiomsClean add_value
#axiomsClean mul_value
#axiomsClean sub_value
#axiomsClean div_value
#axiomsClean exp_value
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph

