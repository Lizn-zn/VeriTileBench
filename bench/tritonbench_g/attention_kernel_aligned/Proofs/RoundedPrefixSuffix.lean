import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedStatementProjection
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 5000000
/-- Proof projection of the compiled prefix only; the exact source equalities
 below check that the public kernel is unchanged. -/
def prefixHalf (p : Parameters) : List ComputeStmt :=
[ComputeStmt.assign TileDType.nat [] "start_m" (ComputeExpr.alg (Op.programId 0)),
    ComputeStmt.assign TileDType.nat [] "off_hz" (ComputeExpr.alg (Op.programId 1)),
    ComputeStmt.assign TileDType.nat [] "off_b"
      (ComputeExpr.alg
        (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_hz") (Op.constNat p.heads))),
    ComputeStmt.assign TileDType.nat [] "off_h"
      (ComputeExpr.alg (Op.mod IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_hz") (Op.constNat p.heads))),
    ComputeStmt.assign TileDType.nat [] "q_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.qBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.qHeadStride)))),
    ComputeStmt.assign TileDType.nat [] "k_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.kBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.kHeadStride)))),
    ComputeStmt.assign TileDType.nat [] "v_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.vBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.vHeadStride)))),
    ComputeStmt.assign TileDType.nat [] "o_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.outBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.outHeadStride)))),
    ComputeStmt.assign TileDType.blockPtr [p.blockM, p.head] "Q_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDynOffsets p.q (Op.ref TileDType.nat [] "q_offset") [p.length, p.head] [p.blockM, p.head] [p.qRowStride, p.qColStride]
          [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM),
            Op.constNat 0])),
    ComputeStmt.assign TileDType.blockPtr [p.head, p.blockN] "K_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDyn p.k (Op.ref TileDType.nat [] "k_offset") [p.head, p.length] [p.head, p.blockN] [p.kDimStride, p.kSeqStride] [0, 0])),
    ComputeStmt.assign TileDType.blockPtr [p.blockN, p.head] "V_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDyn p.v (Op.ref TileDType.nat [] "v_offset") [p.length, p.head] [p.blockN, p.head] [p.vSeqStride, p.vDimStride] [0, 0])),
    ComputeStmt.assign TileDType.real [p.blockM] "m_i"
      (ComputeExpr.compute
        (ComputeOp.alg ComputeDType.fp32
          (Op.add NumericDType.real Broadcast.scalarR (Op.full [p.blockM] (Op.const (0 : ℝ))) Op.negInf))),
    ComputeStmt.assign TileDType.real [p.blockM] "l_i"
      (ComputeExpr.compute (ComputeOp.full [p.blockM] (ComputeOp.alg ComputeDType.fp32 (Op.const (0 : ℝ))))),
    ComputeStmt.assign TileDType.real [p.blockM, p.head] "acc"
      (ComputeExpr.compute (ComputeOp.full [p.blockM, p.head] (ComputeOp.alg ComputeDType.fp32 (Op.const (0 : ℝ))))),
    ComputeStmt.assign TileDType.real [] "qk_scale"
      (ComputeExpr.compute
        (ComputeOp.alg ComputeDType.fp32
          (Op.mul NumericDType.real Broadcast.nil (Op.const p.scale)
            (Op.const
              (1.44269504 : ℝ))))),
    ComputeStmt.assign TileDType.fp16 [p.blockM, p.head] "q"
      (ComputeExpr.alg
        (Op.load TileDType.fp16 (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.blockM, p.head] "Q_block_ptr") [0, 1])
          MaskOpt.none)),
    ComputeStmt.assign TileDType.fp16 [p.blockM, p.head] "q"
      (ComputeExpr.alg
        (Op.castFloat FloatDType.real FloatDType.fp16
          (Op.withPrecision FloatDType.real IndexComputePrecision.fp32
            (Op.mul NumericDType.real Broadcast.scalarR
              (Op.castFloat FloatDType.fp16 FloatDType.real (Op.ref TileDType.fp16 [p.blockM, p.head] "q"))
              (Op.ref TileDType.real [] "qk_scale"))))),
    ComputeStmt.assign TileDType.nat [] "lo" (ComputeExpr.alg (Op.constNat 0)),
    ComputeStmt.assign TileDType.nat [] "hi"
      (ComputeExpr.alg (Op.add NumericDType.nat Broadcast.nil (Op.constNat p.length) (Op.constNat 0))),
    ComputeStmt.assign TileDType.nat [p.blockM] "b_ptr_offsets_m" (ComputeExpr.alg (Op.arange p.blockM)),
    ComputeStmt.assign TileDType.nat [] "b_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.biasBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.biasHeadStride)))),
    ComputeStmt.assign TileDType.nat [p.blockN] "b_ptr_offsets_n_1"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.scalarR
          (Op.mod IntegralDType.nat Broadcast.scalarR (Op.arange p.blockN) (Op.constNat p.biasLast)) (Op.constNat p.biasLast))),
    ComputeStmt.assign TileDType.fp16 [p.blockM, p.blockN] "b1"
      (ComputeExpr.alg
        (Op.load TileDType.fp16
          (MemAccess.region { name := p.bias.name }
            (Op.add NumericDType.nat Broadcast.nil.consL.consR
              (Op.add NumericDType.nat Broadcast.scalarL (Op.ref TileDType.nat [] "b_offset")
                (Op.expandDim ⟨1, by change 1 < 2; decide⟩
                  (Op.mul NumericDType.nat Broadcast.scalarR
                    (Op.add NumericDType.nat Broadcast.scalarL
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM))
                      (Op.ref TileDType.nat [p.blockM] "b_ptr_offsets_m"))
                    (Op.constNat p.biasRowStride))))
              (Op.expandDim ⟨0, by simp⟩ (Op.ref TileDType.nat [p.blockN] "b_ptr_offsets_n_1"))))
          (MaskOpt.maskOther
            (Op.remap [p.blockM, p.blockN] (fun x => (x.1, ⟨0, by simp⟩, PUnit.unit))
              (Op.lt ComparableDType.nat Broadcast.scalarR
                (Op.expandDim ⟨1, by change 1 < 2; decide⟩
                  (Op.add NumericDType.nat Broadcast.scalarL
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM))
                    (Op.ref TileDType.nat [p.blockM] "b_ptr_offsets_m")))
                (Op.constNat p.length)))
            ((Op.castFloat FloatDType.real FloatDType.fp16 (Op.const (0 : ℝ))).broadcast [p.blockM, p.blockN]))))]
theorem prefixHalf_eq (p : Parameters) : prefixCode Bool.false p = prefixHalf p := rfl
def suffixHalf (p : Parameters) : List ComputeStmt :=
[ComputeStmt.assign TileDType.real [p.blockM, p.head] "acc"
      (ComputeExpr.compute
        (ComputeOp.alg ComputeDType.fp32
          (Op.div NumericDType.real Broadcast.nil.consR.consSame (Op.ref TileDType.real [p.blockM, p.head] "acc")
            (Op.expandDim ⟨1, by change 1 < 2; decide⟩ (Op.ref TileDType.real [p.blockM] "l_i"))))),
    ComputeStmt.assign TileDType.blockPtr [p.blockM, p.head] "O_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDynOffsets p.output (Op.ref TileDType.nat [] "o_offset") [p.length, p.head] [p.blockM, p.head] [p.outRowStride, p.outColStride]
          [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM),
            Op.constNat 0])),
    ComputeStmt.store TileDType.fp16 [p.blockM, p.head]
      (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.blockM, p.head] "O_block_ptr") [0, 1])
      (ComputeExpr.alg
        (Op.castFloat FloatDType.real FloatDType.fp16
          (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref TileDType.real [p.blockM, p.head] "acc"))))
      MaskOpt.none]
theorem suffixHalf_eq (p : Parameters) : suffix Bool.false p = suffixHalf p := rfl
def prefixBfloat (p : Parameters) : List ComputeStmt :=
[ComputeStmt.assign TileDType.nat [] "start_m" (ComputeExpr.alg (Op.programId 0)),
    ComputeStmt.assign TileDType.nat [] "off_hz" (ComputeExpr.alg (Op.programId 1)),
    ComputeStmt.assign TileDType.nat [] "off_b"
      (ComputeExpr.alg
        (Op.floorDiv IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_hz") (Op.constNat p.heads))),
    ComputeStmt.assign TileDType.nat [] "off_h"
      (ComputeExpr.alg (Op.mod IntegralDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_hz") (Op.constNat p.heads))),
    ComputeStmt.assign TileDType.nat [] "q_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.qBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.qHeadStride)))),
    ComputeStmt.assign TileDType.nat [] "k_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.kBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.kHeadStride)))),
    ComputeStmt.assign TileDType.nat [] "v_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.vBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.vHeadStride)))),
    ComputeStmt.assign TileDType.nat [] "o_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.outBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.outHeadStride)))),
    ComputeStmt.assign TileDType.blockPtr [p.blockM, p.head] "Q_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDynOffsets p.q (Op.ref TileDType.nat [] "q_offset") [p.length, p.head] [p.blockM, p.head] [p.qRowStride, p.qColStride]
          [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM),
            Op.constNat 0])),
    ComputeStmt.assign TileDType.blockPtr [p.head, p.blockN] "K_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDyn p.k (Op.ref TileDType.nat [] "k_offset") [p.head, p.length] [p.head, p.blockN] [p.kDimStride, p.kSeqStride] [0, 0])),
    ComputeStmt.assign TileDType.blockPtr [p.blockN, p.head] "V_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDyn p.v (Op.ref TileDType.nat [] "v_offset") [p.length, p.head] [p.blockN, p.head] [p.vSeqStride, p.vDimStride] [0, 0])),
    ComputeStmt.assign TileDType.real [p.blockM] "m_i"
      (ComputeExpr.compute
        (ComputeOp.alg ComputeDType.fp32
          (Op.add NumericDType.real Broadcast.scalarR (Op.full [p.blockM] (Op.const (0 : ℝ))) Op.negInf))),
    ComputeStmt.assign TileDType.real [p.blockM] "l_i"
      (ComputeExpr.compute (ComputeOp.full [p.blockM] (ComputeOp.alg ComputeDType.fp32 (Op.const (0 : ℝ))))),
    ComputeStmt.assign TileDType.real [p.blockM, p.head] "acc"
      (ComputeExpr.compute (ComputeOp.full [p.blockM, p.head] (ComputeOp.alg ComputeDType.fp32 (Op.const (0 : ℝ))))),
    ComputeStmt.assign TileDType.real [] "qk_scale"
      (ComputeExpr.compute
        (ComputeOp.alg ComputeDType.fp32
          (Op.mul NumericDType.real Broadcast.nil (Op.const p.scale)
            (Op.const
              (1.44269504 : ℝ))))),
    ComputeStmt.assign TileDType.bf16 [p.blockM, p.head] "q"
      (ComputeExpr.alg
        (Op.load TileDType.bf16 (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.blockM, p.head] "Q_block_ptr") [0, 1])
          MaskOpt.none)),
    ComputeStmt.assign TileDType.bf16 [p.blockM, p.head] "q"
      (ComputeExpr.alg
        (Op.castFloat FloatDType.real FloatDType.bf16
          (Op.withPrecision FloatDType.real IndexComputePrecision.fp32
            (Op.mul NumericDType.real Broadcast.scalarR
              (Op.castFloat FloatDType.bf16 FloatDType.real (Op.ref TileDType.bf16 [p.blockM, p.head] "q"))
              (Op.ref TileDType.real [] "qk_scale"))))),
    ComputeStmt.assign TileDType.nat [] "lo" (ComputeExpr.alg (Op.constNat 0)),
    ComputeStmt.assign TileDType.nat [] "hi"
      (ComputeExpr.alg (Op.add NumericDType.nat Broadcast.nil (Op.constNat p.length) (Op.constNat 0))),
    ComputeStmt.assign TileDType.nat [p.blockM] "b_ptr_offsets_m" (ComputeExpr.alg (Op.arange p.blockM)),
    ComputeStmt.assign TileDType.nat [] "b_offset"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.nil
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_b") (Op.constNat p.biasBatchStride))
          (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "off_h") (Op.constNat p.biasHeadStride)))),
    ComputeStmt.assign TileDType.nat [p.blockN] "b_ptr_offsets_n_1"
      (ComputeExpr.alg
        (Op.add NumericDType.nat Broadcast.scalarR
          (Op.mod IntegralDType.nat Broadcast.scalarR (Op.arange p.blockN) (Op.constNat p.biasLast)) (Op.constNat p.biasLast))),
    ComputeStmt.assign TileDType.bf16 [p.blockM, p.blockN] "b1"
      (ComputeExpr.alg
        (Op.load TileDType.bf16
          (MemAccess.region { name := p.bias.name }
            (Op.add NumericDType.nat Broadcast.nil.consL.consR
              (Op.add NumericDType.nat Broadcast.scalarL (Op.ref TileDType.nat [] "b_offset")
                (Op.expandDim ⟨1, by change 1 < 2; decide⟩
                  (Op.mul NumericDType.nat Broadcast.scalarR
                    (Op.add NumericDType.nat Broadcast.scalarL
                      (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM))
                      (Op.ref TileDType.nat [p.blockM] "b_ptr_offsets_m"))
                    (Op.constNat p.biasRowStride))))
              (Op.expandDim ⟨0, by simp⟩ (Op.ref TileDType.nat [p.blockN] "b_ptr_offsets_n_1"))))
          (MaskOpt.maskOther
            (Op.remap [p.blockM, p.blockN] (fun x => (x.1, ⟨0, by simp⟩, PUnit.unit))
              (Op.lt ComparableDType.nat Broadcast.scalarR
                (Op.expandDim ⟨1, by change 1 < 2; decide⟩
                  (Op.add NumericDType.nat Broadcast.scalarL
                    (Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM))
                    (Op.ref TileDType.nat [p.blockM] "b_ptr_offsets_m")))
                (Op.constNat p.length)))
            ((Op.castFloat FloatDType.real FloatDType.bf16 (Op.const (0 : ℝ))).broadcast [p.blockM, p.blockN]))))]
theorem prefixBfloat_eq (p : Parameters) : prefixCode Bool.true p = prefixBfloat p := rfl
def suffixBfloat (p : Parameters) : List ComputeStmt :=
[ComputeStmt.assign TileDType.real [p.blockM, p.head] "acc"
      (ComputeExpr.compute
        (ComputeOp.alg ComputeDType.fp32
          (Op.div NumericDType.real Broadcast.nil.consR.consSame (Op.ref TileDType.real [p.blockM, p.head] "acc")
            (Op.expandDim ⟨1, by change 1 < 2; decide⟩ (Op.ref TileDType.real [p.blockM] "l_i"))))),
    ComputeStmt.assign TileDType.blockPtr [p.blockM, p.head] "O_block_ptr"
      (ComputeExpr.alg
        (Op.makeBlockPtrDynOffsets p.output (Op.ref TileDType.nat [] "o_offset") [p.length, p.head] [p.blockM, p.head] [p.outRowStride, p.outColStride]
          [Op.mul NumericDType.nat Broadcast.nil (Op.ref TileDType.nat [] "start_m") (Op.constNat p.blockM),
            Op.constNat 0])),
    ComputeStmt.store TileDType.bf16 [p.blockM, p.head]
      (MemAccess.blockPtr (Op.ref TileDType.blockPtr [p.blockM, p.head] "O_block_ptr") [0, 1])
      (ComputeExpr.alg
        (Op.castFloat FloatDType.real FloatDType.bf16
          (Op.withPrecision FloatDType.real IndexComputePrecision.fp32 (Op.ref TileDType.real [p.blockM, p.head] "acc"))))
      MaskOpt.none]
theorem suffixBfloat_eq (p : Parameters) : suffix Bool.true p = suffixBfloat p := rfl
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
