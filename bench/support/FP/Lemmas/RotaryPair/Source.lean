import VeriTile.Triton.DSL

namespace VeriTile.Triton.FP.RotaryPair
open VeriTile Triton
noncomputable section
set_option maxHeartbeats 5000000

def referenceBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(0)).to(tl.float32) * frequency[None, :]).to(tl.float32).to(tl.float32)
    co = tl.cos(angle).to(tl.bfloat16)
    si = tl.sin(angle).to(tl.bfloat16)
    x = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.bfloat16)
    pair = tl.where(j < $(64), j + $(64), j - $(64))
    z = tl.load($(q_ptr) + r[:, None] * $(128) + pair[None, :], dtype=tl.bfloat16)
    z = z.to(tl.bfloat16)
    z = tl.where(j < $(64), -z, z)
    y = x * co + z * si
    y = y.to(tl.bfloat16)
    original = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    y = tl.where(j[None, :] < $(128), y, original)
    tl.store($(out_ptr) + r[:, None] * $(128) + j[None, :], y)
  }

def widenedBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(0)).to(tl.float32) * frequency[None, :]).to(tl.float32).to(tl.float32)
    co = tl.cos(angle).to(tl.float32)
    si = tl.sin(angle).to(tl.float32)
    x = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.float32)
    pair = tl.where(j < $(64), j + $(64), j - $(64))
    z = tl.load($(q_ptr) + r[:, None] * $(128) + pair[None, :], dtype=tl.bfloat16)
    z = z.to(tl.float32)
    z = tl.where(j < $(64), -z, z)
    y = x * co + z * si
    y = y.to(tl.bfloat16)
    original = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    y = tl.where(j[None, :] < $(128), y, original)
    tl.store($(out_ptr) + r[:, None] * $(128) + j[None, :], y)
  }

def shiftedBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(1)).to(tl.float32) * frequency[None, :]).to(tl.float32).to(tl.float32)
    co = tl.cos(angle).to(tl.bfloat16)
    si = tl.sin(angle).to(tl.bfloat16)
    x = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.bfloat16)
    pair = tl.where(j < $(64), j + $(64), j - $(64))
    z = tl.load($(q_ptr) + r[:, None] * $(128) + pair[None, :], dtype=tl.bfloat16)
    z = z.to(tl.bfloat16)
    z = tl.where(j < $(64), -z, z)
    y = x * co + z * si
    y = y.to(tl.bfloat16)
    original = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    y = tl.where(j[None, :] < $(128), y, original)
    tl.store($(out_ptr) + r[:, None] * $(128) + j[None, :], y)
  }

def interleavedBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j // $(2)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(0)).to(tl.float32) * frequency[None, :]).to(tl.float32).to(tl.float32)
    co = tl.cos(angle).to(tl.float32)
    si = tl.sin(angle).to(tl.float32)
    x = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.float32)
    pair = tl.where(j % $(2) == $(0), j + $(1), j - $(1))
    z = tl.load($(q_ptr) + r[:, None] * $(128) + pair[None, :], dtype=tl.bfloat16)
    z = z.to(tl.float32)
    z = tl.where(j % $(2) == $(0), -z, z)
    y = x * co + z * si
    y = y.to(tl.bfloat16)
    original = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    y = tl.where(j[None, :] < $(128), y, original)
    tl.store($(out_ptr) + r[:, None] * $(128) + j[None, :], y)
  }

def partialBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(16)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 32.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(0)).to(tl.float32) * frequency[None, :]).to(tl.float32).to(tl.float32)
    co = tl.cos(angle).to(tl.bfloat16)
    si = tl.sin(angle).to(tl.bfloat16)
    x = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.bfloat16)
    pair = tl.where(j < $(16), j + $(16), j - $(16))
    z = tl.load($(q_ptr) + r[:, None] * $(128) + pair[None, :], dtype=tl.bfloat16)
    z = z.to(tl.bfloat16)
    z = tl.where(j < $(16), -z, z)
    y = x * co + z * si
    y = y.to(tl.bfloat16)
    original = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    y = tl.where(j[None, :] < $(32), y, original)
    tl.store($(out_ptr) + r[:, None] * $(128) + j[None, :], y)
  }

def bfAngleBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(0)).to(tl.float32) * frequency[None, :]).to(tl.bfloat16).to(tl.float32)
    co = tl.cos(angle).to(tl.float32)
    si = tl.sin(angle).to(tl.float32)
    x = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.float32)
    pair = tl.where(j < $(64), j + $(64), j - $(64))
    z = tl.load($(q_ptr) + r[:, None] * $(128) + pair[None, :], dtype=tl.bfloat16)
    z = z.to(tl.float32)
    z = tl.where(j < $(64), -z, z)
    y = x * co + z * si
    y = y.to(tl.bfloat16)
    original = tl.load($(q_ptr) + r[:, None] * $(128) + j[None, :], dtype=tl.bfloat16)
    y = tl.where(j[None, :] < $(128), y, original)
    tl.store($(out_ptr) + r[:, None] * $(128) + j[None, :], y)
  }

inductive Variant where
  | reference | widened | shifted | interleaved | partialWidth | bfAngle

def source (v : Variant) (rows sequence : Nat) : ComputeKernel :=
  match v with
  | .reference => referenceBody rows sequence
  | .widened => widenedBody rows sequence
  | .shifted => shiftedBody rows sequence
  | .interleaved => interleavedBody rows sequence
  | .partialWidth => partialBody rows sequence
  | .bfAngle => bfAngleBody rows sequence

end
end VeriTile.Triton.FP.RotaryPair
