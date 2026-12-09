import bench.support.FP.Lemmas.RotaryPair.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.RotaryAngle
open VeriTile Triton
noncomputable section
set_option maxHeartbeats 6000000

def newThetaBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(1000000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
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

def narrowFrequencyBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    frequency = frequency.to(tl.bfloat16).to(tl.float32)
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

def halfAngleBody (rows sequence : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(128))
    position = r % $(sequence)
    channel = j % $(64)
    frequency = tl.extra.cuda.libdevice.pow(10000.0, -2.0 * tl.toReal(channel).to(tl.float64) / 128.0)
    frequency = frequency.to(tl.float32)
    angle = (tl.toReal(position[:, None] + $(0)).to(tl.float32) * frequency[None, :]).to(tl.float16).to(tl.float32)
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

inductive Variant where
  | reference | newTheta | narrowFrequency | halfAngle

def source (v : Variant) (rows sequence : Nat) : ComputeKernel :=
  match v with
  | .reference => RotaryPair.referenceBody rows sequence
  | .newTheta => newThetaBody rows sequence
  | .narrowFrequency => narrowFrequencyBody rows sequence
  | .halfAngle => halfAngleBody rows sequence

end
end VeriTile.Triton.FP.RotaryAngle

