import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit
namespace VeriTile.Triton.FP.MoEPacked
open VeriTile Triton
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 21000000

def originalTemplate (tokens count : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let router_ptr : RegionName := "router"
  let gate_ptr : RegionName := "gate"
  let up_ptr : RegionName := "up"
  let down_ptr : RegionName := "down"
  let shared_gate_ptr : RegionName := "shared_gate"
  let shared_up_ptr : RegionName := "shared_up"
  let shared_down_ptr : RegionName := "shared_down"
  let out_ptr : RegionName := "out"
  let route_index_ptr : RegionName := "route_index"
  let route_score_ptr : RegionName := "route_score"
  let route_prob_ptr : RegionName := "route_prob"
  let packed_token_ptr : RegionName := "packed_token"
  let packed_weight_ptr : RegionName := "packed_weight"
  triton {
    t = tl.arange($(tokens))
    h = tl.arange($(2048))
    e = tl.arange($(128))
    j = tl.arange($(6))
    k = tl.arange($(640))
    x = tl.load($(x_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    router = tl.load($(router_ptr) + e[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    logits = tl.dot(x.to(tl.bfloat16), router.to(tl.bfloat16)).to(tl.bfloat16)
    logits = logits.to(tl.float32)
    scores = tl.sigmoid(logits)
    remaining = scores
    for slot in range($(6)) {
      index = tl.argmax(remaining, axis=1)
      top = tl.max(remaining, axis=1)
      tl.store($(route_index_ptr) + t * $(6) + slot, index)
      tl.store($(route_score_ptr) + t * $(6) + slot, top)
      remaining = tl.where(e[None, :] == index[:, None], -inf, remaining)
    }
    top = tl.load($(route_score_ptr) + t[:, None] * $(6) + j[None, :], dtype=tl.float32)
    top = top / (tl.sum(top, axis=1, keep_dims=true) + 0.00000000000000000001)
    prob = top * 2.826
    tl.store($(route_prob_ptr) + t[:, None] * $(6) + j[None, :], prob)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], tl.zeros([$(tokens), $(2048)], dtype=tl.bfloat16))
    for expert in range($(128)) {
      count = $(0)
      for token in range($(tokens)) {
        active = false
        weight = tl.full([], 0.0, dtype=tl.float32)
        for slot in range($(6)) {
          route = tl.load($(route_index_ptr) + token * $(6) + slot, dtype=tl.uint32)
          prob = tl.load($(route_prob_ptr) + token * $(6) + slot, dtype=tl.float32)
          selected = route == expert
          active = active | selected
          weight = tl.where(selected, prob, weight)
        }
        if active {
          tl.store($(packed_token_ptr) + count, token)
          tl.store($(packed_weight_ptr) + count, weight)
          count = count + $(1)
        }
      }
      if count == $(1) {
        rr = tl.arange($(count))
        tokens = tl.load($(packed_token_ptr) + rr, dtype=tl.uint32)
        weight = tl.load($(packed_weight_ptr) + rr[:, None], dtype=tl.float32)
        xin = tl.load($(x_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        wg = tl.load($(gate_ptr) + expert * $(1310720) + k[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
        wu = tl.load($(up_ptr) + expert * $(1310720) + k[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
        g = tl.dot(xin, wg).to(tl.bfloat16)
        u = tl.dot(xin, wu).to(tl.bfloat16)
        a = silu(g).to(tl.bfloat16)
        act = (a * u).to(tl.bfloat16)
        wd = tl.load($(down_ptr) + expert * $(1310720) + h[None, :] * $(640) + k[:, None], dtype=tl.bfloat16)
        y = tl.dot(act, wd).to(tl.bfloat16)
        y = (y * weight).to(tl.bfloat16)
        out = tl.load($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        tl.store($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], (out + y).to(tl.bfloat16))
      }
    }
    s = tl.arange($(512))
    sg = tl.load($(shared_gate_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    su = tl.load($(shared_up_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    sd = tl.load($(shared_down_ptr) + h[None, :] * $(512) + s[:, None], dtype=tl.bfloat16)
    g = tl.dot(x, sg).to(tl.bfloat16)
    u = tl.dot(x, su).to(tl.bfloat16)
    a = silu(g).to(tl.bfloat16)
    a = (a * u).to(tl.bfloat16)
    shared = tl.dot(a, sd).to(tl.bfloat16)
    out = tl.load($(out_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], (out + shared).to(tl.bfloat16))
  }

def originalSingleton (tokens : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let router_ptr : RegionName := "router"
  let gate_ptr : RegionName := "gate"
  let up_ptr : RegionName := "up"
  let down_ptr : RegionName := "down"
  let shared_gate_ptr : RegionName := "shared_gate"
  let shared_up_ptr : RegionName := "shared_up"
  let shared_down_ptr : RegionName := "shared_down"
  let out_ptr : RegionName := "out"
  let route_index_ptr : RegionName := "route_index"
  let route_score_ptr : RegionName := "route_score"
  let route_prob_ptr : RegionName := "route_prob"
  let packed_token_ptr : RegionName := "packed_token"
  let packed_weight_ptr : RegionName := "packed_weight"
  triton {
    t = tl.arange($(tokens))
    h = tl.arange($(2048))
    e = tl.arange($(128))
    j = tl.arange($(6))
    k = tl.arange($(640))
    x = tl.load($(x_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    router = tl.load($(router_ptr) + e[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    logits = tl.dot(x.to(tl.bfloat16), router.to(tl.bfloat16)).to(tl.bfloat16)
    logits = logits.to(tl.float32)
    scores = tl.sigmoid(logits)
    remaining = scores
    for slot in range($(6)) {
      index = tl.argmax(remaining, axis=1)
      top = tl.max(remaining, axis=1)
      tl.store($(route_index_ptr) + t * $(6) + slot, index)
      tl.store($(route_score_ptr) + t * $(6) + slot, top)
      remaining = tl.where(e[None, :] == index[:, None], -inf, remaining)
    }
    top = tl.load($(route_score_ptr) + t[:, None] * $(6) + j[None, :], dtype=tl.float32)
    top = top / (tl.sum(top, axis=1, keep_dims=true) + 0.00000000000000000001)
    prob = top * 2.826
    tl.store($(route_prob_ptr) + t[:, None] * $(6) + j[None, :], prob)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], tl.zeros([$(tokens), $(2048)], dtype=tl.bfloat16))
    for expert in range($(128)) {
      count = $(0)
      for token in range($(tokens)) {
        active = false
        weight = tl.full([], 0.0, dtype=tl.float32)
        for slot in range($(6)) {
          route = tl.load($(route_index_ptr) + token * $(6) + slot, dtype=tl.uint32)
          prob = tl.load($(route_prob_ptr) + token * $(6) + slot, dtype=tl.float32)
          selected = route == expert
          active = active | selected
          weight = tl.where(selected, prob, weight)
        }
        if active {
          tl.store($(packed_token_ptr) + count, token)
          tl.store($(packed_weight_ptr) + count, weight)
          count = count + $(1)
        }
      }
      if count == $(1) {
        rr = tl.arange($(1))
        tokens = tl.load($(packed_token_ptr) + rr, dtype=tl.uint32)
        weight = tl.load($(packed_weight_ptr) + rr[:, None], dtype=tl.float32)
        xin = tl.load($(x_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        wg = tl.load($(gate_ptr) + expert * $(1310720) + k[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
        wu = tl.load($(up_ptr) + expert * $(1310720) + k[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
        g = tl.dot(xin, wg).to(tl.bfloat16)
        u = tl.dot(xin, wu).to(tl.bfloat16)
        a = silu(g).to(tl.bfloat16)
        act = (a * u).to(tl.bfloat16)
        wd = tl.load($(down_ptr) + expert * $(1310720) + h[None, :] * $(640) + k[:, None], dtype=tl.bfloat16)
        y = tl.dot(act, wd).to(tl.bfloat16)
        y = (y * weight).to(tl.bfloat16)
        out = tl.load($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        tl.store($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], (out + y).to(tl.bfloat16))
      }
    }
    s = tl.arange($(512))
    sg = tl.load($(shared_gate_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    su = tl.load($(shared_up_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    sd = tl.load($(shared_down_ptr) + h[None, :] * $(512) + s[:, None], dtype=tl.bfloat16)
    g = tl.dot(x, sg).to(tl.bfloat16)
    u = tl.dot(x, su).to(tl.bfloat16)
    a = silu(g).to(tl.bfloat16)
    a = (a * u).to(tl.bfloat16)
    shared = tl.dot(a, sd).to(tl.bfloat16)
    out = tl.load($(out_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], (out + shared).to(tl.bfloat16))
  }

def candidateTemplate (tokens count : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let router_ptr : RegionName := "router"
  let gate_ptr : RegionName := "gate"
  let up_ptr : RegionName := "up"
  let down_ptr : RegionName := "down"
  let shared_gate_ptr : RegionName := "shared_gate"
  let shared_up_ptr : RegionName := "shared_up"
  let shared_down_ptr : RegionName := "shared_down"
  let out_ptr : RegionName := "out"
  let route_index_ptr : RegionName := "route_index"
  let route_score_ptr : RegionName := "route_score"
  let route_prob_ptr : RegionName := "route_prob"
  let packed_token_ptr : RegionName := "packed_token"
  let packed_weight_ptr : RegionName := "packed_weight"
  triton {
    t = tl.arange($(tokens))
    h = tl.arange($(2048))
    e = tl.arange($(128))
    j = tl.arange($(6))
    k = tl.arange($(640))
    x = tl.load($(x_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    router = tl.load($(router_ptr) + e[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    logits = tl.dot(x.to(tl.bfloat16), router.to(tl.bfloat16)).to(tl.bfloat16)
    logits = logits.to(tl.float32)
    scores = tl.sigmoid(logits)
    remaining = scores
    for slot in range($(6)) {
      index = tl.argmax(remaining, axis=1)
      top = tl.max(remaining, axis=1)
      tl.store($(route_index_ptr) + t * $(6) + slot, index)
      tl.store($(route_score_ptr) + t * $(6) + slot, top)
      remaining = tl.where(e[None, :] == index[:, None], -inf, remaining)
    }
    top = tl.load($(route_score_ptr) + t[:, None] * $(6) + j[None, :], dtype=tl.float32)
    top = top / (tl.sum(top, axis=1, keep_dims=true) + 0.00000000000000000001)
    prob = top * 2.826
    tl.store($(route_prob_ptr) + t[:, None] * $(6) + j[None, :], prob)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], tl.zeros([$(tokens), $(2048)], dtype=tl.bfloat16))
    for expert in range($(128)) {
      count = $(0)
      for token in range($(tokens)) {
        active = false
        weight = tl.full([], 0.0, dtype=tl.float32)
        for slot in range($(6)) {
          route = tl.load($(route_index_ptr) + token * $(6) + slot, dtype=tl.uint32)
          prob = tl.load($(route_prob_ptr) + token * $(6) + slot, dtype=tl.float32)
          selected = route == expert
          active = active | selected
          weight = tl.where(selected, prob, weight)
        }
        if active {
          tl.store($(packed_token_ptr) + count, token)
          tl.store($(packed_weight_ptr) + count, weight)
          count = count + $(1)
        }
      }
      if count == $(1) {
        rr = tl.arange($(count))
        tokens = tl.load($(packed_token_ptr) + rr, dtype=tl.uint32)
        weight = tl.load($(packed_weight_ptr) + rr[:, None], dtype=tl.float32)
        xin = tl.load($(x_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        pk = tl.arange($(1280))
        wg = tl.load($(gate_ptr) + expert * $(1310720) + pk[None, :] * $(2048) + h[:, None], mask=pk[None, :] < $(640), other=0, dtype=tl.bfloat16)
        wu = tl.load($(up_ptr) + expert * $(1310720) + (pk[None, :] - $(640)) * $(2048) + h[:, None], mask=pk[None, :] >= $(640), other=0, dtype=tl.bfloat16)
        wp = tl.where(pk[None, :] < $(640), wg, wu)
        gu = tl.dot(xin, wp).to(tl.bfloat16)
        gu = tl.trans(tl.reshape(gu, [$(count), $(2), $(640)]))
        g = tl.split(gu, 0)
        u = tl.split(gu, 1)
        a = silu(g).to(tl.bfloat16)
        act = (a * u).to(tl.bfloat16)
        act = (act * weight).to(tl.bfloat16)
        wd = tl.load($(down_ptr) + expert * $(1310720) + h[None, :] * $(640) + k[:, None], dtype=tl.bfloat16)
        y = tl.dot(act, wd).to(tl.bfloat16)
        out = tl.load($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        tl.store($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], (out + y).to(tl.bfloat16))
      }
    }
    s = tl.arange($(512))
    sg = tl.load($(shared_gate_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    su = tl.load($(shared_up_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    sd = tl.load($(shared_down_ptr) + h[None, :] * $(512) + s[:, None], dtype=tl.bfloat16)
    g = tl.dot(x, sg).to(tl.bfloat16)
    u = tl.dot(x, su).to(tl.bfloat16)
    a = silu(g).to(tl.bfloat16)
    a = (a * u).to(tl.bfloat16)
    shared = tl.dot(a, sd).to(tl.bfloat16)
    out = tl.load($(out_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], (out + shared).to(tl.bfloat16))
  }

def candidateSingleton (tokens : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let router_ptr : RegionName := "router"
  let gate_ptr : RegionName := "gate"
  let up_ptr : RegionName := "up"
  let down_ptr : RegionName := "down"
  let shared_gate_ptr : RegionName := "shared_gate"
  let shared_up_ptr : RegionName := "shared_up"
  let shared_down_ptr : RegionName := "shared_down"
  let out_ptr : RegionName := "out"
  let route_index_ptr : RegionName := "route_index"
  let route_score_ptr : RegionName := "route_score"
  let route_prob_ptr : RegionName := "route_prob"
  let packed_token_ptr : RegionName := "packed_token"
  let packed_weight_ptr : RegionName := "packed_weight"
  triton {
    t = tl.arange($(tokens))
    h = tl.arange($(2048))
    e = tl.arange($(128))
    j = tl.arange($(6))
    k = tl.arange($(640))
    x = tl.load($(x_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    router = tl.load($(router_ptr) + e[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    logits = tl.dot(x.to(tl.bfloat16), router.to(tl.bfloat16)).to(tl.bfloat16)
    logits = logits.to(tl.float32)
    scores = tl.sigmoid(logits)
    remaining = scores
    for slot in range($(6)) {
      index = tl.argmax(remaining, axis=1)
      top = tl.max(remaining, axis=1)
      tl.store($(route_index_ptr) + t * $(6) + slot, index)
      tl.store($(route_score_ptr) + t * $(6) + slot, top)
      remaining = tl.where(e[None, :] == index[:, None], -inf, remaining)
    }
    top = tl.load($(route_score_ptr) + t[:, None] * $(6) + j[None, :], dtype=tl.float32)
    top = top / (tl.sum(top, axis=1, keep_dims=true) + 0.00000000000000000001)
    prob = top * 2.826
    tl.store($(route_prob_ptr) + t[:, None] * $(6) + j[None, :], prob)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], tl.zeros([$(tokens), $(2048)], dtype=tl.bfloat16))
    for expert in range($(128)) {
      count = $(0)
      for token in range($(tokens)) {
        active = false
        weight = tl.full([], 0.0, dtype=tl.float32)
        for slot in range($(6)) {
          route = tl.load($(route_index_ptr) + token * $(6) + slot, dtype=tl.uint32)
          prob = tl.load($(route_prob_ptr) + token * $(6) + slot, dtype=tl.float32)
          selected = route == expert
          active = active | selected
          weight = tl.where(selected, prob, weight)
        }
        if active {
          tl.store($(packed_token_ptr) + count, token)
          tl.store($(packed_weight_ptr) + count, weight)
          count = count + $(1)
        }
      }
      if count == $(1) {
        rr = tl.arange($(1))
        tokens = tl.load($(packed_token_ptr) + rr, dtype=tl.uint32)
        weight = tl.load($(packed_weight_ptr) + rr[:, None], dtype=tl.float32)
        xin = tl.load($(x_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        pk = tl.arange($(1280))
        wg = tl.load($(gate_ptr) + expert * $(1310720) + pk[None, :] * $(2048) + h[:, None], mask=pk[None, :] < $(640), other=0, dtype=tl.bfloat16)
        wu = tl.load($(up_ptr) + expert * $(1310720) + (pk[None, :] - $(640)) * $(2048) + h[:, None], mask=pk[None, :] >= $(640), other=0, dtype=tl.bfloat16)
        wp = tl.where(pk[None, :] < $(640), wg, wu)
        gu = tl.dot(xin, wp).to(tl.bfloat16)
        gu = tl.trans(tl.reshape(gu, [$(1), $(2), $(640)]))
        g = tl.split(gu, 0)
        u = tl.split(gu, 1)
        a = silu(g).to(tl.bfloat16)
        act = (a * u).to(tl.bfloat16)
        act = (act * weight).to(tl.bfloat16)
        wd = tl.load($(down_ptr) + expert * $(1310720) + h[None, :] * $(640) + k[:, None], dtype=tl.bfloat16)
        y = tl.dot(act, wd).to(tl.bfloat16)
        out = tl.load($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
        tl.store($(out_ptr) + tokens[:, None] * $(2048) + h[None, :], (out + y).to(tl.bfloat16))
      }
    }
    s = tl.arange($(512))
    sg = tl.load($(shared_gate_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    su = tl.load($(shared_up_ptr) + s[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    sd = tl.load($(shared_down_ptr) + h[None, :] * $(512) + s[:, None], dtype=tl.bfloat16)
    g = tl.dot(x, sg).to(tl.bfloat16)
    u = tl.dot(x, su).to(tl.bfloat16)
    a = silu(g).to(tl.bfloat16)
    a = (a * u).to(tl.bfloat16)
    shared = tl.dot(a, sd).to(tl.bfloat16)
    out = tl.load($(out_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], (out + shared).to(tl.bfloat16))
  }

def prefixTemplate (tokens : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let router_ptr : RegionName := "router"
  let gate_ptr : RegionName := "gate"
  let up_ptr : RegionName := "up"
  let down_ptr : RegionName := "down"
  let shared_gate_ptr : RegionName := "shared_gate"
  let shared_up_ptr : RegionName := "shared_up"
  let shared_down_ptr : RegionName := "shared_down"
  let out_ptr : RegionName := "out"
  let route_index_ptr : RegionName := "route_index"
  let route_score_ptr : RegionName := "route_score"
  let route_prob_ptr : RegionName := "route_prob"
  let packed_token_ptr : RegionName := "packed_token"
  let packed_weight_ptr : RegionName := "packed_weight"
  triton {
    t = tl.arange($(tokens))
    h = tl.arange($(2048))
    e = tl.arange($(128))
    j = tl.arange($(6))
    k = tl.arange($(640))
    x = tl.load($(x_ptr) + t[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    router = tl.load($(router_ptr) + e[None, :] * $(2048) + h[:, None], dtype=tl.bfloat16)
    logits = tl.dot(x.to(tl.bfloat16), router.to(tl.bfloat16)).to(tl.bfloat16)
    logits = logits.to(tl.float32)
    scores = tl.sigmoid(logits)
    remaining = scores
    for slot in range($(6)) {
      index = tl.argmax(remaining, axis=1)
      top = tl.max(remaining, axis=1)
      tl.store($(route_index_ptr) + t * $(6) + slot, index)
      tl.store($(route_score_ptr) + t * $(6) + slot, top)
      remaining = tl.where(e[None, :] == index[:, None], -inf, remaining)
    }
    top = tl.load($(route_score_ptr) + t[:, None] * $(6) + j[None, :], dtype=tl.float32)
    top = top / (tl.sum(top, axis=1, keep_dims=true) + 0.00000000000000000001)
    prob = top * 2.826
    tl.store($(route_prob_ptr) + t[:, None] * $(6) + j[None, :], prob)
    tl.store($(out_ptr) + t[:, None] * $(2048) + h[None, :], tl.zeros([$(tokens), $(2048)], dtype=tl.bfloat16))
  }

def emptyLoop : ComputeStmt := .forRangeDyn "" (.constNat 0) (.constNat 0) (.constNat 1) []

def prefixCode (tokens : Nat) := (prefixTemplate tokens).surfaceBody

def expertBody (kernel : ComputeKernel) : List ComputeStmt :=
  match kernel.surfaceBody[17]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ code) => code
  | _ => []

def packCode (tokens : Nat) := (expertBody (originalTemplate tokens 2)).take 2

def sharedCode (tokens : Nat) := (originalTemplate tokens 2).surfaceBody.drop 18

def branchBody (kernel : ComputeKernel) : List ComputeStmt :=
  match (expertBody kernel)[2]? with
  | some (ComputeStmt.ifThen _ body) => body
  | _ => []

def projectionCode (packed : Bool) (tokens width : Nat) :=
  branchBody (if packed then candidateTemplate tokens width else originalTemplate tokens width)

def firstProjection (packed : Bool) (tokens : Nat) :=
  branchBody (if packed then candidateSingleton tokens else originalSingleton tokens)

def countGuardKernel (width : Nat) : ComputeKernel :=
  triton {
    count = $(0)
    if count == $(width) {
      count = count + $(1)
    }
  }

def countGuard (width : Nat) : Op .bool [] :=
  match (countGuardKernel width).surfaceBody[1]? with
  | some (ComputeStmt.ifThen guard _) => guard
  | _ => .constBool Bool.false

def projections (packed : Bool) (tokens : Nat) : List ComputeStmt :=
  .ifThen (countGuard 1) (firstProjection packed tokens) ::
  (List.range (tokens-1)).map (fun i =>
    .ifThen (countGuard (i+2)) (projectionCode packed tokens (i+2)))

def splitCode (packed : Bool) (tokens : Nat) :=
  prefixCode tokens ++
    [.forRangeDyn "expert" (.constNat 0) (.constNat 128) (.constNat 1)
      (packCode tokens ++ projections packed tokens)] ++ sharedCode tokens

end
end VeriTile.Triton.FP.MoEPacked
