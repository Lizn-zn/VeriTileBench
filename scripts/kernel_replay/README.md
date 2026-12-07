# Kernel-replay cost tools

An independent kernel replay (the comparator) re-checks every proof term from scratch, single-threaded,
with no cache between batches. These tools measure and reduce that cost.

- `TimedReplay.lean` — per-declaration kernel time for one module:
  `lake env lean --tstack=65536 --run scripts/kernel_replay/TimedReplay.lean <Module.Name> <threshold_ms>`
  prints `MODULE <ms> <#consts> <module>` and one `DECL <ms> <module> <name>` per declaration at or above
  the threshold. It only reads `.olean` files.
- `wrap_lets.py SRC DST` — wraps tactic proofs that bind `let x := … run …` in `inline_lets => …`
  (`bench/support/FP/KernelReplay.lean`). The kernel otherwise evaluates the program to compare `x.val`
  with the `(run …).val` that library lemmas state.
- `add_table.py SRC DST` — registers `ExactPortBounds.Table io` next to a family's `declared` / `distinct`
  facts, which lets `kernel_decide` prove `a ≤ bounds io ⟨"name"⟩` by position instead of scanning every
  buffer name (`…/local_mla_fa4_absorb_sink_dsink/Proofs/FP/ExactPortBoundsIndex.lean`).
- `wrap_projected_lets.py SRC [DST]` — the same wrap for the broader pattern: any `let x := …` whose
  result is later projected (`x.val`, `x.property`, `x.1`, `x.2`), e.g. `let t := evaluate …`.
- `add_port_table.py SRC DST` — registers `VeriTile.Bench.PortTable io.buffers regionSizes` in a family's
  `BufferBounds.lean`. With that instance `kernel_decide` (`bench/support/FP/PortTable.lean`) proves
  `a ≤ bounds r` for `bounds r = if r ∈ buffers then (sizes.lookup r).getD 0 else 0` by position; on any
  other goal, or without an instance, it is exactly `decide +kernel`.

No rewrite changes a statement; the kernel still checks every rewritten proof in full.
