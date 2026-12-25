# ai-hwaccel — Claude Code Instructions

## Project Identity

**ai-hwaccel** (AI hardware acceleration) — Universal AI hardware accelerator detection — 18 families, quantization, sharding, training memory estimation

- **Type**: Cyrius binary (CLI)
- **License**: GPL-3.0-only
- **Compiler**: Cyrius cycc — the pin in `cyrius.cyml` is the source of truth (6.7.24 as of 2.5.7; the binary is `cycc` — the legacy `cc5` alias is gone from `~/.cyrius/bin/`)
- **Version**: SemVer — `VERSION` file is the single source of truth; `cyrius.cyml` interpolates via `${file:VERSION}`

## Consumers

hoosh, daimon, Irfan, AgnosAI, tazama

**Note**: Zero dependencies. Ported from Rust (v1.2.0, 847+ crates.io downloads) to Cyrius (v2.0.0).

## Development Process

### P(-1): Scaffold Hardening (before any new features)

1. Test + benchmark sweep of existing code
2. Cleanliness check: `cyrius fmt <file> --check`, `cyrius lint <file>`
3. Get baseline benchmarks (`./scripts/bench-history.sh`)
4. Initial refactor + audit (performance, memory, security, edge cases)
5. Cleanliness check — must be clean after audit
6. Additional tests/benchmarks from observations
7. Post-audit benchmarks — prove the wins
8. Repeat audit if heavy

### Development Loop (continuous)

1. Work phase — new features, roadmap items, bug fixes
2. Cleanliness check: `cyrius fmt <file> --check`, `cyrius lint <file>`
3. Test + benchmark additions for new code
4. Run benchmarks (`./scripts/bench-history.sh`)
5. Audit phase — review performance, memory, security, throughput, correctness
6. Cleanliness check — must be clean after audit
7. Deeper tests/benchmarks from audit observations
8. Run benchmarks again — prove the wins
9. If audit heavy → return to step 5
10. Documentation — update CHANGELOG, roadmap, docs
11. Return to step 1

### Mandatory Benchmarking (every version — no exceptions)

**Benchmarking is required for every version bump, not just ones that
claim a speedup.** A release that touches source MUST land with a
before/after benchmark delta review. The point is twofold: prove any
claimed win, and — more importantly — prove *no regression* slipped in.
"It's only a refactor / cleanup / toolchain bump" is **not** an excuse
to skip; those are exactly the changes that regress silently.

Per-version checklist (gate the version bump on it):

1. **Baseline first.** Before changing any source, run the suite on the
   current tree and capture the numbers (`./scripts/bench-history.sh`,
   or run `benches/*.bcyr` directly). For a sub-microsecond / small
   delta, measure at **nanosecond** resolution (`bench_avg_ns` /
   batch timing / min-of-N) — `bench_report`'s µs-truncated line hides
   small moves.
2. **Do the work.**
3. **Re-measure on the changed tree**, same machine, same iteration
   counts. For a perf claim, A/B the *exact* changed function (stash
   the old version, measure, restore) — don't compare against a stale
   historical row measured on different code.
4. **Review the delta.** Every changed hot path gets a line:
   improvement, neutral (within noise), or regression. Report neutral
   honestly — do not round noise up into a "win".
5. **No regressions.** Any unexplained slowdown blocks the bump until
   understood and either fixed or explicitly justified in the CHANGELOG.
6. **Record it.** Append to `bench-history.csv` and put the delta
   (with the metric: avg/min, iters, resolution) in the CHANGELOG
   section for that version. The CSV history is the audit trail.

This mirrors P(-1) steps 1/3/7 and Development Loop steps 3/4/8 — it
just makes the "every version" cadence explicit and non-optional.

### Key Principles

- **Never skip benchmarks.** Numbers don't lie. The CSV history is the
  proof. **Every version** ships a before/after delta review proving no
  regression — see *Mandatory Benchmarking* above.
- **Tests + benchmarks are the way.** 2734 assertions (19 units), 8 fuzz harnesses, 21 benchmarks (3 suites).
- **Own the stack.** Zero external dependencies.
- **No magic.** Every operation is measurable, auditable, traceable.
- **Fixed-point arithmetic** — x1000 multipliers, no floats in the entire codebase.
- **`str_builder` over `format!`** — avoid temporary allocations.
- **Enum constants over global vars** — avoid the 1024 global var limit.
- **Feature-gate optional modules** — `#ifdef` / `-D` flags for conditional compilation.
- **Vendored stdlib in `lib/` is gitignored** — under cyrius 6.x (pinned at 6.7.24), run `cyrius lib sync` **then** `cyrius deps` after a fresh clone or a toolchain bump. `lib sync` copies the declared `[deps].stdlib` subset from the pinned snapshot (`~/.cyrius/versions/<pin>/lib/*.cyr`, 40 files); `cyrius deps` resolves the non-stdlib `[deps.*]` git entries (bayan) **and** pulls the 13 transitive stdlib leaves `lib sync` does not (`atomic`, `boxed`, `chrono`, `cpuid`, `hashseed`, `math`, `mmap`, `poison`, `result`, `slice`, `sync`, `sync_macos`, `sync_windows`), for 54 files in all. Since cyrius 6.7.x `deps` notes that `lib/hashmap_fast.cyr` (from `lib sync`) is outside its footprint; leave it, the lock covers it. `lib sync` alone leaves `./lib/` incomplete. `cyrius build` re-execs the toolchain the manifest pins and re-vendors from its snapshot, so a bump is: edit the pin, `rm -rf lib`, `lib sync`, `deps` — the lock re-stamps itself. Keep that order: since cyrius 6.6.17 `lib sync` re-locks the files it writes, and under an unchanged pin it refuses, by name, a file whose locked hash differs from the snapshot. A `build` or `deps` run first after a pin move can leave a lock that CI's `lib sync` then refuses. Do not use `lib sync --full` here: it copies the whole snapshot (113 files at 6.7.24), which the lock does not cover. (The legacy "stdlib via deps" behaviour was retired in 6.0.0.)
- **Single version source** — bump only `VERSION`; `cyrius.cyml` reads it via `${file:VERSION}`. Use `./scripts/version-bump.sh <new>` then add the CHANGELOG section, tag, and push.
- **Regenerate the bundle with `cyrius distlib --no-default-features`** (CI's drift gate and `version-bump.sh` do). Plain `distlib` checks the `# Requires` block with the optional bayan dep on, lets bayan's own block stand in for leaves the bundle needs, and writes a bundle that a consumer without bayan cannot link (found at 2.4.2).
- **All heap-allocated structs use `#derive(accessors)`** (cycc v3.7.1+). Pattern: `#derive(accessors) struct <name> { field1; field2; … }` generates `<name>_<field>(p)` getters and `<name>_set_<field>(p, v)` setters under the existing accessor-prefix convention. Constructors stay manual (derive only generates accessors), calling the derived setters internally instead of raw `store64(p + N, v)`, and allocate `sizeof(<name>)` (2.5.5; a hand-kept size literal let a new field's setter write past the allocation). The 18 derived structs at 2.5.5 are: `meta`, `storage`, `ic`, `plan`, `est`, `reg`, `model`, `profile`, `env`, `sio`, `shard`, `cloud_inst`, `rec`, `cached`, `disk_cached`, `lazy`, `targ`, `warning`. New structs follow the same pattern.
- **Raw-offset access on derived structs is CI-gated** (`.github/workflows/ci.yml` → `Raw-offset guard`). Cross-file `check_struct <struct> <defining_file> <param>` catches any `load64(<param> + N)` / `store64(<param> + N, …)` outside the defining file (only valid when param is unambiguous across `src/`). Per-file `check_offset_bound <file> <param> <struct> <field_count>` catches offsets past the struct boundary for ambiguous params. New derived struct → add an entry; rename a field → no gate change (derive picks up the new accessor name).

## DO NOT
- **Do not commit or push** — the user handles all git operations (commit, push, tag)
- **NEVER use `gh` CLI** — use `curl` to GitHub API only
- Do not add unnecessary dependencies — keep it lean
- Do not skip benchmarks before claiming performance improvements
- **Do not bump the version without a before/after benchmark delta review** — every version proves no regression (see *Mandatory Benchmarking*), even pure refactors and toolchain bumps
- Do not commit `build/` directory
