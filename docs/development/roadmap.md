# Roadmap

Open work, in order. Correct output and platform validation come before new
features. What already shipped is in [CHANGELOG.md](../../CHANGELOG.md).

[CLAUDE.md](../../CLAUDE.md) has the commands and the rules. Two of them bind
every item here: a version that touches source ships with a before/after
benchmark review (`./scripts/bench-history.sh`), and the bundle is written with
`cyrius distlib --no-default-features`.

---

## Start here

### 1. Move the cyrius pin from 6.7.18 to 6.7.24 and check four reports again

2.5.5 filed four problems with cyrius 6.7.18 (`issues/2026-10-29-*`) and works
round three of them. The newer releases fix at least one, so a workaround may
be guarding nothing. After the pin: `rm -rf lib`, `cyrius lib sync`, `cyrius
deps`, in that order (CLAUDE.md says why). cyrius 6.8.0 is out since 2026-12-21
and was not looked at here: taking it instead is fine, but check the reports
against it. What the 6.7.24 source shows, read on 2026-12-22 and not run:

- **Values past 4,096 bytes on Windows: looks fixed**, in 6.7.19. Run the
  issue's test on Windows once, then remove the `GetEnvironmentVariableA` reader
  in `cmd_getenv` (`src/detect/command.cyr`).
- **The first `getenv` on two threads: looks open.** `_env_load` still resets
  its length before the block is ready. Take the preload (`env_block(0)` in
  `registry_detect_threaded_with`, `src/async_detect.cyr`) out on a scratch copy
  and run `test_threaded_first_getenv` (`tests/tcyr/system_test.tcyr`). If it
  fails, the preload stays.
- **The deadline on a hung tool: looks open.** `_proc_kill_finish` still ends in
  a wait without a limit. There is no workaround to remove; the test
  `test_run_tool_deadline` pins the real cost (about 20 s per hung tool).
- **Two captures at once: not looked at.** Run the issue's reproduction. Only if
  it passes, remove the mutex in `cmd_capture`, which makes `--threaded` run the
  tools one at a time.

Done when each issue says "fixed" or "still open at 6.7.24" with the command
that showed it, the fixed ones are archived, and every workaround left in `src/`
names an open issue.

### 2. Do not wake a powered-off GPU to read its link width

`enrich_pcie_at` (`src/detect/pcie.cyr`) reads `max_link_width` of the device
and of the bridges above it. On a laptop whose second GPU is switched off, that
read makes the kernel power it up, which costs time and battery. So do
`current_link_width` and `current_link_speed`, read when a `max_*` read fails;
`max_link_speed` alone does not. This happens in every detection,
`registry_detect_no_exec()` included, whose callers chose it to have no side
effects: mihi calls it, and `iam` calls mihi at login. The kernel sources and
the reasoning are in
`issues/2026-10-30-no-exec-pcie-pass-resumes-powered-off-gpu.md`.

- Read `power/runtime_status` (and `power_state`) of the device and of each
  bridge above it first. Reading those wakes nothing. If one is suspended, skip
  the link and leave the bandwidth unknown.
- First step: a made-up device tree for `enrich_pcie_at`, which already takes its
  root directory, with one device marked `suspended`.
- Done when the test shows that no `max_link_*` file of that device is opened and
  that its bandwidth reads as unknown (`PROFILE_NONE`), and an active device
  reads as before.
- To decide: whether the ordinary detection skips it too, or only the no-exec
  one. It has not been reproduced on a real laptop with two GPUs.

---

## 2.6.x — Platform validation, fixture-first

Implement or lock each detection path against a captured fixture first (no
hardware needed: `tests/fixtures/` or inline strings), then confirm on real
hardware when access happens. Missing hardware never blocks the source-side
work.

- [ ] **Remove the deprecated functions** in 2.6.0:
  - `disk_cached_new`, `disk_cached_get` and `disk_cached_invalidate`,
    deprecated in 2.5.1, when they stopped writing a file they never read
    back; they behave as `cached_registry_new`, `cached_get` and
    `cached_invalidate`.
  - `cmd_data_dir_arg`, deprecated in 2.5.5: in a library build the argv it
    reads is the host program's. The CLI hands `--data-dir` to
    `data_dir_set`.
- [ ] **Fixtures for every parser.** `tests/fixtures/vulkaninfo/` holds real
  captures (Renoir on Linux, UHD 600 on Windows). The other parsers are still
  tested against inline strings in `gpu_parser_test.tcyr` and
  `backend_test.tcyr`. Move those into per-backend fixture files, so a
  contribution is "a capture of `<tool> <args>` on `<hardware>`, added to
  `tests/fixtures/`".
- [ ] **Captures from real hardware:**
  - [ ] NVIDIA H100 / A100 / GH200: `nvidia-smi` CSV (AWS p5 / GCP a3-high),
    including a real `pci.device_id` (the duplicate pass's key) and
    `pci.bus_id` (the NUMA and PCIe key since 2.5.5). GH200's unified memory
    (`mem_bytes + 480 GiB`) is coded; a fixture locks it in. Also from 2.5.5,
    coded from documentation: `power.draw` decimals, `[N/A]` memory on GB10 /
    Jetson (sized from host RAM), a GPU whose memory cannot be read (listed
    unavailable), Blackwell bus widths by device-ID range, and the query
    without `compute_cap` for drivers before R510. `nvidia-smi nvlink -s` from
    an NVLink host (the per-GPU, active-link parse; the fixtures in
    `tests/fixtures/from-docs/` follow NVIDIA's documentation).
  - [ ] AMD MI300X / MI250 and a Navi dGPU: `/sys/class/drm/*/device/*`,
    `pp_dpm_mclk` and the KFD topology nodes. 2.5.5 computes memory bandwidth
    from the top `pp_dpm_mclk` level with a memory-type multiplier, reads
    `compute_capability` from KFD's `gfx_target_version`, and clips the PCIe
    link past the card's own switch to the slot; only the Renoir APU on the
    dev host has confirmed it.
  - [ ] Google TPU v5e / v5p: `/sys/class/accel/*/device/{driver,vendor}` on a
    GCE v5 slice. Since 2.5.5 an accel node is a TPU only when nothing says
    otherwise (driver, PCI vendor 0x1ae0); a real TPU VM must still be found.
  - [ ] Intel Core Ultra NPU: `/sys/class/accel/*` with the `intel_vpu`
    driver (2.5.5; the old `/sys/class/misc/intel_npu` node never existed).
  - [ ] AWS Neuron trn1 / trn2 / inf2: `neuron-ls --json-output` from a real
    instance. 2.5.5 parses the keys AWS documents (`neuron_device`,
    `nc_count`, `memory_size`) and sizes the `/dev/neuron<N>` fallback from
    the DMI product name (trn2: 8 cores, 96 GiB a device); the fixtures are
    built from the documentation.
  - [ ] Intel Gaudi 3: `hl-smi --query-aip` (AWS DL2), locking in that every
    HL-3xx board is a Gaudi 3, and the habanalabs accel-node fallback.
  - [ ] Containers: a cgroup v1 and a v2 memory limit, to confirm the CPU
    profile's cap (2.5.5) on Docker and Kubernetes.
  - [ ] Intel Data Center GPU Max: HBM vs DDR memory tiers, and
    `xpu-smi discovery --dump 1,2,16,24` from any oneAPI GPU. The parser
    (2.5.3) follows the XPU Manager V1.x user guide's CSV format and maps
    columns by header label; it has not met real output, and V2.x was not
    checked.
  - [ ] `vulkaninfo` (`--summary` and full) from more drivers: Intel ANV on
    Linux; lavapipe alone (it must not be reported); RADV and AMDVLK installed
    together (two Vulkan devices for one AMD GPU); MoltenVK on macOS and
    Honeykrisp on Asahi Linux (the Vulkan view of the Metal GPU that the
    duplicate pass drops).
  - [ ] Asahi Linux: `/proc/device-tree/compatible`, with the Honeykrisp
    capture above.
- [ ] **Detectors no test ever runs.** `backend_test` covers these
  accelerators' profiles, ranks and names, but nothing calls their `detect_*`
  functions. Their parsing sits next to the tool and sysfs reads, so factor out
  pure parsers first, then test them against fixtures (from vendor docs until
  real captures exist):
  - [ ] Cerebras WSE (`cloud_asic.cyr`): `/dev/cerebras*` + sysfs, and real
    `cerebras_cli system-info` output. 2.5.5 factored out the memory parse and
    tests it on samples synthesized from documentation.
  - [ ] Graphcore IPU (`cloud_asic.cyr`): real `gc-info` output; the 2.5.5
    parse is tested on samples synthesized from the public SDK documentation,
    and the `/dev/ipu<N>` fallback no longer takes Intel IPU6 camera nodes.
  - [ ] Groq LPU (`cloud_asic.cyr`): `/dev/groq*` sysfs. The driver is not in
    public distros, but the sysfs format is documented.
  - [ ] Qualcomm Cloud AI 100 (`edge.cyr`).
  - [ ] Samsung NPU (`edge.cyr`): it probes `/sys/class/misc/samsung_npu`.
    Confirm the node on an Exynos device (Galaxy S24+) or from Samsung's
    documentation.
  - [ ] MediaTek APU (`edge.cyr`): it probes `/sys/class/misc/mtk_apu`.
    Confirm the node on a Dimensity device or from the NeuroPilot
    documentation.
- [ ] **An AGNOS GPU detector.** `BACKEND_AGNOS_GPU` / `ACCEL_AGNOS_GPU` are
  declared (name, rank, throughput and training factor) but no detector exists,
  so the backend never reports anything. What there is to read: the kernel's
  `gpu_caps`#89 (`sys_gpu_caps`) gives eight numbers, among them whether the GPU
  is armed, the back buffer's shape and the memory carve-out. It does not name
  the GPU: that comes from PCI, read in userland.

---

## Waiting for a consumer

Nobody has asked for anything in this section, and no project in the tree calls
for it (searched 2026-12-22). It was planned as 2.7.x and 2.8.x. An item moves
up, and gets a release, when a consumer files an issue that says what it would
call and what it would do with the answer.

### Multi-node detection

- [ ] **SSH probe** — `registry_detect_remote(hosts)`, merged into a
  cluster-wide registry.
- [ ] **Cluster-aware sharding** — distribute across nodes, weighing IB/RoCE
  bandwidth for pipeline vs data parallelism.

### Hot-plug

- [ ] **`udev` watcher (Linux)** — `registry_watch()` returns a stream of
  device-added / device-removed events.
- [ ] **Dynamic registry updates** — `CachedRegistry` invalidates itself on
  hot-plug events.

### Fleet inventory

Fleet-wide inventory, health monitoring and capacity planning at datacenter
scale.

- [ ] **Fleet registry** — `FleetRegistry` aggregates registries from many
  nodes and tracks hostname, IP, rack and zone.
- [ ] **Discovery** — mDNS/DNS-SD, Consul, Kubernetes node labels.
- [ ] **Inventory persistence** — SQLite or JSON lines, diffed against the
  previous scan.
- [ ] **Fleet CLI** — `ai-hwaccel fleet scan --subnet 10.0.0.0/24`.

### Health monitoring

- [ ] **Continuous health checks** — periodic re-detection and trend tracking.
- [ ] **Alert rules** — configurable thresholds; webhook / Slack / PagerDuty.
- [ ] **Dead-GPU detection** — flag nodes whose accelerators went missing.
- [ ] **ECC error tracking** — `nvidia-smi` ECC, ROCm `ras_features`.

### Capacity planning

- [ ] **Fleet-wide sharding** — recommend nodes and a distribution strategy.
- [ ] **Bin packing** — place several models across the fleet.
- [ ] **Scaling recommendations** — e.g. "405B needs 3 more H100 nodes".

### Observability and export

- [ ] **Prometheus metrics** — per-device gauges and fleet aggregates.
- [ ] **OpenTelemetry spans** around detection.
- [ ] **Grafana dashboard template** — fleet GPU-utilization heatmap.
- [ ] **Structured event log** — JSON lines for ELK / Loki / Datadog.

### Multi-tenancy

- [ ] **Device reservation** — `registry_reserve(device_id, owner)`.
- [ ] **Namespace isolation** — Kubernetes pod-scoped detection.
- [ ] **Quota management** — per-team GPU-hour budgets.

---

## Later (2.x, not scheduled)

- [ ] **Per-backend build flags (ADR-004).** The `-D<BACKEND>` flags ADR-004
  describes were never implemented: nothing in `src/` reads them, so every
  build includes every backend. Implement the `#ifdef` gates (cyrius 6.6.5 and
  later honour `-D` after the operands), or retire the ADR. Builder masks
  already select backends at run time.
- [ ] **Android** — HAL `hwbinder` for the NNAPI accelerator list.
- [ ] **FreeBSD** — DRM sysctl equivalents for GPU detection.
- [ ] **JS/TS bindings.** cyrius 6.7.18's `--target js` still cannot build
  `src/` ("ts lex error before emit"), and detection needs processes and the
  filesystem anyway. A Node package can wrap the CLI and its JSON, exactly as
  the Python package does.
- [ ] **Power budget planning** — recommend a device mix for a power cap.
- [ ] **Thermal throttling prediction** — warn as devices approach their
  limits.
- [ ] **Plugin system** — third-party backends via dynamic loading.
- [ ] **`switch` dispatch for the enum tables** (`accel_name()`,
  `family_name()`, `format_name()`, `_gguf_file_type_name()`,
  `requirement_satisfied()`). No longer blocked: cyrius 6.7.18 accepts an enum
  name as a `case` label, where 6.6.6 gave `expected number, got identifier`.
  (`case 0:` with comments was rejected as too brittle against renumbering.)

---

## Looked at and not worth it

- **Detectors for more vendors without a recorded capture.** Each one written
  from documentation adds a guess that nothing checks, and six already wait for
  their first test (above).

---

## Small corrections to make

- `docs/development/issues/2026-11-04-comment-naming-cyrius-pkg-version-declares-it-in-consumers.md`
  is resolved upstream: since cyrius 6.7.20 the constant is declared only when
  code names it, not a comment. Archive it. No comment in `src/` needs changing.
  hoosh is on 6.7.24 and waits for nothing; a consumer still on 6.7.18 (mihi,
  iam, chakshu) is cured by moving its own pin.

---

## Non-goals

- **Runtime execution** — detection and planning only, not inference or
  training.
- **Kernel driver management** — no installing or configuring drivers.
- **Cloud provisioning** — detect what is present, not what could be spun up.
