# Roadmap

Open work, in order. Correct output and platform validation come before new
features. What already shipped is in [CHANGELOG.md](../../CHANGELOG.md).

[CLAUDE.md](../../CLAUDE.md) has the commands and the rules. Two of them bind
every item here: a version that touches source ships with a before/after
benchmark review (`./scripts/bench-history.sh`), and the bundle is written with
`cyrius distlib --no-default-features`.

---

## With the next cyrius pin

Three problems reported to cyrius are still open at 6.7.24, checked when 2.5.7
moved the pin. Check them again with each new pin; every issue has the command
that shows it. 6.8.0 and 6.8.1 are out and were not looked at.

- **A first `getenv` on two threads**
  (`issues/2026-10-29-cyrius-env-load-first-getenv-race.md`). When fixed, remove
  the `env_block(0)` preload in `registry_detect_threaded_with`
  (`src/async_detect.cyr`).
- **Two captures at once**
  (`issues/2026-10-29-cyrius-process-capture-state-not-thread-safe.md`). When
  all four parts are fixed, remove the mutex in `cmd_capture`
  (`src/detect/command.cyr`), which makes `--threaded` run the tools one at a
  time.
- **The deadline on a hung tool**
  (`issues/2026-10-29-cyrius-capture-deadline-shape.md`). There is no
  workaround; `test_run_tool_deadline` pins the real cost, about 20 s per hung
  tool, and will need the new number.

After the pin: `rm -rf lib`, `cyrius lib sync`, `cyrius deps`, in that order
(CLAUDE.md says why), and build the CLI as well as the tests. No test unit
includes `src/main.cyr`, so a name it shares with a new stdlib function shows
only there.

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
  - [ ] A laptop with two GPUs, the second one powered off (D3cold): confirm
    that a detection leaves it off, and still lists it. 2.5.7 skips the link
    and amdgpu's sensors of a sleeping card, from the kernel source and a
    made-up device tree. The commands are in
    `issues/archived/2026-10-30-no-exec-pcie-pass-resumes-powered-off-gpu.md`.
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
- [ ] **JS/TS bindings.** cyrius 6.7.24's `--target js` still cannot build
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

## Non-goals

- **Runtime execution** — detection and planning only, not inference or
  training.
- **Kernel driver management** — no installing or configuring drivers.
- **Cloud provisioning** — detect what is present, not what could be spun up.
