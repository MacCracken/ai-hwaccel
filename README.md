# ai-hwaccel

Universal AI hardware accelerator detection, capability querying, and workload
planning. Written in [Cyrius](https://github.com/MacCracken/cyrius) — zero
external dependencies.

`ai-hwaccel` gives you a single-call view of every AI-capable accelerator on
the system — GPUs, TPUs, NPUs, and cloud inference chips — then helps you
decide how to quantize and shard a model across them.

## Key Numbers

| Metric | Value |
|--------|-------|
| Binary size | **207 KB** (x86_64 ELF, `CYRIUS_DCE=1`) |
| Compiler | Cyrius cycc 6.7.24 |
| Tests | 2882 assertions (19 test units), 8 fuzz harnesses |
| Fuzz harnesses | 8 |
| Dependencies | **0** third-party (bayan's JSON sublib: first-party, optional) |
| Hardware families | 18 |
| Derived structs | 17 (`#derive(accessors)`) |

## Supported Hardware

| Family | Variants | Detection method |
|--------|----------|------------------|
| NVIDIA CUDA | GeForce, Tesla, A100, H100, GH200, ... | `nvidia-smi` on `$PATH` (Linux, Windows) |
| AMD ROCm | MI250, MI300, RX 7900 | `/sys/class/drm` sysfs |
| Apple Metal | M-series GPU cores | `sysctl` (`system_profiler` fallback) |
| Apple ANE | Neural Engine | `sysctl` (`system_profiler` fallback) |
| Intel NPU | Meteor Lake+ | `/sys/class/accel` (`intel_vpu` driver) |
| AMD XDNA | Ryzen AI NPU | `/sys/class/accel/*/device/driver` |
| Google TPU | v4, v5e, v5p | `/sys/class/accel` (driver, `tpu_version`) |
| Intel Gaudi | Gaudi 2, Gaudi 3 (Habana HPU) | `hl-smi` on `$PATH` |
| AWS Inferentia | inf1, inf2 | `neuron-ls`, or `/dev/neuron*` + DMI product name |
| AWS Trainium | trn1 | `neuron-ls`, or `/dev/neuron*` + DMI product name |
| Intel oneAPI | Arc, Data Center Max | `xpu-smi` on `$PATH` |
| Qualcomm Cloud AI | AI 100 | `/sys/class/accel` (`qaic` driver), or `/sys/class/qaic`, `/dev/qaic_*` |
| Cerebras WSE | Wafer-Scale Engine | `cerebras_cli`, or `/dev/cerebras*` |
| Graphcore IPU | IPU-POD | `gc-info`, or `/dev/ipu*` |
| Groq LPU | GroqCard | `/proc/bus/pci/devices` (PCI ID 1de0:0000), or `/dev/groq*` |
| Samsung NPU | Exynos NPU | `/dev/vertex10` or `/sys/class/vision4linux/vertex10` |
| MediaTek APU | Dimensity APU | `/dev/apusys` or `/dev/mdlactl` |
| Vulkan Compute | Any Vulkan 1.1+ device | `vulkaninfo` on `$PATH`, a sysfs scan without it |
| Windows GPU | Any hardware display adapter | DXGI adapter enumeration (`wmic` fallback) |
| AGNOS GPU | The GPU the AGNOS kernel drives | the `gpu_caps` syscall |
| CPU | Always present | `/proc/meminfo`, `sysctl hw.memsize` (macOS), `GlobalMemoryStatusEx` (Windows), `sysinfo` (AGNOS); 16 GiB fallback |

On Windows the vendor tools run too since 2.5.3, found through `PATH` with
their `.exe` (`nvidia-smi`, and `vulkaninfo`, which Windows' Vulkan Runtime
puts in System32). DXGI lists every GPU as a Windows GPU profile. Where CUDA or
oneAPI report the same card, their profile is kept instead. A Windows GPU that
`vulkaninfo` calls integrated reports the system memory it shares, rather than
its boot-time carve-out. In no-exec mode only DXGI runs, so an integrated GPU
keeps its carve-out.

## Quick Start

```sh
# Build
cyrius build src/main.cyr build/ai-hwaccel

# Run
ai-hwaccel                  # Full registry JSON
ai-hwaccel --summary        # Compact summary JSON
ai-hwaccel --table          # Human-readable table
ai-hwaccel --plan 70B       # Sharding plan JSON (--quant int4, ...)
ai-hwaccel --train 7B --method lora   # Training memory JSON (GPU target)
ai-hwaccel --cost 70B       # Cloud instance recommendation (--json for JSON)
ai-hwaccel --version        # Print version
ai-hwaccel --threaded       # Any of the above, detectors on threads (tools run one at a time)
ai-hwaccel -v               # Log to stderr at debug level (-vv trace, -q silent)
```

Every JSON output is described by [`docs/schema.json`](docs/schema.json).

### From Python

The Python package is not published on PyPI. Install a wheel file from the
Wheels workflow's artifacts (or build one; see the bindings README), never the
name `ai-hwaccel` from an index, where the project does not own it:

```sh
pip install ./ai_hwaccel-<version>-py3-none-<platform>.whl
```

The package wraps the binary and its JSON in typed dataclasses; see
[`bindings/python/README.md`](bindings/python/README.md).

### Using as a library

`cyrius distlib` bundles every non-CLI module into `dist/ai-hwaccel.cyr`,
a single self-contained file consumers pull via `cyrius deps`. Its
`# Requires` block includes the stdlib files it needs, so
`include "lib/ai-hwaccel.cyr"` compiles with no other include before it. The bundle
includes every detection backend, the registry/profile surface, the
sharding planner, the cost model, the training memory estimator, the
model-format header parser, and the JSON serializer.
Only `src/main.cyr` (CLI argv parsing) is excluded. Library consumers
that don't need JSON output and build with `CYRIUS_DCE=1` get the
serializer removed. `profile_from_json_str` needs bayan's JSON sublib,
which the consumer supplies (it is optional here).

Wire it from a consumer's `cyrius.cyml`:

```toml
[deps.ai-hwaccel]
git = "https://github.com/MacCracken/ai-hwaccel.git"
tag = "2.5.5"
modules = ["dist/ai-hwaccel.cyr"]
```

`cyrius deps` clones at the tag and drops the bundle into the
consumer's `lib/`. Include it like any other dep:

```cyrius
include "lib/ai-hwaccel.cyr"

# Full detection — sysfs probes plus vendor CLIs (nvidia-smi, hl-smi,
# neuron-ls, xpu-smi, cerebras_cli, gc-info) for the six EXEC backends,
# vulkaninfo for Vulkan, and `nvidia-smi nvlink -s` for the interconnect
# post-pass when an NVIDIA GPU was found (InfiniBand, NVSwitch and XGMI come
# from sysfs).
var r = registry_detect();
# ... reg_profiles(r), reg_num_profiles(r), reg_count_by_family(r, FAMILY_GPU), ...
```

#### No-exec entry point

Consumers with a no-subprocess contract — `mihi`'s probe surface, any
read-only system-info library — call `registry_detect_no_exec()`
instead. It masks off the two backends that find nothing without a tool
(CUDA and Intel oneAPI: `nvidia-smi`, `xpu-smi`) and runs the other fifteen
with exec off, along with the post-passes: ROCm, Intel NPU, AMD XDNA, TPU,
Qualcomm, Groq, Samsung NPU, MediaTek APU, Windows (DXGI), Apple (sysctl on
macOS, the device tree on Asahi Linux), Vulkan (a sysfs scan of the DRM cards,
which leaves AMD cards to ROCm), and since 2.5.5 Gaudi, Neuron, Cerebras and
Graphcore through their device nodes (the habanalabs accel nodes,
`/dev/neuron<N>`, `/dev/cerebras*`, `/dev/ipu<N>`). The interconnect pass
reads InfiniBand, NVSwitch, XGMI and ICI from sysfs and skips only its
`nvidia-smi nvlink` run. No `wmic` / `system_profiler` / `vulkaninfo` /
`hl-smi` / `neuron-ls` / `cerebras_cli` / `gc-info` run happens.

```cyrius
include "lib/ai-hwaccel.cyr"

# No subprocess (sysfs, syscalls, DXGI, sysctl) — safe to call from
# probe contexts that forbid spawning processes (e.g. mihi).
var r = registry_detect_no_exec();
```

The classification lives in `src/types.cyr`: `backend_needs_exec(b)` (CUDA,
oneAPI) for the no-exec entry point, and `backend_uses_exec(b)` (those plus
Gaudi, Neuron, Cerebras and Graphcore, whose tools see more than their device
nodes) for selective masks.
A mask without a tool-based backend stays spawn-free through
`registry_detect_with(mask)` too (2.5.1), for example
`registry_detect_with(builder_without(builder_no_exec(), BACKEND_GROQ))`:
Vulkan uses its sysfs scan, and the `system_profiler`, `wmic` and
`nvidia-smi nvlink` runs are skipped. Through 2.5.0 `registry_detect_with`
allowed tools whatever the mask. `registry_detect_with_opts(mask, 0)` forbids
tools for any mask. `builder_native()`, the mask `registry_detect_no_exec()`
runs, holds Gaudi, Neuron, Cerebras and Graphcore: through
`registry_detect_with` it runs their tools, and only `registry_detect_no_exec()`
or `registry_detect_with_opts(mask, 0)` keeps it spawn-free.

#### Logging from a library

Including the bundle leaves the host's `sakshi` level alone. ai-hwaccel has
its own threshold (2.5.5), WARN by default, so it logs only parse warnings
and tool timeouts; through 2.5.4 a host at sakshi's default INFO also got an
`[INFO] detect` line per detection. To see its info and debug lines and its `detect`
spans, raise both: `hwlog_set_level(SK_DEBUG)` for ai-hwaccel's threshold, and
the host's sakshi level, or `hwlog_set_process_level(SK_DEBUG)` for both.
`AI_HWACCEL_LOG` is read by `hwlog_init`, which is meant for a program that
owns its process's logging (the CLI), since it sets sakshi's level too.

## Architecture

```
src/
├── main.cyr                CLI entry point
├── types.cyr               AcceleratorType (20 variants, CPU included), AcceleratorFamily
├── profile.cyr             Device profile (memory, capabilities, throughput)
├── registry.cyr            AcceleratorRegistry, DetectBuilder (bitmask), duplicate-device pass
├── plan.cyr                Sharding planner (tensor/pipeline/data parallel)
├── quantization.cyr        QuantizationLevel (FP32 → INT4, fixed-point x1000)
├── training.cyr            Training memory estimation (8 methods)
├── cost.cyr                Cloud instance pricing + recommendation
├── model.cyr               Model compatibility database (data/models.json)
├── model_format.cyr        SafeTensors/GGUF/ONNX/PyTorch header detection
├── requirement.cyr         Accelerator requirement matching (scheduling)
├── async_detect.cyr        Threaded concurrent detection (thread.cyr)
├── cache.cyr               CachedRegistry (TTL)
├── lazy.cyr                LazyRegistry (per-family on-demand detection)
├── json_out.cyr            JSON serialization
├── units.cyr               Named constants for unit conversions
├── error.cyr               Warning/error types
├── system_io.cyr           Interconnects, storage, runtime environment
└── detect/                 Hardware detection (21 modules)
    ├── cuda.cyr             NVIDIA via nvidia-smi
    ├── rocm.cyr             AMD via sysfs
    ├── apple.cyr            Metal + ANE via sysctl
    ├── vulkan.cyr           Vulkan via vulkaninfo + sysfs scan
    ├── tpu.cyr              Google TPU via sysfs
    ├── gaudi.cyr            Intel Gaudi via hl-smi
    ├── neuron.cyr           AWS Neuron via neuron-ls
    ├── intel.cyr            Intel NPU + oneAPI
    ├── cloud_asic.cyr       Cerebras, Graphcore, Groq
    ├── edge.cyr             Qualcomm, Samsung, MediaTek
    ├── interconnect.cyr     InfiniBand, NVLink, NVSwitch, XGMI, ICI
    ├── bandwidth.cyr        Memory bandwidth probing
    ├── pcie.cyr             PCIe link speed
    ├── numa.cyr             NUMA topology
    ├── disk.cyr             Storage device detection
    ├── environment.cyr      Runtime (Docker, K8s, cloud provider)
    ├── platform.cyr         sysfs/procfs helpers
    ├── command.cyr          Safe subprocess execution
    ├── amd_xdna.cyr         AMD XDNA NPU
    ├── agnos.cyr            The AGNOS kernel's GPU, via gpu_caps
    └── windows.cyr          Windows GPUs via DXGI, RAM via GlobalMemoryStatusEx
```

## Core Concepts

### Detection Modes

| Mode | Function | Use case |
|------|----------|----------|
| Synchronous | `registry_detect()` | Simple, single-threaded |
| No-exec | `registry_detect_no_exec()` | No subprocess at all (see above) |
| Threaded | `registry_detect_threaded()` (CLI: `--threaded`) | Tool backends on threads; the tools themselves run one at a time (2.5.5) |
| Cached | `cached_get(c)` | Long-running services, configurable TTL |
| Lazy | `lazy_by_family(lr, FAMILY_GPU)` | Probe only what you need (see below) |

A lazy query runs only that family's backends, with tools allowed as in
`registry_detect()`, and the per-profile passes (duplicates, sysfs
enrichment) on what they found. `lazy_into_registry(lr)` probes the families
not yet asked for and runs the system passes (interconnects, storage,
environment) once; its registry has the probes' warnings, as
`registry_detect()`'s does. A TPU or NPU query spawns nothing (2.5.2). Read the
warnings so far with `lazy_warnings(lr)`.

### Sharding Strategies

| Strategy | When used |
|----------|----------|
| None | Model fits on a single device, or the CPU fallback when nothing holds it (check `fits`, 2.5.5) |
| Tensor Parallel | NVSwitch-connected GPUs or high-bandwidth interconnect |
| Pipeline Parallel | Multiple GPUs or AI ASICs |
| Data Parallel | Replicas for throughput |

### Training Memory Estimation

8 methods: full fine-tune, LoRA, QLoRA (4/8-bit), prefix tuning, DPO, RLHF,
distillation. Per-component breakdown (model, optimizer, activations).
Device-aware: GPU, TPU, Gaudi and CPU each have tuned multipliers. The CLI's
`--train` (and so the Python `training_memory()`) estimates for a GPU, with bf16
weights unless the method is a QLoRA one.

## How Detection Works

All detection is best-effort and non-destructive:

1. **sysfs probing** — reads `/sys/class/drm`, `/sys/class/misc`, etc.
2. **`/dev` introspection** — checks for device nodes (`/dev/neuron*`, `/dev/groq*`)
3. **Native OS APIs** — `sysctl` on macOS, DXGI and `GlobalMemoryStatusEx` on
   Windows, `gpu_caps` and `sysinfo` on AGNOS
4. **`$PATH` tool execution** — runs `nvidia-smi`, `vulkaninfo`, `hl-smi`,
   `neuron-ls`, `xpu-smi`, `cerebras_cli` and `gc-info` when present, without
   a shell
5. **One profile per device** — a GPU that Vulkan and CUDA or
   ROCm both report is listed once, as the CUDA/ROCm profile, matched on its
   PCI vendor and device ID. On Apple Silicon, a Vulkan (MoltenVK, Asahi)
   view of the Metal GPU is dropped.

If a tool or sysfs path is absent the accelerator simply isn't registered, and
the `warnings` array names the missing tool. Detection itself doesn't fail.

## Development

```sh
cyrius lib sync                                # Repopulate lib/ from the version-pinned stdlib snapshot
cyrius deps                                    # Resolve non-stdlib [deps.*] entries (bayan) + transitive stdlib leaves
CYRIUS_DCE=1 cyrius build src/main.cyr build/ai-hwaccel   # Build (≈207 KB ELF, x86_64)
cyrius vet src/main.cyr                        # Include-graph audit
for f in src/*.cyr src/detect/*.cyr; do cyrius lint --strict "$f"; done # Static analysis (fails on a warning)
for f in src/*.cyr src/detect/*.cyr tests/tcyr/*.tcyr fuzz/*.fcyr benches/*.bcyr; do cyrius fmt "$f" --check; done
                                               # Format check (plain `cyrius fmt <file>` rewrites the file)

# Test suite — 19 units under tests/tcyr/, 2882 assertions total. Run from the
# repository root: some tests read tests/fixtures/.
for t in tests/tcyr/*.tcyr; do
    CYRIUS_DCE=1 cyrius build "$t" "/tmp/$(basename $t .tcyr)"
    "/tmp/$(basename $t .tcyr)"
done

./scripts/bench-history.sh                     # Run benchmarks, append to CSV
```

### Test units (`tests/tcyr/`)

| Unit | Subject |
|------|---------|
| `foundation_test.tcyr` | error codes, accel types, family classification |
| `profile_test.tcyr` | profile struct construction, throughput, rank |
| `registry_test.tcyr` | registry + detection builder + suggest_quant + memory totals + the duplicate-device pass + every detection entry point, end to end |
| `requirement_test.tcyr` | accelerator requirement matching |
| `gpu_parser_test.tcyr` | CUDA / Gaudi / Neuron / ROCm / Vulkan parsers, against the files in `tests/fixtures/` |
| `backend_test.tcyr` | Apple / Intel / AMD XDNA / cloud ASIC / edge |
| `io_test.tcyr` | `which`, `run_tool`, CSV / sysfs / path helpers |
| `topology_test.tcyr` | interconnect / bandwidth / PCIe / a sleeping GPU / storage / NVSwitch |
| `planning_test.tcyr` | sharding plans + training memory + model checks |
| `model_format_test.tcyr` | SafeTensors / GGUF / ONNX / PyTorch headers |
| `json_output_test.tcyr` | JSON serialization (registry, summary, profile) |
| `json_roundtrip_test.tcyr` | profile JSON round-trip (`profile_from_json`) |
| `model_catalog_test.tcyr` | `load_models` against the shipped `data/models.json`, `compatible_with_registry` |
| `windows_test.tcyr` | Windows DXGI adapter descriptors (memory, PCI IDs) + `wmic` fallback parsers |
| `lazy_test.tcyr` | lazy registry: per-family queries vs full detection, no backend run twice, the system passes once, warnings kept |
| `accel_test.tcyr` | the `/sys/class/accel` classifier (TPU, Intel NPU, Gaudi, Qualcomm, XDNA), Graphcore and Cerebras `/dev` nodes and tools, the Samsung, MediaTek, Groq and AGNOS detectors, the interconnect pass |
| `cli_test.tcyr` | `src/cli.cyr`: flag and value checks, model sizes, `--version`, `--table` cells, the log shim |
| `cost_test.tcyr` | the pricing loader and recommendations against `data/cloud_pricing.json` and crafted files |
| `system_test.tcyr` | cgroup memory, environment and cloud rules, storage, the threaded entry point, the library data dir (Linux; spawns child processes) |

### Pattern: derived struct accessors

Heap-allocated structs use `#derive(accessors)`. The two exceptions are small
records: a warning (`src/error.cyr`) and a thread argument
(`src/async_detect.cyr`). CI gates raw `load64(<param> + N)` /
`store64(<param> + N, …)` on the derived structs outside their defining file.
See `.github/workflows/ci.yml`'s `Raw-offset guard` step.

```cyrius
#derive(accessors)
struct profile {
    accel_type; device_id; available; memory_bytes;
    compute_cap; driver_version; device_name;
    // ... 15 more fields
}

// Generated automatically:
//   profile_accel_type(p)         getter
//   profile_set_accel_type(p, v)  setter
```

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](docs/architecture/overview.md) | Module map, detection flow |
| [JSON schema](docs/schema.json) | Every JSON output: registry, summary, plan, training, cost |
| [Production guide](docs/guides/production.md) | Deploying, logging, version compatibility |
| [Testing guide](docs/guides/testing.md) | Running the tests, hardware setup |
| [Framework integration](docs/guides/framework-integration.md) | Using the output from ML frameworks |
| [Troubleshooting](docs/troubleshooting.md) | Common detection problems |
| [Performance](docs/performance.md) | Benchmarks and cost of detection |
| [Python bindings](bindings/python/README.md) | The Python package, from a CI wheel (not on PyPI) |
| [Roadmap](docs/development/roadmap.md) | Open work |
| [Changelog](CHANGELOG.md) | Release history |
| [Contributing](CONTRIBUTING.md) | How to contribute |
| [Rust vs Cyrius benchmarks](docs/benchmarks-rust-v-cyrius.md) | The 2.0.0 port, compared with Rust 1.2.0 |

## Consumers

hoosh, daimon, Irfan, AgnosAI, tazama

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
