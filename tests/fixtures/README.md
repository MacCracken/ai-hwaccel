# Captured tool output

What each parser is tested against. Tests read these files relative to the
repository root, which is where CI runs them.

## Layout

One directory per tool or kernel interface. Where a file sits says how far to
trust it:

- `<tool>/<hardware>…` is a **real capture**: what the tool printed on that
  hardware, byte for byte, apart from removed serial numbers.
- `<tool>/from-docs/…` was **written by hand** in the shape the vendor
  documents. It shows that the parser reads that shape, not that the tool
  prints it, and the numbers in it are made up. A real capture replaces it.

| directory | what makes the output | parser |
|---|---|---|
| `nvidia-smi/` | the query in `_NVSMI_QUERY` (`src/detect/cuda.cyr`), and `nvidia-smi nvlink -s` | `cuda.cyr`, `interconnect.cyr` |
| `hl-smi/` | `hl-smi --query-aip=index,name,memory.total,memory.free --format=csv,noheader,nounits` | `gaudi.cyr` |
| `neuron-ls/` | `neuron-ls --json-output` | `neuron.cyr` |
| `xpu-smi/` | `xpu-smi discovery --dump 1,2,16,24` | `intel.cyr` |
| `cerebras-cli/` | `cerebras_cli system-info` | `cloud_asic.cyr` |
| `gc-info/` | `gc-info -d 0 -i` | `cloud_asic.cyr` |
| `system-profiler/` | `system_profiler SPHardwareDataType` | `apple.cyr` |
| `vulkaninfo/` | `vulkaninfo --summary` and `vulkaninfo` ([its README](vulkaninfo/README.md)) | `vulkan.cyr` |
| `sysfs/` | amdgpu and KFD files ([its README](sysfs/README.md)) | `rocm.cyr` |
| `proc/` | `/proc/bus/pci/devices` ([its README](proc/README.md)) | `platform.cyr` |

Single fields and garbled lines, such as a memory size of `N/A`, stay inline in
the tests: they are not output anybody captured.

## Adding a capture

A capture of any tool above on hardware that has only a `from-docs` file, or on
a newer driver, is the most useful contribution there is. The hardware we want
most is in the [roadmap](../../docs/development/roadmap.md).

1. Run the command from the table and save stdout to a file, unedited:

   ```sh
   nvidia-smi --query-gpu=index,memory.total,memory.used,memory.free,compute_cap,driver_version,name,temperature.gpu,power.draw,utilization.gpu,clocks.max.memory,pci.device_id,pci.bus_id --format=csv,noheader,nounits > h100-x8.csv
   ```

   On Windows redirect from `cmd.exe`; PowerShell re-encodes the output.
2. Replace serial numbers and UUIDs with `(removed)`, and look for host names
   and process command lines (`neuron-ls` prints them). Change nothing else.
3. Add it as `tests/fixtures/<tool>/<hardware>.<ext>`, with a line in the table
   below: the machine, the tool's version and the date.
4. If you can, add a test next to the parser's others in `gpu_parser_test.tcyr`,
   `backend_test.tcyr` or `accel_test.tcyr`. The file alone is welcome too.

## Real captures

`vulkaninfo/`, `sysfs/` and `proc/` list theirs in their own READMEs.

| file | from |
|---|---|
| `system-profiler/m5-pro.txt` | MacBook Pro (Mac17,8), Apple M5 Pro, 48 GB, macOS 27.2.1, 2026-12-24 |
| `system-profiler/intel-i7-7820hq.txt` | MacBook Pro (MacBookPro14,3), Intel Core i7-7820HQ, 16 GB, macOS 13.7.8, 2026-12-24 |

## Written from documentation

| file | shows |
|---|---|
| `nvidia-smi/from-docs/query-*.csv` | rows of `_NVSMI_QUERY`: one GPU (`rtx4090`), two (`a100-sxm4-x2`, `h100-x2`), Grace Hopper's HBM (`gh200-*`), and unified memory, which prints no size (`gb10`, `jetson-thor`) |
| `nvidia-smi/from-docs/query-{gpu-lost,h100-unknown-error,a100-node-unreadable}.csv` | GPUs whose fields NVML cannot read |
| `nvidia-smi/from-docs/query-k80-no-compute-cap.csv` | the query without `compute_cap`, for drivers before R510 |
| `nvidia-smi/from-docs/query-rtx4090-and-lost-gpu.txt`, `error-*.txt` | the messages nvidia-smi prints on stdout when it fails |
| `nvidia-smi/from-docs/nvlink-s-h100.txt` | `nvidia-smi nvlink -s`, two H100 SXM with 18 links each: a `GPU N: <name> (UUID: …)` line, then `Link N: <rate> GB/s` per link |
| `nvidia-smi/from-docs/nvlink-s-3090-unbridged.txt` | the same for two RTX 3090 without a bridge: links that are not up print `<inactive>` |
| `hl-smi/from-docs/query-aip.csv` | Intel Gaudi's docs: boards HL-225 (Gaudi2), HL-325L and HL-338 (Gaudi3 OAM and PCIe), memory in MiB |
| `neuron-ls/from-docs/trn1.json` | AWS Neuron's `neuron-ls` docs, 2 of a trn1's 16 devices: one object per device with `neuron_device`, `bdf`, `connected_to`, `nc_count`, `memory_size` (bytes) and `neuron_processes`; no key names the chip. A process `command` holds escaped quotes and a `}` on purpose: it is free text, and a key inside it must not be read as the device's |
| `neuron-ls/from-docs/trn2.json` | the same docs' trn2 example, on one line: 8 NeuronCores and 96 GiB a device |
| `xpu-smi/from-docs/discovery-dump-*.csv` | the XPU Manager V1.x user guide's CSV: a header of property labels, then a quoted row per device; also with the columns in another order and CRLF, with a daemon message after the rows, and with no device |
| `xpu-smi/from-docs/error-service-status.txt` | the error it prints with exit status 0 |
| `cerebras-cli/from-docs/*`, `gc-info/from-docs/*` | a memory line and an error each, from the public SDK documentation |
| `system-profiler/from-docs/*` | an M4 Pro and an M2, in the shape of the real captures beside them |
| `vulkaninfo/from-docs/uhd620-1.1-layout.txt` | vulkaninfo 1.1's layout: `GPU0` without a colon, `memoryHeapCount`, `VK_` prefixes |
| `vulkaninfo/from-docs/{arc-a770,adl-gt2-24gib-heap,rtx3080-heaps}.txt` | a discrete GPU, a shared heap above 4 GiB, and NVIDIA's second device-local heap (the BAR window) |
| `vulkaninfo/from-docs/{lavapipe-gpu1-summary,uhd600-layered-api}.txt` | a CPU device, and a later struct that repeats the first one's keys |
| `sysfs/from-docs/pp_dpm_mclk-navi31.txt` | amdgpu's memory-clock levels on an RDNA3 card |
| `proc/from-docs/bus-pci-devices-groq.txt` | two GroqCards, the second without a driver, and two decoys. `1de0:0000` is from groqflow's `get_num_chips_available` and the PCI ID database; the driver's name, `groq`, is a guess that nothing reads |
