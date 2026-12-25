# `registry_detect_no_exec()` powers a D3cold GPU back on to read its link width

**Filed:** 2026-10-30 (found in the mihi 1.3.2 audit, finding U-1)
**Severity:** Low to medium. Nothing is spawned and no value is wrong. On a
hybrid-graphics laptop whose discrete GPU is powered off (D3cold), every
detection resumes the PCIe port above it and powers the GPU back up, which
costs latency and battery. That includes `registry_detect_no_exec()`, whose
callers use it because they want detection with no side effects. mihi
reaches it from `mihi_gpu_count()`, and `iam` calls that at login.
**Component:** `src/detect/pcie.cyr`: `enrich_pcie` → `enrich_pcie_at` →
`pcie_link_cap` → `_pcie_attr`
**Repos:** ai-hwaccel `2.5.5` · consumer mihi `1.3.2` · kernel source `v7.2`
**Status:** FIXED in ai-hwaccel 2.5.7. Archived. The bug and the fix both rest
on kernel source and a made-up device tree; neither has been seen on a real
hybrid laptop (roadmap, 2.6.x captures).

> **What 2.5.7 does.** `pcie_link_asleep` (`src/detect/pcie.cyr`) reads
> `power/runtime_status` and `power_state` of the device and of each bridge
> `pcie_link_cap` would visit. If any is suspended, suspending or in D3cold, the
> link is not read and `pcie_bw` stays `PROFILE_NONE`.
>
> **Every entry point skips it**, not only `registry_detect_no_exec()`. An
> ordinary detection woke the GPU just the same, and the value it bought is one
> optional field.
>
> **One more way to wake the card, not in this report.** For an AMD GPU,
> amdgpu's temperature, power, busy and `pp_dpm_mclk` attributes also resume the
> device on kernels before 6.13 (`pm_runtime_get_sync`; 6.13 and later use
> `pm_runtime_get_if_active` and fail the read instead). Skipping the link alone
> would have fixed nothing there, so `detect_rocm` skips those four for a
> sleeping card too. The card is still found, with its name, memory, PCI ID and
> gfx target: none of those reads wakes it.
>
> **Tests:** `test_asleep_gpu` and `test_asleep_walk`
> (tests/tcyr/topology_test.tcyr) build the tree and count opens with inotify:
> none of the skipped files is opened, and an awake device reads as before.

## Summary

`enrich_pcie` runs in every detection entry point,
`registry_detect_no_exec()` included (`src/registry.cyr`, after the
detectors). For each profile with a PCI address, `pcie_link_cap` reads:

- `max_link_width` of the device;
- `max_link_width` of up to four bridges above it (the AMD-switch clip);
- `current_link_width` or `current_link_speed` when a `max_*` read fails.

In no-exec mode only ROCm gives a profile a PCI address
(`src/detect/rocm.cyr:249`). CUDA does too (`cuda.cyr:343`), but it is
dropped without exec.

In the kernel, `max_link_width_show`, `current_link_width_show` and
`current_link_speed_show` all bracket their config read with
`pci_config_pm_runtime_get()` / `_put()` (drivers/pci/pci-sysfs.c, v7.2).
That function does two things (drivers/pci/pci.c):

```c
void pci_config_pm_runtime_get(struct pci_dev *pdev)
{
	struct device *dev = &pdev->dev;
	struct device *parent = dev->parent;

	if (parent)
		pm_runtime_get_sync(parent);     /* resumes a suspended parent bridge */
	pm_runtime_get_noresume(dev);
	pm_runtime_barrier(dev);
	if (pdev->current_state == PCI_D3cold)
		pm_runtime_resume(dev);          /* powers a D3cold device back on */
}
```

So when amdgpu has runtime-suspended a laptop dGPU into D3cold (BOCO), and
its root port with it, a detection resumes the root port and the GPU to read
a link width. Both drop back after their autosuspend delays. Reading the
same attribute of the bridges resumes *their* parents in turn.

`max_link_speed_show` takes no PM reference, so the `max_link_speed` reads
are not part of this.

## Evidence

**Source** (v7.2):

- `drivers/pci/pci-sysfs.c`: `max_link_width_show` ("We read
  PCI_EXP_LNKCAP, so we need the device to be accessible."),
  `current_link_speed_show`, `current_link_width_show`;
- `drivers/pci/pci.c`: `pci_config_pm_runtime_get`.

**Negative control** on a host with no D3cold device. Kernel
`7.2.11-arch1-1`, Ryzen 7 5800H. Three runtime-suspended functions
(`0000:04:00.1`, `.5`, `.6`, in D3hot, under an *active* root port
`0000:00:08.1`): reading `max_link_width` returned 16 for each, and each one's
`power/runtime_status` stayed `suspended`, with `power/runtime_active_time`
unchanged. That matches the source: a D3hot device under an active parent is
not resumed. The case that matters, a D3cold device or a suspended parent,
had no instance on that host.

**To reproduce** on a hybrid laptop with the dGPU idle:

```sh
d=/sys/bus/pci/devices/<dGPU bdf>
p=$(dirname "$(readlink -f "$d")")
cat "$d/power_state" "$d/power/runtime_status" "$p/power/runtime_status"   # D3cold suspended suspended
cat "$d/power/runtime_active_time"
cat "$d/max_link_width"
cat "$d/power/runtime_status" "$p/power/runtime_status"                     # active active
cat "$d/power/runtime_active_time"                                          # grew
```

## Proposed fix

Do not read a link attribute of a device that is asleep. Before
`pcie_link_cap` reads anything, read `power/runtime_status` of the device and
of each bridge it would visit. If any of them is `suspended` (or the
device's `power_state` is `D3cold`), skip PCIe enrichment for that profile
and leave `pcie_bw` unknown. Neither attribute takes a PM reference:

- `runtime_status_show` (drivers/base/power/sysfs.c) reports
  `dev->power.runtime_status`;
- `power_state_show` (pci-sysfs.c) reports `pdev->current_state`.

Whether exec-mode detection should keep the current behaviour is ai-hwaccel's
call. For `registry_detect_no_exec()` the skip is what its callers expect.
mihi, for one, never reads `pcie_bw`; it uses the name, memory, family and
type.

A test can point `enrich_pcie_at` at a fake tree where `power/runtime_status`
reads `suspended`, and assert that no `max_link_*` file was opened and the
profile's `pcie_bw` stays `PROFILE_NONE`.
