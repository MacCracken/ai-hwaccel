# /proc files from real machines

Read by `tests/tcyr/accel_test.tcyr`, relative to the repository root.

| file | from |
|---|---|
| `bus-pci-devices-renoir.txt` | `/proc/bus/pci/devices` on the dev host (AMD Renoir APU, Linux 7.3.9), the whole file |

One line per PCI device, tab-separated: bus and devfn, vendor and device ID,
IRQ, fourteen resource fields, and the bound driver's name (empty without
one). The format is `show_device()` in the kernel's `drivers/pci/proc.c`.
