import pynvml as nv
import time
import csv
from datetime import datetime

nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)

print("GPU:", nv.nvmlDeviceGetName(gpu))

with open("gpu_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "timestamp", "temperature_c", "gpu_util_pct",
        "memory_util_pct", "vram_used_mb", "vram_total_mb",
        "power_w", "gpu_clock_mhz", "memory_clock_mhz"
    ])

    try:
        while True:
            temp = nv.nvmlDeviceGetTemperature(
                gpu, nv.NVML_TEMPERATURE_GPU
            )
            util = nv.nvmlDeviceGetUtilizationRates(gpu)
            mem = nv.nvmlDeviceGetMemoryInfo(gpu)
            power = nv.nvmlDeviceGetPowerUsage(gpu) / 1000
            clock = nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_GRAPHICS)
            mem_clock = nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM)

            used = mem.used / 1024**2
            total = mem.total / 1024**2

            writer.writerow([
                datetime.now().isoformat(),
                temp, util.gpu, util.memory,
                round(used, 2), round(total, 2),
                power, clock, mem_clock
            ])

            f.flush()

            print(
                f"Temp: {temp}°C | "
                f"GPU: {util.gpu}% | "
                f"VRAM: {used:.0f}/{total:.0f} MiB | "
                f"Power: {power:.1f}W | "
                f"Clock: {clock} MHz"
            )

            time.sleep(1)

    except KeyboardInterrupt:
        print("Monitoring stopped.")

    finally:
        nv.nvmlShutdown()