"""System helpers for the runner: core lists, resident memory, available memory, shell, load monitor."""
import os
import subprocess
import time


def _parse_cores(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _rss_bytes():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return float("inf")


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def monitor(out_dir, stop):
    with open(out_dir / "monitor.log", "a") as f:
        while not stop.wait(60):
            la = os.getloadavg()
            f.write(f"{time.strftime('%F %T')} load {la[0]:.2f} {la[1]:.2f} {la[2]:.2f} "
                    f"memavail_gb {_mem_available_gb():.1f}\n")
            f.flush()
