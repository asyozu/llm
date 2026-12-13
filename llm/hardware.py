"""Check the target laptop and its OpenVINO GPU."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from dataclasses import dataclass


class HardwareError(RuntimeError):
    pass


@dataclass(frozen=True)
class MachineInfo:
    product: str
    cpu: str
    ram_gib: float
    windows_build: int
    gpu_name: str
    openvino_version: str
    npu_name: str = "Not detected"
    npu_driver: str = "Not detected"


def _system_value(key: str, name: str, fallback: str) -> str:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            value = str(winreg.QueryValueEx(handle, name)[0]).strip()
            if value:
                return value
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", fallback],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "Unknown"


def _ram_gib() -> float:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                "total_phys", "avail_phys", "total_page", "avail_page",
                "total_virtual", "avail_virtual", "avail_extended",
            )
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise HardwareError("Cannot read physical memory size.")
    return status.total_phys / 1024**3


def verify_machine() -> MachineInfo:
    if os.name != "nt":
        raise HardwareError("This runner supports Windows 11 x64 only.")
    product = _system_value(r"HARDWARE\DESCRIPTION\System\BIOS", "SystemProductName", "(Get-CimInstance Win32_ComputerSystemProduct).Name")
    cpu = _system_value(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)")
    ram = _ram_gib()
    build = sys.getwindowsversion().build
    if "UX3405CA" not in product.upper() or "ULTRA 5 225H" not in cpu.upper():
        raise HardwareError(f"Unsupported laptop/CPU: {product} / {cpu}. Expected UX3405CA with Core Ultra 5 225H.")
    if ram < 15 or build < 26100:
        raise HardwareError(f"Requires at least 15 GiB RAM and Windows build 26100; detected {ram:.1f} GiB, build {build}.")
    try:
        import openvino as ov

        core = ov.Core()
        devices = core.available_devices
        if not any(device == "GPU" or device.startswith("GPU.") for device in devices):
            raise HardwareError("OpenVINO cannot see the Intel GPU. Check the Intel Graphics driver.")
        def device_property(device: str, name: str, fallback: str) -> str:
            try:
                return str(core.get_property(device, name))
            except Exception:
                return fallback

        gpu = device_property("GPU", "FULL_DEVICE_NAME", "Intel GPU")
        # NPU information is optional; inference always uses the GPU.
        npu = driver = "Not detected"
        if any(device == "NPU" or device.startswith("NPU.") for device in devices):
            npu = device_property("NPU", "FULL_DEVICE_NAME", "Intel NPU")
            driver = device_property("NPU", "NPU_DRIVER_VERSION", "Unknown")
    except HardwareError:
        raise
    except Exception as exc:
        raise HardwareError(f"OpenVINO device detection failed: {exc}") from exc
    return MachineInfo(product, cpu, ram, build, gpu, str(ov.__version__), npu, driver)


def format_machine_info(info: MachineInfo) -> str:
    return (
        f"Laptop  : {info.product}\n"
        f"CPU     : {info.cpu}\n"
        f"RAM     : {info.ram_gib:.1f} GiB\n"
        f"Windows : build {info.windows_build}\n"
        f"GPU     : {info.gpu_name}\n"
        f"NPU     : {info.npu_name}\n"
        f"Driver  : {info.npu_driver}\n"
        f"OpenVINO: {info.openvino_version}\n"
        "Target  : Intel Arc GPU (OpenVINO)"
    )
