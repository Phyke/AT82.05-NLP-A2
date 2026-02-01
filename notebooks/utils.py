import platform
import sys
from pathlib import Path

import psutil
import torch
import torchvision


class SystemConfigPrinter:
    def __init__(self, width: int = 14) -> None:
        self.width = width

    def line(self, label: str, value: str) -> None:
        print(f"{label:<{self.width}} {value}")

    def section(self, title: str) -> None:
        print("\n" + "═" * 60)
        print(title)
        print("═" * 60)

    def subsection(self, title: str) -> None:
        print("─" * 60)
        print(title)
        print("─" * 60)

    def query_windows_registry_cpu_name(self) -> str | None:
        try:
            import winreg  #  # noqa: PLC0415

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0")
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return value.strip()
        except (OSError, FileNotFoundError, ImportError):
            return None

    def get_cpu_name(self) -> str:
        system = platform.system()
        if system == "Windows":
            name = self.query_windows_registry_cpu_name()
            return name or platform.processor()
        if system == "Linux":
            try:
                with Path("/proc/cpuinfo").open() as f:
                    for line in f:
                        if "model name" in line:
                            return line.split(":", 1)[1].strip()
            except (FileNotFoundError, OSError):
                return platform.processor()
        return platform.processor()

    def system_group(self) -> None:
        self.section("System")
        self.line("OS", f"{platform.system()} {platform.release()} ({platform.version()})")
        self.line("Architecture", platform.machine())
        self.line("Processor", self.get_cpu_name())
        physical_cores = psutil.cpu_count(logical=False) or "N/A"
        logical_cores = psutil.cpu_count(logical=True) or "N/A"
        self.line("CPU Cores", f"{physical_cores} Physical / {logical_cores} Logical")
        self.line("RAM", f"{psutil.virtual_memory().total / (1024**3):.2f} GB")

    def python_env_group(self) -> None:
        self.section("Python Environment")
        self.line("Python", sys.version.split()[0])
        self.line("PyTorch", torch.__version__)
        self.line("TorchVision", torchvision.__version__)
        self.line("CUDA Avail", str(torch.cuda.is_available()))

    def gpu_group(self) -> None:
        self.section("GPU")
        if not torch.cuda.is_available():
            self.line("Status", "No GPU/CUDA Detected")
            return
        try:
            device_idx: int = torch.cuda.current_device()
            self.line("Device Count", str(torch.cuda.device_count()))
            self.line("Device Index", str(device_idx))
            self.line("Device Name", torch.cuda.get_device_name(device_idx))
            driver_version_fn = getattr(torch.cuda, "driver_version", None)
            driver_version = driver_version_fn() if callable(driver_version_fn) else None
            self.line("CUDA Toolkit", str(torch.version.cuda))
            self.line("CUDA Driver", str(driver_version if driver_version is not None else "N/A"))
            self.line("cuDNN Ver", str(torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else "N/A"))
            capability: tuple[int, int] = torch.cuda.get_device_capability(device_idx)
            self.line("Compute Cap", f"{capability[0]}.{capability[1]}")
            try:
                free_mem, total_mem = torch.cuda.mem_get_info(device_idx)
            except TypeError:
                free_mem, total_mem = torch.cuda.mem_get_info()
            except (RuntimeError, ValueError):
                free_mem, total_mem = None, None
            if free_mem is not None and total_mem:
                gb: float = 1024**3
                used_mem = total_mem - free_mem
                self.line("VRAM", f"{free_mem / gb:.2f} GB Free / {used_mem / gb:.2f} GB Used / {total_mem / gb:.2f} GB Total")
                self.line("VRAM Usage", f"{(used_mem / total_mem) * 100:.1f}%")
            else:
                self.line("VRAM", "N/A")
        except (AttributeError, RuntimeError) as e:
            self.line("Error", f"{e}")

    def backend_group(self) -> None:
        self.section("Backend")
        if not torch.cuda.is_available():
            self.line("CUDA", "N/A")
            return
        self.subsection("CUDA (MatMul)")
        self.line("TF32", str(torch.backends.cuda.matmul.allow_tf32))
        self.line("FP16 Reduced", str(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
        self.line("BF16", str(torch.cuda.is_bf16_supported()))
        if hasattr(torch.backends.cuda, "flash_sdp_enabled"):
            self.line("Flash SDP", str(torch.backends.cuda.flash_sdp_enabled()))
        if hasattr(torch.backends.cuda, "mem_efficient_sdp_enabled"):
            self.line("Mem Eff SDP", str(torch.backends.cuda.mem_efficient_sdp_enabled()))
        if hasattr(torch.backends.cuda, "math_sdp_enabled"):
            self.line("Math SDP", str(torch.backends.cuda.math_sdp_enabled()))
        self.subsection("cuDNN (Convs)")
        self.line("Version", str(torch.backends.cudnn.version() or "N/A"))
        self.line("Enabled", str(torch.backends.cudnn.enabled))
        self.line("TF32", str(torch.backends.cudnn.allow_tf32))
        self.line("Benchmark", str(torch.backends.cudnn.benchmark))
        self.line("Deterministic", str(torch.backends.cudnn.deterministic))

    def print_config(self) -> None:
        self.system_group()
        self.python_env_group()
        self.gpu_group()
        self.backend_group()
