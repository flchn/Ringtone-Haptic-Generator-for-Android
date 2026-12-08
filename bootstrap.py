# ==============================================================================
# RINGTONE HAPTIC GENERATOR FOR ANDROID — bootstrap.py
# Standard-library-only runtime guard, hardware-agnostic GPU prober
# (NVIDIA CUDA, AMD ROCm/DirectML, Intel XPU, Apple Silicon MPS, CPU),
# uv-powered Managed Environment Launcher (for .exe/.msi/.dmg/.deb/.rpm/.AppImage),
# and direct-run dev bootstrapper.
# ==============================================================================

from __future__ import annotations

import os
import sys
import glob
import json
import types
import shutil
import platform
import threading
import subprocess
import importlib.util
import tkinter as tk
from tkinter import ttk


APP_ID = "RingtoneHapticGenerator"
APP_DISPLAY_NAME = "Ringtone Haptic Generator for Android"
ENV_SCHEMA_VERSION = "1.0.0"
MANAGED_PYTHON_VERSION = "3.12"

# Pre-built audio/DSP/UI dependencies (installed alongside PyTorch & Demucs)
PREBUILT_PACKAGES: dict[str, str] = {
    "customtkinter": "customtkinter",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "mutagen": "mutagen",
    "numpy": "numpy",
    "scipy": "scipy",
    "einops": "einops",
    "julius": "julius",
    "lameenc": "lameenc",
    "yaml": "pyyaml",
    "tqdm": "tqdm",
    "huggingface_hub": "huggingface-hub",
    "safetensors": "safetensors",
    "openunmix": "openunmix",
    "dora": "dora-search",
}

TORCH_CUDA_INDEXES = (
    "https://download.pytorch.org/whl/cu128",
    "https://download.pytorch.org/whl/cu126",
    "https://download.pytorch.org/whl/cu124",
    "https://download.pytorch.org/whl/cu121",
)

TORCH_ROCM_INDEXES = (
    "https://download.pytorch.org/whl/rocm6.3",
    "https://download.pytorch.org/whl/rocm6.2",
)

TORCH_XPU_INDEXES = (
    "https://download.pytorch.org/whl/xpu",
)

# Choices shown in the Packaged First-Launch Setup dropdown
BACKEND_CHOICES: list[tuple[str, str]] = [
    ("Auto-Detect Hardware (Recommended)", "auto"),
    ("NVIDIA GPU — CUDA 12.8 (RTX 50 / 40 / 30)", "cu128"),
    ("NVIDIA GPU — CUDA 12.6 (Legacy Drivers)", "cu126"),
    ("AMD GPU — ROCm (Linux)", "rocm6.3"),
    ("Intel GPU — XPU (Arc / Core Ultra)", "xpu"),
    ("CPU Only (Smallest Download ~250 MB)", "cpu"),
]


# ==============================================================================
# SHARED PATH & OS HELPERS
# ==============================================================================
def _creation_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def get_bundle_dir() -> str:
    """Resolves the bundled resource folder in both frozen (PyInstaller) and dev mode."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_user_data_dir() -> str:
    """Returns a writable per-user directory for the managed Python runtime & venv."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, APP_ID)
    if sys.platform == "darwin":
        return os.path.expanduser(f"~/Library/Application Support/{APP_ID}")
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "ringtone-haptic-generator")


def get_venv_python(venv_dir: str, gui: bool = False) -> str:
    """Returns python.exe / pythonw.exe (Windows) or bin/python3 (macOS/Linux)."""
    if sys.platform == "win32":
        exe = "pythonw.exe" if gui else "python.exe"
        return os.path.join(venv_dir, "Scripts", exe)
    return os.path.join(venv_dir, "bin", "python3")


def find_uv_binary() -> str | None:
    """Finds the bundled `uv` binary inside the package, or falls back to PATH."""
    uv_name = "uv.exe" if sys.platform == "win32" else "uv"
    bundle_dir = get_bundle_dir()
    candidates = [
        os.path.join(bundle_dir, "bin", uv_name),
        os.path.join(bundle_dir, uv_name),
        os.path.join(os.path.dirname(sys.executable), "bin", uv_name),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return shutil.which("uv")


# ==============================================================================
# HARDWARE-AGNOSTIC GPU PROBER
# ==============================================================================
class HardwareProber:
    """Probes host GPU hardware across Windows, Linux, and macOS using stdlib only."""

    _VIRTUAL_GPU_KEYWORDS = (
        "microsoft basic",
        "microsoft remote",
        "vmware",
        "virtualbox",
        "virtio",
        "qxl",
        "hyper-v",
        "parsec",
        "citrix",
        "llvmpipe",
        "software",
    )

    @staticmethod
    def _run_probe_cmd(cmd: list[str], timeout: float = 6.0) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=_creation_flags(),
            )
            return proc.returncode, proc.stdout.strip()
        except Exception:
            return -1, ""

    @classmethod
    def _find_nvidia_smi(cls) -> str | None:
        exe = shutil.which("nvidia-smi")
        if exe:
            return exe
        if sys.platform == "win32":
            candidates = (
                os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
                os.path.join(
                    os.environ.get("ProgramFiles", r"C:\Program Files"),
                    "NVIDIA Corporation",
                    "NVSMI",
                    "nvidia-smi.exe",
                ),
            )
            for path in candidates:
                if os.path.isfile(path):
                    return path
        return None

    @classmethod
    def _probe_windows_gpus(cls) -> list[str]:
        gpus: list[str] = []
        rc, out = cls._run_probe_cmd(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
            ],
            timeout=8.0,
        )
        if rc == 0 and out:
            gpus = [line.strip() for line in out.splitlines() if line.strip()]
            if gpus:
                return gpus

        if shutil.which("wmic"):
            rc, out = cls._run_probe_cmd(
                ["wmic", "path", "win32_VideoController", "get", "name"],
                timeout=6.0,
            )
            if rc == 0 and out:
                gpus = [
                    line.strip()
                    for line in out.splitlines()
                    if line.strip() and line.strip().lower() != "name"
                ]
        return gpus

    @classmethod
    def _probe_linux_gpus(cls) -> tuple[list[str], set[str]]:
        gpus: list[str] = []
        drm_vendors: set[str] = set()

        if shutil.which("lspci"):
            rc, out = cls._run_probe_cmd(["lspci"], timeout=6.0)
            if rc == 0 and out:
                for line in out.splitlines():
                    low = line.lower()
                    if any(tag in low for tag in ("vga", "3d controller", "display controller")):
                        parts = line.split(":", 2)
                        desc = parts[-1].strip() if len(parts) >= 2 else line.strip()
                        if desc:
                            gpus.append(desc)

        for vendor_path in sorted(glob.glob("/sys/class/drm/card[0-9]*/device/vendor")):
            try:
                with open(vendor_path, "r", encoding="utf-8") as fh:
                    vid = fh.read().strip().lower()
                    if vid:
                        drm_vendors.add(vid)
            except OSError:
                continue

        if not gpus and drm_vendors:
            vendor_map = {
                "0x10de": "NVIDIA PCI Display Adapter (0x10de)",
                "0x1002": "AMD PCI Display Adapter (0x1002)",
                "0x8086": "Intel PCI Display Adapter (0x8086)",
            }
            for vid in sorted(drm_vendors):
                if vid in vendor_map:
                    gpus.append(vendor_map[vid])

        return gpus, drm_vendors

    @classmethod
    def probe_gpu_hardware(cls) -> dict[str, object]:
        """Returns dict: {vendor, gpus, backend, probe_source}."""
        if sys.platform == "darwin":
            arch = platform.machine().lower()
            rc, brand = cls._run_probe_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=4.0)
            chip_name = brand if (rc == 0 and brand) else f"macOS ({arch})"
            if arch in ("arm64", "aarch64"):
                return {
                    "vendor": "apple",
                    "gpus": [chip_name],
                    "backend": "MPS (Apple Silicon)",
                    "probe_source": "macOS Darwin",
                }
            return {
                "vendor": "cpu",
                "gpus": [chip_name],
                "backend": "CPU (macOS x86_64)",
                "probe_source": "macOS Darwin",
            }

        nvidia_smi = cls._find_nvidia_smi()
        if nvidia_smi:
            rc, out = cls._run_probe_cmd(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                timeout=5.0,
            )
            if rc == 0 and out:
                nv_gpus = [line.strip() for line in out.splitlines() if line.strip()]
                if nv_gpus:
                    return {
                        "vendor": "nvidia",
                        "gpus": nv_gpus,
                        "backend": "CUDA (NVIDIA)",
                        "probe_source": "nvidia-smi",
                    }

        detected_gpus: list[str] = []
        drm_vendors: set[str] = set()
        probe_source = "OS Probe"

        if sys.platform == "win32":
            detected_gpus = cls._probe_windows_gpus()
            probe_source = "Windows WMI/CIM"
        elif sys.platform.startswith("linux"):
            detected_gpus, drm_vendors = cls._probe_linux_gpus()
            probe_source = "Linux lspci / DRM"

        physical_gpus = [
            g for g in detected_gpus
            if not any(vk in g.lower() for vk in cls._VIRTUAL_GPU_KEYWORDS)
        ]
        joined_names = " | ".join(physical_gpus).lower()

        if "0x10de" in drm_vendors or any(
            k in joined_names
            for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "titan", "blackwell", "ada", "ampere")
        ):
            return {
                "vendor": "nvidia",
                "gpus": physical_gpus or ["NVIDIA GPU"],
                "backend": "CUDA (NVIDIA)",
                "probe_source": probe_source,
            }

        if "0x1002" in drm_vendors or any(
            k in joined_names for k in ("amd", "radeon", "instinct", "ati ", "rx ", "firepro")
        ):
            backend_name = (
                "ROCm (AMD Linux)"
                if sys.platform.startswith("linux")
                else "ROCm / DirectML (AMD Windows)"
            )
            return {
                "vendor": "amd",
                "gpus": physical_gpus or ["AMD Radeon GPU"],
                "backend": backend_name,
                "probe_source": probe_source,
            }

        if "0x8086" in drm_vendors or any(
            k in joined_names
            for k in ("intel", "arc", "iris", "core ultra", "uhd graphics", "xe graphics", "data center gpu")
        ):
            return {
                "vendor": "intel",
                "gpus": physical_gpus or ["Intel GPU"],
                "backend": "XPU (Intel Arc / Core Ultra)",
                "probe_source": probe_source,
            }

        return {
            "vendor": "cpu",
            "gpus": detected_gpus or ["No discrete GPU detected"],
            "backend": "CPU Fallback",
            "probe_source": probe_source,
        }


# ==============================================================================
# PACKAGED LAUNCHER (USED BY .EXE / .MSI / .DMG / .DEB / .RPM / .APPIMAGE)
# ==============================================================================
class ManagedEnvLauncher:
    """
    Bootstraps a completely self-contained Python 3.12 + PyTorch environment
    inside the user's writable AppData directory using a bundled `uv` binary.
    No system Python installation required.
    """

    @staticmethod
    def _find_app_main() -> str:
        bundle_dir = get_bundle_dir()
        for candidate in (
            os.path.join(bundle_dir, "app", "main.py"),
            os.path.join(bundle_dir, "main.py"),
        ):
            if os.path.isfile(candidate):
                return candidate
        raise FileNotFoundError(f"Could not locate app/main.py inside {bundle_dir}")

    @staticmethod
    def _is_env_ready(venv_dir: str, stamp_path: str) -> bool:
        if "--setup" in sys.argv:
            return False
        if not os.path.isfile(stamp_path):
            return False
        if not os.path.isfile(get_venv_python(venv_dir, gui=False)):
            return False
        try:
            with open(stamp_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data.get("version") == ENV_SCHEMA_VERSION
        except Exception:
            return False

    @classmethod
    def _spawn_app(cls, venv_dir: str) -> None:
        app_main = cls._find_app_main()
        py_gui = get_venv_python(venv_dir, gui=True)
        if not os.path.isfile(py_gui):
            py_gui = get_venv_python(venv_dir, gui=False)

        env = os.environ.copy()
        bundle_bin = os.path.join(get_bundle_dir(), "bin")
        if os.path.isdir(bundle_bin):
            env["RINGTONE_HAPTIC_BUNDLE_BIN"] = bundle_bin

        extra_args = [a for a in sys.argv[1:] if a != "--setup"]
        subprocess.Popen(
            [py_gui, app_main, "--managed-env", *extra_args],
            cwd=os.path.dirname(app_main),
            env=env,
        )

    @classmethod
    def _install_torch_with_uv(
        cls,
        uv_bin: str,
        venv_py: str,
        selected_backend: str,
        hw_info: dict[str, object],
        uv_env: dict[str, str],
        run_stream,
        append_log,
    ) -> str:
        """Installs PyTorch + TorchAudio via `uv pip install --torch-backend=...` with safe fallbacks."""
        vendor = str(hw_info["vendor"])

        # macOS always uses standard PyPI wheels (MPS on Apple Silicon, CPU on Intel)
        if sys.platform == "darwin":
            append_log(">>> macOS detected: installing PyTorch (Apple Silicon MPS / macOS native)...")
            rc = run_stream(
                [uv_bin, "pip", "install", "--python", venv_py, "torch", "torchaudio"],
                env=uv_env,
            )
            if rc != 0:
                raise RuntimeError("Failed to install PyTorch on macOS.")
            return "mps" if vendor == "apple" else "cpu"

        # 1. Primary attempt using uv's native --torch-backend flag
        backend_arg = selected_backend
        append_log(f">>> Downloading PyTorch & TorchAudio online (--torch-backend={backend_arg})...")
        rc = run_stream(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                venv_py,
                "torch",
                "torchaudio",
                f"--torch-backend={backend_arg}",
            ],
            env=uv_env,
        )
        if rc == 0:
            append_log(f">>> Installed PyTorch successfully (backend: {backend_arg}).")
            return backend_arg

        # 2. Targeted fallbacks if the user picked a specific GPU backend or auto hit an edge case
        fallback_indexes: tuple[str, ...] = ()
        if backend_arg.startswith("cu") or (backend_arg == "auto" and vendor == "nvidia"):
            fallback_indexes = TORCH_CUDA_INDEXES
        elif backend_arg.startswith("rocm") or (backend_arg == "auto" and vendor == "amd"):
            fallback_indexes = TORCH_ROCM_INDEXES
        elif backend_arg == "xpu" or (backend_arg == "auto" and vendor == "intel"):
            fallback_indexes = TORCH_XPU_INDEXES

        for idx_url in fallback_indexes:
            append_log(f">>> Retrying PyTorch from official index: {idx_url}")
            rc = run_stream(
                [
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    venv_py,
                    "torch",
                    "torchaudio",
                    "--index-url",
                    idx_url,
                ],
                env=uv_env,
            )
            if rc == 0:
                append_log(f">>> Installed PyTorch from {idx_url}.")
                return idx_url.rsplit("/", 1)[-1]

        # 3. Universal CPU fallback so installation never leaves the user stuck
        append_log(">>> GPU wheel index unavailable for this system; falling back to CPU PyTorch...")
        rc = run_stream(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                venv_py,
                "torch",
                "torchaudio",
                "--torch-backend=cpu",
            ],
            env=uv_env,
        )
        if rc != 0:
            raise RuntimeError("Failed to install PyTorch & TorchAudio.")
        return "cpu"

    @classmethod
    def run(cls) -> None:
        """Main entry point called by launcher.py."""
        data_dir = get_user_data_dir()
        venv_dir = os.path.join(data_dir, "venv")
        stamp_path = os.path.join(data_dir, "env_ready.json")

        # Fast path: environment already exists and matches version -> launch immediately!
        if cls._is_env_ready(venv_dir, stamp_path):
            cls._spawn_app(venv_dir)
            return

        os.makedirs(data_dir, exist_ok=True)
        uv_bin = find_uv_binary()
        hw_info = HardwareProber.probe_gpu_hardware()

        # Build Dark First-Launch Setup Window
        root = tk.Tk()
        root.title(f"{APP_DISPLAY_NAME} • First-Launch AI Engine Setup")
        root.geometry("740x520")
        root.configure(bg="#121316")
        root.resizable(True, True)

        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        tk.Label(
            root,
            text=f"✦  {APP_DISPLAY_NAME} — First-Launch Setup",
            font=("Segoe UI", 15, "bold"),
            fg="#E3E2E6",
            bg="#121316",
            anchor="w",
        ).pack(fill="x", padx=22, pady=(18, 4))

        gpus = hw_info["gpus"]
        gpu_text = ", ".join(gpus) if isinstance(gpus, list) and gpus else "Unknown"
        lbl_hw = tk.Label(
            root,
            text=f"Detected Hardware: {gpu_text}  •  Recommended: {hw_info['backend']}",
            font=("Segoe UI", 10),
            fg="#A8C7FA",
            bg="#121316",
            anchor="w",
        )
        lbl_hw.pack(fill="x", padx=22, pady=(0, 10))

        # Backend selector row
        ctrl_row = tk.Frame(root, bg="#1B1B1F")
        ctrl_row.pack(fill="x", padx=22, pady=(0, 10))

        tk.Label(
            ctrl_row,
            text="PyTorch Engine:",
            font=("Segoe UI", 10, "bold"),
            fg="#E3E2E6",
            bg="#1B1B1F",
        ).pack(side="left", padx=(12, 8), pady=10)

        label_to_code = {lbl: code for lbl, code in BACKEND_CHOICES}
        choice_labels = [lbl for lbl, _ in BACKEND_CHOICES]
        if sys.platform == "darwin":
            choice_labels = ["Auto-Detect Hardware (Recommended)"]

        backend_var = tk.StringVar(value=choice_labels[0])
        combo = ttk.Combobox(
            ctrl_row,
            textvariable=backend_var,
            values=choice_labels,
            state="readonly",
            width=42,
        )
        combo.pack(side="left", padx=(0, 12), pady=10)

        install_btn = tk.Button(
            ctrl_row,
            text="Install & Launch",
            font=("Segoe UI", 10, "bold"),
            bg="#A8C7FA",
            fg="#062E6F",
            activebackground="#D3E3FD",
            relief="flat",
            padx=16,
            pady=5,
            cursor="hand2",
        )
        install_btn.pack(side="right", padx=(0, 12), pady=10)

        lbl_status = tk.Label(
            root,
            text="Downloads Python 3.12, PyTorch, Demucs & Audio DSP directly from official servers (internet required).",
            font=("Segoe UI", 9),
            fg="#C4C6D0",
            bg="#121316",
            anchor="w",
        )
        lbl_status.pack(fill="x", padx=22, pady=(0, 8))

        pbar = ttk.Progressbar(root, mode="indeterminate")
        pbar.pack(fill="x", padx=22, pady=(0, 10))

        log_box = tk.Text(
            root,
            bg="#1B1B1F",
            fg="#A8C7FA",
            font=("Consolas", 9),
            relief="flat",
            padx=12,
            pady=10,
            state="disabled",
        )
        log_box.pack(fill="both", expand=True, padx=22, pady=(0, 18))

        state = {"ok": False, "running": False}

        def append_log(text: str) -> None:
            def _u() -> None:
                log_box.configure(state="normal")
                log_box.insert("end", text + "\n")
                log_box.see("end")
                log_box.configure(state="disabled")

            root.after(0, _u)

        def set_status(text: str) -> None:
            root.after(0, lambda: lbl_status.configure(text=text))

        def run_stream(cmd_args: list[str], env: dict[str, str] | None = None) -> int:
            proc = subprocess.Popen(
                cmd_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=_creation_flags(),
            )
            if proc.stdout is not None:
                for line in proc.stdout:
                    append_log(line.rstrip())
            proc.wait()
            return proc.returncode

        def start_install() -> None:
            if state["running"]:
                return
            state["running"] = True
            install_btn.configure(state="disabled", text="Installing...")
            combo.configure(state="disabled")
            pbar.start(12)

            chosen_code = label_to_code.get(backend_var.get(), "auto")

            def _worker() -> None:
                try:
                    if not uv_bin:
                        raise RuntimeError(
                            "Bundled 'uv' executable not found. Place uv/uv.exe in the 'bin/' folder "
                            "or install uv on PATH."
                        )

                    uv_env = os.environ.copy()
                    uv_env["UV_PYTHON_INSTALL_DIR"] = os.path.join(data_dir, "python")
                    uv_env["UV_CACHE_DIR"] = os.path.join(data_dir, "uv-cache")
                    uv_env["UV_NO_PROGRESS"] = "1"

                    append_log(f">>> Data Directory: {data_dir}")
                    append_log(f">>> OS: {platform.system()} {platform.release()} ({platform.machine()})")
                    append_log(f">>> Hardware Probe ({hw_info['probe_source']}): {gpu_text}")

                    # Step 1: Install managed standalone Python 3.12
                    set_status("Step 1/4 • Downloading standalone Python 3.12 runtime...")
                    append_log(f">>> Installing managed Python {MANAGED_PYTHON_VERSION} via uv...")
                    rc = run_stream(
                        [uv_bin, "python", "install", MANAGED_PYTHON_VERSION],
                        env=uv_env,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Failed to install managed Python {MANAGED_PYTHON_VERSION}.")

                    # Step 2: Create clean isolated venv
                    set_status("Step 2/4 • Creating isolated Python 3.12 virtual environment...")
                    append_log(f">>> Creating virtual environment at: {venv_dir}")
                    rc = run_stream(
                        [
                            uv_bin,
                            "venv",
                            venv_dir,
                            "--python",
                            MANAGED_PYTHON_VERSION,
                            "--managed-python",
                            "--clear",
                        ],
                        env=uv_env,
                    )
                    if rc != 0:
                        raise RuntimeError("Failed to create virtual environment.")

                    venv_py = get_venv_python(venv_dir, gui=False)

                    # Step 3: Download hardware-matched PyTorch & TorchAudio online
                    set_status("Step 3/4 • Downloading GPU-matched PyTorch & TorchAudio...")
                    installed_backend = cls._install_torch_with_uv(
                        uv_bin=uv_bin,
                        venv_py=venv_py,
                        selected_backend=chosen_code,
                        hw_info=hw_info,
                        uv_env=uv_env,
                        run_stream=run_stream,
                        append_log=append_log,
                    )

                    # Step 4: Install Audio DSP, UI & Demucs wheels
                    set_status("Step 4/4 • Installing Audio DSP, CustomTkinter & Demucs...")
                    pkgs = list(PREBUILT_PACKAGES.values())
                    append_log(f">>> Installing DSP & UI wheels: {', '.join(pkgs)}")
                    rc = run_stream(
                        [uv_bin, "pip", "install", "--python", venv_py, *pkgs],
                        env=uv_env,
                    )
                    if rc != 0:
                        raise RuntimeError("Failed to install DSP/UI packages.")

                    append_log(">>> Installing demucs (--no-deps)...")
                    rc = run_stream(
                        [uv_bin, "pip", "install", "--python", venv_py, "--no-deps", "demucs"],
                        env=uv_env,
                    )
                    if rc != 0:
                        raise RuntimeError("Failed to install demucs.")

                    # Optional: install FFmpeg on Windows if missing
                    if sys.platform == "win32" and shutil.which("ffmpeg") is None and shutil.which("winget"):
                        append_log(">>> FFmpeg not found on PATH. Installing via Windows Winget...")
                        run_stream(
                            [
                                "winget",
                                "install",
                                "--id",
                                "Gyan.FFmpeg",
                                "-e",
                                "--silent",
                                "--accept-package-agreements",
                                "--accept-source-agreements",
                            ]
                        )

                    # Write environment stamp
                    with open(stamp_path, "w", encoding="utf-8") as fh:
                        json.dump(
                            {
                                "version": ENV_SCHEMA_VERSION,
                                "python": MANAGED_PYTHON_VERSION,
                                "backend": installed_backend,
                            },
                            fh,
                            indent=2,
                        )

                    append_log(f"\n>>> Setup complete ({installed_backend})! Launching {APP_DISPLAY_NAME}...")
                    set_status("Setup complete! Launching application...")
                    state["ok"] = True
                    root.after(700, root.destroy)

                except Exception as exc:
                    state["running"] = False
                    append_log(f"\n[ERROR] Setup failed: {exc}")
                    set_status("Setup failed. Check log above and click 'Retry Install'.")
                    root.after(0, lambda: pbar.stop())
                    root.after(0, lambda: combo.configure(state="readonly"))
                    root.after(0, lambda: install_btn.configure(state="normal", text="Retry Install"))

            threading.Thread(target=_worker, daemon=True).start()

        install_btn.configure(command=start_install)
        append_log(f">>> Ready to install {APP_DISPLAY_NAME} AI Engine into:\n    {data_dir}")
        append_log(">>> Click 'Install & Launch' to begin (you can switch the PyTorch backend above first).")

        root.mainloop()

        if state["ok"]:
            cls._spawn_app(venv_dir)
        else:
            sys.exit(1)


# ==============================================================================
# DEV MODE BOOTSTRAPPER (DIRECT `python main.py` EXECUTION)
# ==============================================================================
def ensure_python_312_runtime() -> None:
    """Relaunches under Python 3.12 via Windows `py -3.12` launcher when run directly in dev mode."""
    if sys.version_info[:2] == (3, 12) or "--no-relaunch" in sys.argv:
        return

    if sys.platform == "win32" and shutil.which("py"):
        try:
            probe = subprocess.run(
                ["py", "-3.12", "-c", "import sys; print(sys.executable)"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=_creation_flags(),
            )
            if probe.returncode == 0:
                py312_exe = probe.stdout.strip()
                if py312_exe and os.path.isfile(py312_exe):
                    script_args = [os.path.abspath(sys.argv[0]), *sys.argv[1:], "--no-relaunch"]
                    subprocess.Popen([py312_exe, *script_args])
                    sys.exit(0)
        except Exception:
            pass


class FirstLaunchBootstrapper:
    """Dev-mode dependency bootstrapper when launching `python main.py` directly."""

    @classmethod
    def get_missing_prebuilt(cls) -> list[str]:
        return [
            pip_name
            for mod_name, pip_name in PREBUILT_PACKAGES.items()
            if importlib.util.find_spec(mod_name) is None
        ]

    @classmethod
    def is_ready(cls) -> bool:
        if "--setup" in sys.argv:
            return False
        if importlib.util.find_spec("torch") is None:
            return False
        if importlib.util.find_spec("demucs") is None:
            return False
        return len(cls.get_missing_prebuilt()) == 0

    @classmethod
    def ensure_environment(cls) -> None:
        if cls.is_ready():
            return

        force_setup = "--setup" in sys.argv
        uv_bin = find_uv_binary()
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

        root = tk.Tk()
        root.title(f"{APP_DISPLAY_NAME} • Dev Setup (Python {py_ver})")
        root.geometry("700x470")
        root.configure(bg="#121316")

        tk.Label(
            root,
            text=f"✦  {APP_DISPLAY_NAME} — Python {py_ver} Dev Setup",
            font=("Segoe UI", 14, "bold"),
            fg="#E3E2E6",
            bg="#121316",
            anchor="w",
        ).pack(fill="x", padx=22, pady=(18, 4))

        lbl_sub = tk.Label(
            root,
            text="Probing GPU hardware & installing missing Python packages...",
            font=("Segoe UI", 10),
            fg="#C4C6D0",
            bg="#121316",
            anchor="w",
        )
        lbl_sub.pack(fill="x", padx=22, pady=(0, 12))

        pbar = ttk.Progressbar(root, mode="indeterminate")
        pbar.pack(fill="x", padx=22, pady=(0, 10))
        pbar.start(12)

        log_box = tk.Text(
            root,
            bg="#1B1B1F",
            fg="#A8C7FA",
            font=("Consolas", 9),
            relief="flat",
            padx=12,
            pady=10,
            state="disabled",
        )
        log_box.pack(fill="both", expand=True, padx=22, pady=(0, 18))

        install_ok = {"ok": False}

        def append_log(text: str) -> None:
            def _u() -> None:
                log_box.configure(state="normal")
                log_box.insert("end", text + "\n")
                log_box.see("end")
                log_box.configure(state="disabled")

            root.after(0, _u)

        def run_stream(cmd_args: list[str]) -> int:
            proc = subprocess.Popen(
                cmd_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_creation_flags(),
            )
            if proc.stdout is not None:
                for line in proc.stdout:
                    append_log(line.rstrip())
            proc.wait()
            return proc.returncode

        def _worker() -> None:
            try:
                hw_info = HardwareProber.probe_gpu_hardware()
                vendor = str(hw_info["vendor"])
                root.after(
                    0,
                    lambda: lbl_sub.configure(
                        text=f"Detected: {vendor.upper()} ({hw_info['backend']}) • Installing wheels..."
                    ),
                )

                # Prefer uv if present, otherwise use standard pip
                if uv_bin:
                    installer_prefix = [uv_bin, "pip", "install", "--python", sys.executable]
                else:
                    installer_prefix = [sys.executable, "-m", "pip", "install", "--no-warn-script-location"]

                if importlib.util.find_spec("torch") is None or force_setup:
                    if uv_bin and sys.platform != "darwin":
                        rc = run_stream([*installer_prefix, "torch", "torchaudio", "--torch-backend=auto"])
                    else:
                        indexes = (
                            TORCH_CUDA_INDEXES if vendor == "nvidia"
                            else TORCH_ROCM_INDEXES if (vendor == "amd" and sys.platform.startswith("linux"))
                            else TORCH_XPU_INDEXES if vendor == "intel"
                            else ()
                        )
                        rc = -1
                        for idx_url in indexes:
                            append_log(f">>> Trying PyTorch index: {idx_url}")
                            rc = run_stream([*installer_prefix, "torch", "torchaudio", "--index-url", idx_url])
                            if rc == 0:
                                break
                        if rc != 0:
                            rc = run_stream([*installer_prefix, "torch", "torchaudio"])
                    if rc != 0:
                        raise RuntimeError("Failed to install PyTorch & TorchAudio.")

                missing = list(PREBUILT_PACKAGES.values()) if force_setup else cls.get_missing_prebuilt()
                if missing:
                    rc = run_stream([*installer_prefix, *missing])
                    if rc != 0:
                        raise RuntimeError("Failed to install DSP/UI packages.")

                if importlib.util.find_spec("demucs") is None or force_setup:
                    rc = run_stream([*installer_prefix, "--no-deps", "demucs"])
                    if rc != 0:
                        raise RuntimeError("Failed to install demucs.")

                install_ok["ok"] = True
                append_log("\n>>> Dev setup complete! Launching...")
                root.after(600, root.destroy)
            except Exception as exc:
                append_log(f"\n[ERROR] {exc}")
                root.after(0, lambda: pbar.stop())

        threading.Thread(target=_worker, daemon=True).start()
        root.mainloop()

        if not install_ok["ok"] and not cls.is_ready():
            sys.exit(1)

        relaunch_args = [os.path.abspath(sys.argv[0]), *[a for a in sys.argv[1:] if a != "--setup"]]
        subprocess.Popen([sys.executable, *relaunch_args])
        sys.exit(0)


# ==============================================================================
# PUBLIC ENTRY POINTS
# ==============================================================================
def run_packaged_launcher() -> None:
    """Entry point called by `launcher.py` (compiled into .exe/.msi/.dmg/.deb/.rpm/.AppImage)."""
    ManagedEnvLauncher.run()


def configure_runtime() -> None:
    """
    Entry point called by `main.py` before third-party imports:
    - In Packaged / Managed-Env mode (`--managed-env` or frozen):
      Skips pip/relaunch, adds bundled `bin/` to PATH, sets writable NUMBA_CACHE_DIR.
    - In Dev mode (`python main.py` directly):
      Ensures Python 3.12 + missing dependencies via FirstLaunchBootstrapper.
    - Always registers the `sphn` stub and sets a 16 MB worker thread stack size.
    """
    is_managed = ("--managed-env" in sys.argv) or getattr(sys, "frozen", False)

    if is_managed:
        bundle_bin = os.environ.get("RINGTONE_HAPTIC_BUNDLE_BIN") or os.path.join(get_bundle_dir(), "bin")
        if os.path.isdir(bundle_bin):
            os.environ["PATH"] = bundle_bin + os.pathsep + os.environ.get("PATH", "")

        # Keep librosa/numba JIT caches in a writable user folder (prevents crashes in Program Files / /opt / AppImage)
        numba_cache = os.path.join(get_user_data_dir(), "numba-cache")
        os.makedirs(numba_cache, exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", numba_cache)
    else:
        ensure_python_312_runtime()
        FirstLaunchBootstrapper.ensure_environment()

    if "sphn" not in sys.modules and importlib.util.find_spec("sphn") is None:
        sys.modules["sphn"] = types.ModuleType("sphn")

    try:
        threading.stack_size(16 * 1024 * 1024)
    except (ValueError, RuntimeError):
        pass