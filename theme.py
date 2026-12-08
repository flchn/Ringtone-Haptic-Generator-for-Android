# ==============================================================================
# RINGTONE HAPTIC GENERATOR FOR ANDROID v1.0.0 — theme.py
# Material 3 Expressive dynamic tonal palette, 60-FPS animation helpers,
# cross-platform OS accent & theme detection (Windows, Linux Portal/GNOME/Yaru/
# KDE Plasma, macOS), and Windows 11 DWM titlebar integration.
# ==============================================================================

import os
import re
import sys
import math
import ctypes
import colorsys
import subprocess
import configparser
import customtkinter as ctk


class M3Animator:
    """60-FPS Material 3 Expressive color interpolation & easing helpers."""

    @staticmethod
    def resolve_mode_color(color_tuple_or_str) -> str:
        if isinstance(color_tuple_or_str, (tuple, list)):
            idx = 0 if ctk.get_appearance_mode() == "Light" else 1
            return color_tuple_or_str[idx]
        return str(color_tuple_or_str)

    @staticmethod
    def lerp_hex(hex_a: str, hex_b: str, t: float) -> str:
        t = max(0.0, min(1.0, t))
        a = hex_a.lstrip("#")
        b = hex_b.lstrip("#")
        if len(a) != 6 or len(b) != 6:
            return hex_b
        ra, ga, ba = int(a[0:2], 16), int(a[2:4], 16), int(a[4:6], 16)
        rb, gb, bb = int(b[0:2], 16), int(b[2:4], 16), int(b[4:6], 16)
        r = int(round(ra + (rb - ra) * t))
        g = int(round(ga + (gb - ga) * t))
        b_val = int(round(ba + (bb - ba) * t))
        return f"#{r:02x}{g:02x}{b_val:02x}"

    @staticmethod
    def ease_out_cubic(t: float) -> float:
        return 1.0 - math.pow(1.0 - max(0.0, min(1.0, t)), 3)


class M3ExpressiveTheme:
    """
    Cross-platform OS accent color & Light/Dark mode detector (Windows Registry/DWM,
    Linux XDG Desktop Portal / GNOME / Ubuntu Yaru / KDE Plasma, and macOS Defaults),
    Material 3 Expressive tonal palette generator, and Windows 11 DWM titlebar tinting.
    """

    DEFAULT_ACCENT_HEX = "#4285F4"
    DEFAULT_MODE = "Dark"

    GNOME_ACCENT_MAP = {
        "blue": "#3584E4",
        "teal": "#2190A4",
        "green": "#3A944A",
        "yellow": "#C88800",
        "orange": "#E66100",
        "red": "#E01B24",
        "pink": "#D56199",
        "purple": "#9141AC",
        "slate": "#6F8396",
    }

    YARU_ACCENT_MAP = {
        "bark": "#787859",
        "sage": "#657B69",
        "olive": "#4B8501",
        "viridian": "#03875B",
        "prussiangreen": "#308280",
        "blue": "#0073E5",
        "purple": "#7764D8",
        "magenta": "#B34CB3",
        "red": "#DA3450",
        "wartybrown": "#B39169",
        "orange": "#E95420",
    }

    MACOS_ACCENT_MAP = {
        "-1": "#8E8E93",  # Graphite
        "0": "#FF3B30",   # Red
        "1": "#FF9500",   # Orange
        "2": "#FFCC00",   # Yellow
        "3": "#28CD41",   # Green
        "4": "#007AFF",   # Blue
        "5": "#AF52DE",   # Purple
        "6": "#FF2D55",   # Pink
    }

    @staticmethod
    def _run_cmd(cmd: list[str], timeout: float = 2.0) -> tuple[int, str]:
        """Executes a lightweight OS query command safely using stdlib subprocess."""
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=flags,
            )
            return proc.returncode, proc.stdout.strip()
        except Exception:
            return -1, ""

    @staticmethod
    def _parse_rgb_or_hex(raw: str) -> str | None:
        """Parses '#RRGGBB' or 'R,G,B[,A]' (0–255) strings into '#rrggbb'."""
        val = raw.strip().strip("'\"")
        if not val:
            return None

        hex_match = re.fullmatch(r"#?([0-9a-fA-F]{6})", val)
        if hex_match:
            return f"#{hex_match.group(1).lower()}"

        rgb_parts = [p.strip() for p in val.split(",")]
        if len(rgb_parts) >= 3:
            try:
                r = int(rgb_parts[0])
                g = int(rgb_parts[1])
                b = int(rgb_parts[2])
                if 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255:
                    return f"#{r:02x}{g:02x}{b:02x}"
            except ValueError:
                pass
        return None

    @classmethod
    def _detect_windows_theme(cls) -> tuple[str | None, str | None]:
        """Reads Windows AppsUseLightTheme and DWM AccentColor/ColorizationColor from Registry."""
        accent_hex: str | None = None
        mode: str | None = None

        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as key:
                apps_light, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
                mode = "Light" if int(apps_light) == 1 else "Dark"
        except Exception:
            pass

        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\DWM",
            ) as key:
                try:
                    # Stored as AABBGGRR DWORD
                    abgr, _ = winreg.QueryValueEx(key, "AccentColor")
                    r = abgr & 0xFF
                    g = (abgr >> 8) & 0xFF
                    b = (abgr >> 16) & 0xFF
                    accent_hex = f"#{r:02x}{g:02x}{b:02x}"
                except FileNotFoundError:
                    # Fallback: ColorizationColor is AARRGGBB
                    argb, _ = winreg.QueryValueEx(key, "ColorizationColor")
                    r = (argb >> 16) & 0xFF
                    g = (argb >> 8) & 0xFF
                    b = argb & 0xFF
                    accent_hex = f"#{r:02x}{g:02x}{b:02x}"
        except Exception:
            pass

        return accent_hex, mode

    @classmethod
    def _detect_linux_portal_theme(cls) -> tuple[str | None, str | None]:
        """Queries the standard XDG Desktop Portal for color-scheme and accent-color."""
        accent_hex: str | None = None
        mode: str | None = None

        rc, out = cls._run_cmd(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.freedesktop.portal.Desktop",
                "--object-path",
                "/org/freedesktop/portal/desktop",
                "--method",
                "org.freedesktop.portal.Settings.ReadAll",
                "['org.freedesktop.appearance']",
            ],
            timeout=2.5,
        )
        if rc != 0 or not out:
            return None, None

        # color-scheme: uint32 1 = prefer dark, uint32 2 = prefer light
        cs_match = re.search(r"'color-scheme'\s*:\s*<\s*(?:uint32\s+)?(\d+)\s*>", out)
        if cs_match:
            cs_val = int(cs_match.group(1))
            if cs_val == 1:
                mode = "Dark"
            elif cs_val == 2:
                mode = "Light"

        # accent-color: <(r, g, b)> with float values in [0.0, 1.0]
        ac_match = re.search(
            r"'accent-color'\s*:\s*<\s*\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)\s*>",
            out,
        )
        if ac_match:
            try:
                rf = float(ac_match.group(1))
                gf = float(ac_match.group(2))
                bf = float(ac_match.group(3))
                if 0.0 <= rf <= 1.0 and 0.0 <= gf <= 1.0 and 0.0 <= bf <= 1.0:
                    r = int(round(rf * 255.0))
                    g = int(round(gf * 255.0))
                    b = int(round(bf * 255.0))
                    accent_hex = f"#{r:02x}{g:02x}{b:02x}"
            except ValueError:
                pass

        return accent_hex, mode

    @classmethod
    def _detect_linux_gnome_theme(cls) -> tuple[str | None, str | None]:
        """Fallback for GNOME & Ubuntu Yaru via gsettings."""
        accent_hex: str | None = None
        mode: str | None = None

        rc_cs, out_cs = cls._run_cmd(
            ["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"]
        )
        if rc_cs == 0 and out_cs:
            cs_clean = out_cs.strip().strip("'\"").lower()
            if "dark" in cs_clean:
                mode = "Dark"
            elif "light" in cs_clean:
                mode = "Light"

        rc_ac, out_ac = cls._run_cmd(
            ["gsettings", "get", "org.gnome.desktop.interface", "accent-color"]
        )
        if rc_ac == 0 and out_ac:
            ac_clean = out_ac.strip().strip("'\"").lower()
            if ac_clean in cls.GNOME_ACCENT_MAP:
                accent_hex = cls.GNOME_ACCENT_MAP[ac_clean]
            else:
                parsed = cls._parse_rgb_or_hex(ac_clean)
                if parsed:
                    accent_hex = parsed

        if accent_hex is None or mode is None:
            rc_gtk, out_gtk = cls._run_cmd(
                ["gsettings", "get", "org.gnome.desktop.interface", "gtk-theme"]
            )
            if rc_gtk == 0 and out_gtk:
                theme_name = out_gtk.strip().strip("'\"").lower()
                if mode is None and theme_name:
                    mode = "Dark" if "dark" in theme_name else "Light"
                if accent_hex is None and "yaru" in theme_name:
                    matched_yaru = None
                    for variant, hex_col in cls.YARU_ACCENT_MAP.items():
                        if variant in theme_name:
                            matched_yaru = hex_col
                            break
                    accent_hex = matched_yaru or "#E95420"

        return accent_hex, mode

    @classmethod
    def _detect_linux_kde_theme(cls) -> tuple[str | None, str | None]:
        """Fallback for KDE Plasma by parsing ~/.config/kdeglobals."""
        kdeglobals_path = os.path.expanduser("~/.config/kdeglobals")
        if not os.path.isfile(kdeglobals_path):
            return None, None

        accent_hex: str | None = None
        mode: str | None = None

        cfg = configparser.ConfigParser(interpolation=None, strict=False, allow_no_value=True)
        try:
            with open(kdeglobals_path, "r", encoding="utf-8", errors="ignore") as fh:
                cfg.read_file(fh)
        except (OSError, configparser.Error):
            return None, None

        if cfg.has_section("General"):
            raw_accent = cfg.get("General", "AccentColor", fallback="")
            if raw_accent:
                accent_hex = cls._parse_rgb_or_hex(raw_accent)

            raw_scheme = cfg.get("General", "ColorScheme", fallback="").strip().lower()
            if raw_scheme:
                if "dark" in raw_scheme:
                    mode = "Dark"
                elif "light" in raw_scheme:
                    mode = "Light"

        if accent_hex is None and cfg.has_section("Colors:Selection"):
            sel_bg = cfg.get("Colors:Selection", "BackgroundNormal", fallback="")
            if sel_bg:
                accent_hex = cls._parse_rgb_or_hex(sel_bg)

        if mode is None and cfg.has_section("Colors:Window"):
            win_bg = cfg.get("Colors:Window", "BackgroundNormal", fallback="")
            parsed_win = cls._parse_rgb_or_hex(win_bg)
            if parsed_win:
                h = parsed_win.lstrip("#")
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                luma = 0.299 * r + 0.587 * g + 0.114 * b
                mode = "Dark" if luma < 128.0 else "Light"

        return accent_hex, mode

    @classmethod
    def _detect_macos_theme(cls) -> tuple[str | None, str | None]:
        """Queries macOS AppleInterfaceStyle and AppleAccentColor via defaults."""
        rc_style, out_style = cls._run_cmd(["defaults", "read", "-g", "AppleInterfaceStyle"])
        mode = "Dark" if (rc_style == 0 and "dark" in out_style.lower()) else "Light"

        rc_acc, out_acc = cls._run_cmd(["defaults", "read", "-g", "AppleAccentColor"])
        if rc_acc == 0 and out_acc.strip() in cls.MACOS_ACCENT_MAP:
            accent_hex = cls.MACOS_ACCENT_MAP[out_acc.strip()]
        else:
            # Default macOS system accent when unset (Multicolor / Blue)
            accent_hex = "#007AFF"

        return accent_hex, mode

    @classmethod
    def get_os_theme(cls) -> tuple[str, str]:
        """
        Cross-platform OS accent hex and Light/Dark theme detection:
        - Windows: Registry AppsUseLightTheme + DWM AccentColor / ColorizationColor
        - Linux: XDG Desktop Portal -> GNOME/Yaru gsettings -> KDE Plasma kdeglobals
        - macOS: defaults AppleInterfaceStyle + AppleAccentColor
        """
        accent_hex: str | None = None
        mode: str | None = None

        if sys.platform == "win32":
            accent_hex, mode = cls._detect_windows_theme()

        elif sys.platform == "darwin":
            accent_hex, mode = cls._detect_macos_theme()

        elif sys.platform.startswith("linux"):
            # 1. Standard XDG Desktop Portal (Wayland/X11, GNOME, KDE, wlroots)
            p_acc, p_mode = cls._detect_linux_portal_theme()
            accent_hex = accent_hex or p_acc
            mode = mode or p_mode

            # 2. GNOME / Ubuntu Yaru fallback
            if accent_hex is None or mode is None:
                g_acc, g_mode = cls._detect_linux_gnome_theme()
                accent_hex = accent_hex or g_acc
                mode = mode or g_mode

            # 3. KDE Plasma fallback
            if accent_hex is None or mode is None:
                k_acc, k_mode = cls._detect_linux_kde_theme()
                accent_hex = accent_hex or k_acc
                mode = mode or k_mode

        return accent_hex or cls.DEFAULT_ACCENT_HEX, mode or cls.DEFAULT_MODE

    @classmethod
    def get_windows_os_theme(cls) -> tuple[str, str]:
        """Backwards-compatible alias delegating to cross-platform get_os_theme()."""
        return cls.get_os_theme()

    @staticmethod
    def apply_windows_dwm_titlebar(winfo_id: int, is_dark: bool, surface_hex: str) -> None:
        """
        Hooks into Windows 11 DWM to match the native titlebar color and dark-mode
        caption text. Resolves the top-level window HWND via user32.GetParent
        with 64-bit HWND typing so pointer handles are never truncated.
        """
        if sys.platform != "win32":
            return
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            user32.GetParent.argtypes = [wintypes.HWND]
            user32.GetParent.restype = wintypes.HWND

            parent_hwnd = user32.GetParent(winfo_id)
            hwnd = parent_hwnd if parent_hwnd else winfo_id

            dwmapi = ctypes.windll.dwmapi
            dwmapi.DwmSetWindowAttribute.argtypes = [
                wintypes.HWND,
                wintypes.DWORD,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long

            # DWMWA_USE_IMMERSIVE_DARK_MODE = 20
            dark_val = ctypes.c_int(1 if is_dark else 0)
            dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark_val), ctypes.sizeof(dark_val))

            # DWMWA_CAPTION_COLOR = 35 (COLORREF is 0x00BBGGRR)
            h_str = surface_hex.lstrip("#")
            r, g, b = int(h_str[0:2], 16), int(h_str[2:4], 16), int(h_str[4:6], 16)
            colorref = ctypes.c_int((b << 16) | (g << 8) | r)
            dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(colorref), ctypes.sizeof(colorref))
        except Exception:
            pass

    @staticmethod
    def _hex_to_hls(hex_str: str) -> tuple[float, float, float]:
        hex_str = hex_str.lstrip("#")
        r = int(hex_str[0:2], 16) / 255.0
        g = int(hex_str[2:4], 16) / 255.0
        b = int(hex_str[4:6], 16) / 255.0
        return colorsys.rgb_to_hls(r, g, b)

    @staticmethod
    def _hls_to_hex(h: float, l: float, s: float) -> str:
        h = h % 1.0
        l = max(0.0, min(1.0, l))
        s = max(0.0, min(1.0, s))
        r, g, b = colorsys.hls_to_rgb(h, l, s)
        return f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}"

    @classmethod
    def build_tokens(cls, seed_hex: str) -> dict[str, tuple[str, str]]:
        h, _, s = cls._hex_to_hls(seed_hex)
        h_tertiary = (h + 0.14) % 1.0

        s_pri = max(0.55, min(0.92, s if s > 0.08 else 0.72))
        s_sec = s_pri * 0.42
        s_ter = max(0.50, s_pri * 0.78)
        s_neu = s_pri * 0.10
        s_neu_var = s_pri * 0.18

        def tone(hue: float, sat: float, l_pct: float) -> str:
            return cls._hls_to_hex(hue, l_pct / 100.0, sat)

        return {
            "md-sys-color-surface": (tone(h, s_neu, 98), tone(h, s_neu, 6)),
            "md-sys-color-surface-container-low": (tone(h, s_neu, 95), tone(h, s_neu, 10)),
            "md-sys-color-surface-container": (tone(h, s_neu, 92), tone(h, s_neu, 13)),
            "md-sys-color-surface-container-high": (tone(h, s_neu, 88), tone(h, s_neu, 17)),
            "md-sys-color-surface-container-highest": (tone(h, s_neu, 83), tone(h, s_neu, 22)),
            "md-sys-color-primary": (tone(h, s_pri, 40), tone(h, s_pri, 78)),
            "md-sys-color-primary-hover": (tone(h, s_pri, 34), tone(h, s_pri, 84)),
            "md-sys-color-on-primary": (tone(h, s_pri, 99), tone(h, s_pri, 14)),
            "md-sys-color-primary-container": (tone(h, s_pri, 90), tone(h, s_pri, 26)),
            "md-sys-color-on-primary-container": (tone(h, s_pri, 12), tone(h, s_pri, 92)),
            "md-sys-color-secondary-container": (tone(h, s_sec, 87), tone(h, s_sec, 25)),
            "md-sys-color-secondary-container-hover": (tone(h, s_sec, 81), tone(h, s_sec, 31)),
            "md-sys-color-on-secondary-container": (tone(h, s_sec, 13), tone(h, s_sec, 91)),
            "md-sys-color-tertiary-container": (tone(h_tertiary, s_ter, 89), tone(h_tertiary, s_ter, 25)),
            "md-sys-color-on-tertiary-container": (tone(h_tertiary, s_ter, 14), tone(h_tertiary, s_ter, 92)),
            "md-sys-color-on-surface": (tone(h, s_neu, 10), tone(h, s_neu, 93)),
            "md-sys-color-on-surface-variant": (tone(h, s_neu_var, 35), tone(h, s_neu_var, 74)),
            "md-sys-color-outline": (tone(h, s_neu_var, 52), tone(h, s_neu_var, 54)),
            "md-sys-color-outline-variant": (tone(h, s_neu_var, 83), tone(h, s_neu_var, 24)),
        }