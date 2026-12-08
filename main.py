# ==============================================================================
# RINGTONE HAPTIC GENERATOR FOR ANDROID v1.0.0 — main.py
# Entry point & Adaptive 2-Pane Material 3 Expressive Desktop Application.
# ==============================================================================

from bootstrap import configure_runtime

# Must execute BEFORE importing third-party libraries (PyTorch, CustomTkinter, etc.)
configure_runtime()

import os
import sys
import threading
import subprocess
from pathlib import Path
from tkinter import filedialog, messagebox
import customtkinter as ctk

from theme import M3ExpressiveTheme
from widgets import M3ExpressiveFilterChip, M3ExpressiveButtonGroup, M3WaveformProgress
from dsp import HapticAudioProcessor
from sequencer import HapticSequencerWindow


class RingtoneHapticApp(ctk.CTk):
    """
    Adaptive Material Design 3 Expressive Window for Ringtone Haptic Generator for Android:
    - Compact (< 680px): 1-column stacked layout with 2x2 stem chip grid.
    - Medium (680px - 1019px): 1-column stacked layout with 1x4 stem chip row.
    - Expanded / Wide (>= 1020px): 2-column studio split with Right Synthesis Dock.
    """

    APP_NAME = "Ringtone Haptic Generator for Android"
    APP_VERSION = "1.0.0"

    WIDE_BREAKPOINT_PX = 1020
    COMPACT_BREAKPOINT_PX = 680

    def __init__(self):
        super().__init__()

        self.seed_hex, self.appearance_mode = M3ExpressiveTheme.get_windows_os_theme()
        ctk.set_appearance_mode(self.appearance_mode)
        self.m3 = M3ExpressiveTheme.build_tokens(self.seed_hex)

        self.py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        self.title(f"{self.APP_NAME} v{self.APP_VERSION} • Python {self.py_ver} M3 Expressive")
        self.geometry("1200x830")
        self.minsize(620, 580)
        self.resizable(True, True)
        self.configure(fg_color=self.m3["md-sys-color-surface"])

        self.input_file_path = ctk.StringVar(value="")
        self.output_file_path = ctk.StringVar(value="")
        self.stem_vars = {
            "Drums": ctk.BooleanVar(value=True),
            "Bass": ctk.BooleanVar(value=False),
            "Lead": ctk.BooleanVar(value=False),
            "Vocals": ctk.BooleanVar(value=False),
        }
        self.sensitivity_var = ctk.StringVar(value="Balanced")
        self.velocity_var = ctk.StringVar(value="Default")
        self.compressor_var = ctk.StringVar(value="Off")
        self.tail_mode_var = ctk.StringVar(value="On")
        self.tail_ms_var = ctk.DoubleVar(value=95.0)
        self.lra_dynamic_var = ctk.StringVar(value="Off")

        self.is_processing = False
        self._window_layout_mode = None
        self._chip_layout_mode = None
        self._sequencer_window: HapticSequencerWindow | None = None

        self._build_m3_expressive_ui()
        self._check_hardware()
        self._update_summary_badges()
        self.bind("<Configure>", self._on_window_resize)
        self.after(150, self._sync_dwm_caption)

    def _sync_dwm_caption(self) -> None:
        is_dark = self.appearance_mode == "Dark"
        surf_pair = self.m3["md-sys-color-surface"]
        surf_hex = surf_pair[1 if is_dark else 0]
        # theme.py resolves top-level HWND via ctypes.windll.user32.GetParent(self.winfo_id())
        M3ExpressiveTheme.apply_windows_dwm_titlebar(self.winfo_id(), is_dark, surf_hex)

    @staticmethod
    def _get_downloads_dir() -> Path:
        downloads_dir = Path.home() / "Downloads"
        downloads_dir.mkdir(parents=True, exist_ok=True)
        return downloads_dir

    def _build_dst_path(self, source_file_path: str) -> str:
        in_p = Path(source_file_path)
        downloads_dir = self._get_downloads_dir()
        return str(downloads_dir / f"{in_p.stem}_android_haptic.ogg")

    def _build_m3_expressive_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        f_display = ctk.CTkFont(family="Segoe UI Variable Display", size=24, weight="bold")
        f_title = ctk.CTkFont(family="Segoe UI Variable Display", size=15, weight="bold")
        f_label = ctk.CTkFont(family="Segoe UI Variable Text", size=13, weight="bold")
        f_body = ctk.CTkFont(family="Segoe UI Variable Text", size=12)
        f_caption = ctk.CTkFont(family="Segoe UI Variable Text", size=11)

        # ======================================================================
        # TOP APP BAR + FLOATING OS TOOLBAR PILLS
        # ======================================================================
        self.top_bar = ctk.CTkFrame(self, fg_color="transparent")
        self.top_bar.grid(row=0, column=0, padx=26, pady=(16, 6), sticky="ew")
        self.top_bar.grid_columnconfigure(0, weight=1)

        self.title_lbl = ctk.CTkLabel(
            self.top_bar,
            text=self.APP_NAME,
            font=f_display,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.title_lbl.grid(row=0, column=0, sticky="w")

        self.subtitle_lbl = ctk.CTkLabel(
            self.top_bar,
            text=(
                f"v{self.APP_VERSION} • Python {self.py_ver} • "
                "HPSS Sustained Note, Swell, Wideband LRA & DAW Haptic Sequencer"
            ),
            font=f_body,
            text_color=self.m3["md-sys-color-on-surface-variant"],
        )
        self.subtitle_lbl.grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.top_toolbar = ctk.CTkFrame(
            self.top_bar,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            corner_radius=20,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.top_toolbar.grid(row=0, column=1, rowspan=2, sticky="e")

        self.accent_pill = ctk.CTkButton(
            self.top_toolbar,
            text=f"●  Sync OS ({self.seed_hex.upper()})",
            height=30,
            corner_radius=15,
            font=f_caption,
            fg_color=self.m3["md-sys-color-primary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-primary-container"],
            command=self._sync_windows_theme,
        )
        self.accent_pill.grid(row=0, column=0, padx=(4, 4), pady=4)

        self.mode_pill = ctk.CTkButton(
            self.top_toolbar,
            text=f"◐  {self.appearance_mode}",
            width=84,
            height=30,
            corner_radius=15,
            font=f_caption,
            fg_color="transparent",
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=self._toggle_appearance_mode,
        )
        self.mode_pill.grid(row=0, column=1, padx=(0, 4), pady=4)

        badge_row = ctk.CTkFrame(self.top_bar, fg_color="transparent")
        badge_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        self.hw_badge = ctk.CTkLabel(
            badge_row,
            text="Checking Compute Accelerator...",
            font=ctk.CTkFont(family="Segoe UI Variable Text", size=11, weight="bold"),
            fg_color=self.m3["md-sys-color-tertiary-container"],
            text_color=self.m3["md-sys-color-on-tertiary-container"],
            corner_radius=12,
            padx=12,
            pady=4,
        )
        self.hw_badge.pack(side="left", padx=(0, 8))

        self.layout_badge = ctk.CTkLabel(
            badge_row,
            text="⬛  Adaptive 2-Pane Studio Layout",
            font=ctk.CTkFont(family="Segoe UI Variable Text", size=11, weight="bold"),
            fg_color=self.m3["md-sys-color-surface-container-high"],
            text_color=self.m3["md-sys-color-on-surface-variant"],
            corner_radius=12,
            padx=12,
            pady=4,
        )
        self.layout_badge.pack(side="left")

        # ======================================================================
        # ADAPTIVE WORKSPACE CONTAINER
        # ======================================================================
        self.workspace = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color=self.m3["md-sys-color-surface-container-highest"],
            scrollbar_button_hover_color=self.m3["md-sys-color-primary"],
        )
        self.workspace.grid(row=1, column=0, padx=16, pady=(4, 16), sticky="nsew")

        # ======================================================================
        # CARD 1: SOURCE AUDIO TRACK
        # ======================================================================
        self.card_source = ctk.CTkFrame(
            self.workspace,
            fg_color=self.m3["md-sys-color-surface-container"],
            corner_radius=24,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.card_source.grid_columnconfigure(0, weight=1)

        self.src_title = ctk.CTkLabel(
            self.card_source,
            text="1. Source Audio Track",
            font=f_title,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.src_title.grid(row=0, column=0, columnspan=2, padx=22, pady=(16, 2), sticky="w")

        self.src_sub = ctk.CTkLabel(
            self.card_source,
            text="Select an MP3, WAV, or FLAC track to downmix into 48kHz Mono Audio + Android LRA Haptics",
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.src_sub.grid(row=1, column=0, columnspan=2, padx=22, pady=(0, 10), sticky="ew")

        self.file_entry = ctk.CTkEntry(
            self.card_source,
            textvariable=self.input_file_path,
            placeholder_text="Select an audio file to begin...",
            state="readonly",
            height=40,
            corner_radius=14,
            border_width=1,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            border_color=self.m3["md-sys-color-outline-variant"],
            text_color=self.m3["md-sys-color-on-surface"],
            font=f_body,
        )
        self.file_entry.grid(row=2, column=0, padx=(22, 12), pady=(0, 18), sticky="ew")

        self.browse_btn = ctk.CTkButton(
            self.card_source,
            text="Browse Track",
            width=142,
            height=40,
            corner_radius=20,
            font=f_label,
            fg_color=self.m3["md-sys-color-secondary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-secondary-container"],
            command=self._browse_file,
        )
        self.browse_btn.grid(row=2, column=1, padx=(0, 22), pady=(0, 18))

        # ======================================================================
        # CARD 2: STEMS, SENSITIVITY, PIZZICATO/TAIL SLIDER, VELOCITY & LRA RANGE
        # ======================================================================
        self.card_dsp = ctk.CTkFrame(
            self.workspace,
            fg_color=self.m3["md-sys-color-surface-container"],
            corner_radius=24,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.card_dsp.grid_columnconfigure(1, weight=1)

        self.dsp_title = ctk.CTkLabel(
            self.card_dsp,
            text="2. AI Stem Reference & Tactile Dynamics",
            font=f_title,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.dsp_title.grid(row=0, column=0, columnspan=3, padx=22, pady=(16, 2), sticky="w")

        self.dsp_sub = ctk.CTkLabel(
            self.card_dsp,
            text="Select Filter Chips to choose which instruments drive hits, sustained notes, and swells:",
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.dsp_sub.grid(row=1, column=0, columnspan=3, padx=22, pady=(0, 10), sticky="ew")

        self.chip_frame = ctk.CTkFrame(self.card_dsp, fg_color="transparent")
        self.chip_frame.grid(row=2, column=0, columnspan=3, padx=22, pady=(0, 14), sticky="ew")

        stem_defs = [
            ("Drums", "🥁 Drums"),
            ("Bass", "🎸 Bass"),
            ("Lead", "🎹 Lead / Synth"),
            ("Vocals", "🎤 Vocals"),
        ]
        self.stem_chips: dict[str, M3ExpressiveFilterChip] = {}
        for key, text in stem_defs:
            chip = M3ExpressiveFilterChip(
                self.chip_frame,
                label_text=text,
                variable=self.stem_vars[key],
                tokens=self.m3,
                on_change=self._on_stem_toggled,
            )
            self.stem_chips[key] = chip

        self._reflow_stem_chips(compact=False)

        # Control 1: Audio Sensitivity (Minimal | Balanced | Detailed)
        self.sens_lbl = ctk.CTkLabel(
            self.card_dsp,
            text="Audio Sensitivity",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.sens_lbl.grid(row=3, column=0, padx=22, pady=(2, 2), sticky="w")

        self.sensitivity_group = M3ExpressiveButtonGroup(
            self.card_dsp,
            options=["Minimal", "Balanced", "Detailed"],
            variable=self.sensitivity_var,
            tokens=self.m3,
            command=self._on_sensitivity_changed,
        )
        self.sensitivity_group.grid(row=3, column=1, columnspan=2, padx=(10, 22), pady=(2, 2), sticky="ew")

        default_sens_desc = HapticAudioProcessor.SENSITIVITY_PRESETS["Balanced"]["description"]
        self.sens_desc_lbl = ctk.CTkLabel(
            self.card_dsp,
            text=default_sens_desc,
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.sens_desc_lbl.grid(row=4, column=0, columnspan=3, padx=22, pady=(2, 10), sticky="ew")

        # Control 2: Haptic Tail Mode (Off = Proper Pizzicato | On = Adjustable ms Slider)
        self.tail_lbl = ctk.CTkLabel(
            self.card_dsp,
            text="Haptic Tail (Pizzicato)",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.tail_lbl.grid(row=5, column=0, padx=22, pady=(2, 2), sticky="w")

        tail_ctrl_row = ctk.CTkFrame(self.card_dsp, fg_color="transparent")
        tail_ctrl_row.grid(row=5, column=1, padx=(10, 12), pady=(2, 2), sticky="ew")
        tail_ctrl_row.grid_columnconfigure(1, weight=1)

        self.tail_mode_group = M3ExpressiveButtonGroup(
            tail_ctrl_row,
            options=["Off", "On"],
            variable=self.tail_mode_var,
            tokens=self.m3,
            width=120,
            command=self._on_tail_mode_changed,
        )
        self.tail_mode_group.grid(row=0, column=0, padx=(0, 10), sticky="w")

        self.tail_slider = ctk.CTkSlider(
            tail_ctrl_row,
            from_=20.0,
            to=300.0,
            number_of_steps=56,
            variable=self.tail_ms_var,
            height=18,
            fg_color=self.m3["md-sys-color-surface-container-highest"],
            progress_color=self.m3["md-sys-color-primary"],
            button_color=self.m3["md-sys-color-primary"],
            button_hover_color=self.m3["md-sys-color-primary-hover"],
            command=self._on_tail_slider_changed,
        )
        self.tail_slider.grid(row=0, column=1, sticky="ew")

        self.tail_badge = ctk.CTkLabel(
            self.card_dsp,
            text="95 ms Tail",
            width=148,
            height=30,
            corner_radius=15,
            fg_color=self.m3["md-sys-color-tertiary-container"],
            text_color=self.m3["md-sys-color-on-tertiary-container"],
            font=f_label,
        )
        self.tail_badge.grid(row=5, column=2, padx=(0, 22), pady=(2, 2))

        self.tail_desc_lbl = ctk.CTkLabel(
            self.card_dsp,
            text=HapticAudioProcessor.TAIL_MODES["On"],
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.tail_desc_lbl.grid(row=6, column=0, columnspan=3, padx=22, pady=(2, 10), sticky="ew")

        # Control 3: Haptic Velocity
        self.vel_lbl = ctk.CTkLabel(
            self.card_dsp,
            text="Haptic Velocity",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.vel_lbl.grid(row=7, column=0, padx=22, pady=(2, 2), sticky="w")

        self.velocity_group = M3ExpressiveButtonGroup(
            self.card_dsp,
            options=["Weak", "Default", "Amplified"],
            variable=self.velocity_var,
            tokens=self.m3,
            command=self._on_velocity_changed,
        )
        self.velocity_group.grid(row=7, column=1, columnspan=2, padx=(10, 22), pady=(2, 2), sticky="ew")

        default_vel_desc = HapticAudioProcessor.VELOCITY_PRESETS["Default"]["description"]
        self.vel_desc_lbl = ctk.CTkLabel(
            self.card_dsp,
            text=default_vel_desc,
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.vel_desc_lbl.grid(row=8, column=0, columnspan=3, padx=22, pady=(2, 10), sticky="ew")

        # Control 4: Velocity Compressor
        self.comp_lbl = ctk.CTkLabel(
            self.card_dsp,
            text="Velocity Compressor",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.comp_lbl.grid(row=9, column=0, padx=22, pady=(2, 2), sticky="w")

        self.compressor_group = M3ExpressiveButtonGroup(
            self.card_dsp,
            options=["Off", "Dynamic", "Narrow", "Tight"],
            variable=self.compressor_var,
            tokens=self.m3,
            command=self._on_compressor_changed,
        )
        self.compressor_group.grid(row=9, column=1, columnspan=2, padx=(10, 22), pady=(2, 2), sticky="ew")

        default_comp_desc = HapticAudioProcessor.COMPRESSOR_PRESETS["Off"]["description"]
        self.comp_desc_lbl = ctk.CTkLabel(
            self.card_dsp,
            text=default_comp_desc,
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.comp_desc_lbl.grid(row=10, column=0, columnspan=3, padx=22, pady=(2, 10), sticky="ew")

        # Control 5: Dynamic LRA Range (Off | On | Max)
        self.freq_title_lbl = ctk.CTkLabel(
            self.card_dsp,
            text="Dynamic LRA Range",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.freq_title_lbl.grid(row=11, column=0, padx=22, pady=(2, 2), sticky="w")

        self.lra_dynamic_group = M3ExpressiveButtonGroup(
            self.card_dsp,
            options=["Off", "On", "Max"],
            variable=self.lra_dynamic_var,
            tokens=self.m3,
            command=self._on_lra_dynamic_changed,
        )
        self.lra_dynamic_group.grid(row=11, column=1, padx=(10, 12), pady=(2, 2), sticky="ew")

        self.freq_value_badge = ctk.CTkLabel(
            self.card_dsp,
            text="160 Hz Locked",
            width=148,
            height=30,
            corner_radius=15,
            fg_color=self.m3["md-sys-color-tertiary-container"],
            text_color=self.m3["md-sys-color-on-tertiary-container"],
            font=f_label,
        )
        self.freq_value_badge.grid(row=11, column=2, padx=(0, 22), pady=(2, 2))

        default_lra_desc = HapticAudioProcessor.LRA_DYNAMIC_PRESETS["Off"]["description"]
        self.lra_desc_lbl = ctk.CTkLabel(
            self.card_dsp,
            text=default_lra_desc,
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.lra_desc_lbl.grid(row=12, column=0, columnspan=3, padx=22, pady=(2, 16), sticky="ew")

        # ======================================================================
        # CARD 3: SYNTHESIS & OUTPUT DOCK (DOCKS ON THE RIGHT IN WIDE MODE!)
        # ======================================================================
        self.card_out = ctk.CTkFrame(
            self.workspace,
            fg_color=self.m3["md-sys-color-surface-container"],
            corner_radius=24,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.card_out.grid_columnconfigure(0, weight=1)

        self.out_title = ctk.CTkLabel(
            self.card_out,
            text="3. Synthesis & Output Dock",
            font=f_title,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.out_title.grid(row=0, column=0, padx=22, pady=(16, 2), sticky="w")

        self.out_sub = ctk.CTkLabel(
            self.card_out,
            text="Export directly to OGG Vorbis (ANDROID_HAPTIC=1) or refine clips in the Haptic Sequencer:",
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.out_sub.grid(row=1, column=0, padx=22, pady=(0, 12), sticky="ew")

        self.summary_box = ctk.CTkFrame(
            self.card_out,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            corner_radius=16,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.summary_box.grid(row=2, column=0, padx=22, pady=(0, 14), sticky="ew")
        self.summary_box.grid_columnconfigure(0, weight=1)

        self.summary_lbl = ctk.CTkLabel(
            self.summary_box,
            text="",
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.summary_lbl.grid(row=0, column=0, padx=14, pady=10, sticky="ew")

        # Side-by-side Material 3 Expressive Action Buttons
        self.action_btn_row = ctk.CTkFrame(self.card_out, fg_color="transparent")
        self.action_btn_row.grid(row=3, column=0, padx=22, pady=(0, 12), sticky="ew")
        self.action_btn_row.grid_columnconfigure(0, weight=1, uniform="action_btns")
        self.action_btn_row.grid_columnconfigure(1, weight=1, uniform="action_btns")

        self.generate_btn = ctk.CTkButton(
            self.action_btn_row,
            text="✦  Generate",
            font=ctk.CTkFont(family="Segoe UI Variable Display", size=14, weight="bold"),
            height=52,
            corner_radius=26,
            fg_color=self.m3["md-sys-color-primary"],
            hover_color=self.m3["md-sys-color-primary-hover"],
            text_color=self.m3["md-sys-color-on-primary"],
            command=self._start_generation,
        )
        self.generate_btn.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.generate_edit_btn = ctk.CTkButton(
            self.action_btn_row,
            text="✎  Generate & Edit",
            font=ctk.CTkFont(family="Segoe UI Variable Display", size=14, weight="bold"),
            height=52,
            corner_radius=26,
            fg_color=self.m3["md-sys-color-secondary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-secondary-container"],
            command=self._start_generate_and_edit,
        )
        self.generate_edit_btn.grid(row=0, column=1, padx=(6, 0), sticky="ew")

        self.wave_progress = M3WaveformProgress(self.card_out, tokens=self.m3, height=24)
        self.wave_progress.grid(row=4, column=0, padx=22, pady=(2, 4), sticky="ew")

        self.status_lbl = ctk.CTkLabel(
            self.card_out,
            text="Ready • Select an audio track and desired stems to begin.",
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            justify="left",
            anchor="w",
        )
        self.status_lbl.grid(row=5, column=0, padx=22, pady=(0, 14), sticky="ew")

        self.dir_hdr_lbl = ctk.CTkLabel(
            self.card_out,
            text="Output Destination (Downloads)",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.dir_hdr_lbl.grid(row=6, column=0, padx=22, pady=(2, 6), sticky="w")

        self.out_entry = ctk.CTkEntry(
            self.card_out,
            textvariable=self.output_file_path,
            placeholder_text="C:\\Users\\...\\Downloads\\track_android_haptic.ogg",
            state="readonly",
            height=40,
            corner_radius=14,
            border_width=1,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            border_color=self.m3["md-sys-color-outline-variant"],
            text_color=self.m3["md-sys-color-on-surface"],
            font=f_body,
        )
        self.out_entry.grid(row=7, column=0, padx=22, pady=(0, 12), sticky="ew")

        self.open_folder_btn = ctk.CTkButton(
            self.card_out,
            text="📂  Open Downloads Directory",
            height=44,
            corner_radius=22,
            font=f_label,
            state="disabled",
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-surface-variant"],
            command=self._open_output_folder,
        )
        self.open_folder_btn.grid(row=8, column=0, padx=22, pady=(0, 22), sticky="ew")

        self._apply_window_grid_layout(wide=True)

    # ==========================================================================
    # ADAPTIVE 2-PANE / 1-PANE WINDOWING & REFLOW ENGINE
    # ==========================================================================
    def _apply_window_grid_layout(self, wide: bool) -> None:
        target_layout = "wide" if wide else "stacked"
        if self._window_layout_mode == target_layout:
            return
        self._window_layout_mode = target_layout

        self.card_source.grid_forget()
        self.card_dsp.grid_forget()
        self.card_out.grid_forget()

        if wide:
            self.workspace.grid_columnconfigure(0, weight=58, uniform="studio_split")
            self.workspace.grid_columnconfigure(1, weight=42, uniform="studio_split")
            self.workspace.grid_rowconfigure(0, weight=0)
            self.workspace.grid_rowconfigure(1, weight=1)
            self.workspace.grid_rowconfigure(2, weight=0)

            self.card_source.grid(row=0, column=0, padx=(10, 8), pady=(6, 8), sticky="new")
            self.card_dsp.grid(row=1, column=0, padx=(10, 8), pady=(4, 12), sticky="nsew")
            self.card_out.grid(row=0, column=1, rowspan=2, padx=(8, 10), pady=(6, 12), sticky="nsew")

            self.layout_badge.configure(text="◫  Wide 2-Pane Studio Layout (Right Dock Active)")
        else:
            self.workspace.grid_columnconfigure(0, weight=1, uniform="")
            self.workspace.grid_columnconfigure(1, weight=0, uniform="")
            self.workspace.grid_rowconfigure(0, weight=0)
            self.workspace.grid_rowconfigure(1, weight=0)
            self.workspace.grid_rowconfigure(2, weight=0)

            self.card_source.grid(row=0, column=0, padx=10, pady=6, sticky="ew")
            self.card_dsp.grid(row=1, column=0, padx=10, pady=6, sticky="ew")
            self.card_out.grid(row=2, column=0, padx=10, pady=(6, 18), sticky="ew")

            self.layout_badge.configure(text="▭  Compact Stacked Layout")

    def _reflow_stem_chips(self, compact: bool) -> None:
        target_mode = "2x2" if compact else "4col"
        if self._chip_layout_mode == target_mode:
            return
        self._chip_layout_mode = target_mode

        for chip in self.stem_chips.values():
            chip.grid_forget()

        keys = list(self.stem_chips.keys())
        if compact:
            for i in range(4):
                self.chip_frame.grid_columnconfigure(i, weight=1 if i < 2 else 0)
            for idx, key in enumerate(keys):
                r, c = divmod(idx, 2)
                self.stem_chips[key].grid(
                    row=r,
                    column=c,
                    padx=(0 if c == 0 else 5, 5 if c == 0 else 0),
                    pady=4,
                    sticky="ew",
                )
        else:
            for i in range(4):
                self.chip_frame.grid_columnconfigure(i, weight=1)
            for idx, key in enumerate(keys):
                self.stem_chips[key].grid(
                    row=0,
                    column=idx,
                    padx=(0 if idx == 0 else 5, 0 if idx == 3 else 5),
                    pady=0,
                    sticky="ew",
                )

    def _on_window_resize(self, event) -> None:
        if event.widget is not self:
            return
        w = event.width
        is_wide = w >= self.WIDE_BREAKPOINT_PX

        self._apply_window_grid_layout(wide=is_wide)

        left_pane_w = int(w * 0.58) if is_wide else w
        self._reflow_stem_chips(compact=(left_pane_w < 610))

        left_wrap = max(280, left_pane_w - 95)
        right_wrap = max(240, int(w * 0.42) - 95) if is_wide else left_wrap

        for lbl in (
            self.src_sub,
            self.dsp_sub,
            self.sens_desc_lbl,
            self.tail_desc_lbl,
            self.vel_desc_lbl,
            self.comp_desc_lbl,
            self.lra_desc_lbl,
        ):
            lbl.configure(wraplength=left_wrap)

        for lbl in (self.out_sub, self.status_lbl, self.summary_lbl):
            lbl.configure(wraplength=right_wrap)

    def _update_summary_badges(self) -> None:
        stems = self._get_selected_stems()
        stem_str = ", ".join(stems) if stems else "None"
        sens = self.sensitivity_var.get()
        vel = self.velocity_var.get()
        comp = self.compressor_var.get()
        tail_on = self.tail_mode_var.get() == "On"
        tail_str = f"{int(round(self.tail_ms_var.get()))} ms Tail" if tail_on else "Pizzicato (0 ms)"
        lra_mode = self.lra_dynamic_var.get()
        lra_info = HapticAudioProcessor.LRA_DYNAMIC_PRESETS.get(
            lra_mode, HapticAudioProcessor.LRA_DYNAMIC_PRESETS["Off"]
        )
        summary_text = (
            f"• Active Stems:  {stem_str}\n"
            f"• Sensitivity & Sustain:  {sens} (HPSS Sustain + Swells)\n"
            f"• Haptic Tail Mode:  {tail_str}\n"
            f"• Velocity & Compressor:  {vel}  |  Comp: {comp}\n"
            f"• LRA Carrier Mode:  {lra_info['badge']}  |  ANDROID_HAPTIC=1"
        )
        self.summary_lbl.configure(text=summary_text)

    # ==========================================================================
    # THEME & UI EVENT HANDLERS
    # ==========================================================================
    def _sync_windows_theme(self) -> None:
        self.seed_hex, self.appearance_mode = M3ExpressiveTheme.get_windows_os_theme()
        ctk.set_appearance_mode(self.appearance_mode)
        self.m3 = M3ExpressiveTheme.build_tokens(self.seed_hex)
        self._apply_m3_palette_live()
        self._sync_dwm_caption()

    def _toggle_appearance_mode(self) -> None:
        self.appearance_mode = "Light" if self.appearance_mode == "Dark" else "Dark"
        ctk.set_appearance_mode(self.appearance_mode)
        self.mode_pill.configure(text=f"◐  {self.appearance_mode}")
        for chip in self.stem_chips.values():
            chip.update_tokens(self.m3)
        for grp in (
            self.sensitivity_group,
            self.tail_mode_group,
            self.velocity_group,
            self.compressor_group,
            self.lra_dynamic_group,
        ):
            grp.update_tokens(self.m3)
        self.wave_progress.update_tokens(self.m3)
        self._sync_dwm_caption()

    def _apply_m3_palette_live(self) -> None:
        self.configure(fg_color=self.m3["md-sys-color-surface"])
        self.top_toolbar.configure(
            fg_color=self.m3["md-sys-color-surface-container-high"],
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.accent_pill.configure(
            text=f"●  Sync OS ({self.seed_hex.upper()})",
            fg_color=self.m3["md-sys-color-primary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-primary-container"],
        )
        self.mode_pill.configure(
            text=f"◐  {self.appearance_mode}",
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.layout_badge.configure(
            fg_color=self.m3["md-sys-color-surface-container-high"],
            text_color=self.m3["md-sys-color-on-surface-variant"],
        )
        for card in (self.card_source, self.card_dsp, self.card_out):
            card.configure(
                fg_color=self.m3["md-sys-color-surface-container"],
                border_color=self.m3["md-sys-color-outline-variant"],
            )
        self.summary_box.configure(
            fg_color=self.m3["md-sys-color-surface-container-low"],
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        for chip in self.stem_chips.values():
            chip.update_tokens(self.m3)
        for grp in (
            self.sensitivity_group,
            self.tail_mode_group,
            self.velocity_group,
            self.compressor_group,
            self.lra_dynamic_group,
        ):
            grp.update_tokens(self.m3)

        self.tail_slider.configure(
            fg_color=self.m3["md-sys-color-surface-container-highest"],
            progress_color=self.m3["md-sys-color-primary"],
            button_color=self.m3["md-sys-color-primary"],
            button_hover_color=self.m3["md-sys-color-primary-hover"],
        )
        self.tail_badge.configure(
            fg_color=self.m3["md-sys-color-tertiary-container"],
            text_color=self.m3["md-sys-color-on-tertiary-container"],
        )
        self.wave_progress.update_tokens(self.m3)
        self.generate_btn.configure(
            fg_color=self.m3["md-sys-color-primary"],
            hover_color=self.m3["md-sys-color-primary-hover"],
            text_color=self.m3["md-sys-color-on-primary"],
        )
        self.generate_edit_btn.configure(
            fg_color=self.m3["md-sys-color-secondary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-secondary-container"],
        )
        self.freq_value_badge.configure(
            fg_color=self.m3["md-sys-color-tertiary-container"],
            text_color=self.m3["md-sys-color-on-tertiary-container"],
        )
        self._check_hardware()

    def _check_hardware(self) -> None:
        device, desc = HapticAudioProcessor.get_compute_device()
        is_accelerated = device in ("cuda", "xpu", "mps")
        self.hw_badge.configure(
            text=f"⚡  {desc}" if is_accelerated else f"⚠️  {desc}",
            fg_color=self.m3["md-sys-color-tertiary-container"],
            text_color=self.m3["md-sys-color-on-tertiary-container"],
        )

    def _on_stem_toggled(self) -> None:
        self._update_summary_badges()
        self.wave_progress.pulse_feedback()

    def _on_sensitivity_changed(self, selected_sens: str) -> None:
        info = HapticAudioProcessor.SENSITIVITY_PRESETS.get(selected_sens)
        if info:
            self.sens_desc_lbl.configure(text=info["description"])
        self._update_summary_badges()
        self.wave_progress.pulse_feedback()

    def _on_tail_mode_changed(self, selected_mode: str) -> None:
        is_on = selected_mode == "On"
        self.tail_slider.configure(state="normal" if is_on else "disabled")
        if is_on:
            ms_val = int(round(self.tail_ms_var.get()))
            self.tail_badge.configure(text=f"{ms_val} ms Tail")
        else:
            self.tail_badge.configure(text="Pizzicato (0 ms)")
        self.tail_desc_lbl.configure(text=HapticAudioProcessor.TAIL_MODES.get(selected_mode, ""))
        self._update_summary_badges()
        self.wave_progress.pulse_feedback()

    def _on_tail_slider_changed(self, _=None) -> None:
        if self.tail_mode_var.get() == "On":
            ms_val = int(round(self.tail_ms_var.get()))
            self.tail_badge.configure(text=f"{ms_val} ms Tail")
            self._update_summary_badges()

    def _on_velocity_changed(self, selected_vel: str) -> None:
        info = HapticAudioProcessor.VELOCITY_PRESETS.get(selected_vel)
        if info:
            self.vel_desc_lbl.configure(text=info["description"])
        self._update_summary_badges()
        self.wave_progress.pulse_feedback()

    def _on_compressor_changed(self, selected_comp: str) -> None:
        info = HapticAudioProcessor.COMPRESSOR_PRESETS.get(selected_comp)
        if info:
            self.comp_desc_lbl.configure(text=info["description"])
        self._update_summary_badges()
        self.wave_progress.pulse_feedback()

    def _on_lra_dynamic_changed(self, selected_mode: str) -> None:
        info = HapticAudioProcessor.LRA_DYNAMIC_PRESETS.get(selected_mode)
        if info:
            self.freq_value_badge.configure(text=info["badge"])
            self.lra_desc_lbl.configure(text=info["description"])
        self._update_summary_badges()
        self.wave_progress.pulse_feedback()

    def _browse_file(self) -> None:
        if self.is_processing:
            return
        file_path = filedialog.askopenfilename(
            title="Select Source Audio Track",
            filetypes=[
                ("Audio Files", "*.mp3 *.wav *.flac"),
                ("MP3 Files", "*.mp3"),
                ("WAV Files", "*.wav"),
                ("FLAC Files", "*.flac"),
                ("All Files", "*.*"),
            ],
        )
        if file_path:
            self.input_file_path.set(file_path)
            suggested_out = self._build_dst_path(file_path)
            self.output_file_path.set(suggested_out)
            self.wave_progress.stop_wave(complete=False)
            self.open_folder_btn.configure(
                state="disabled",
                fg_color=self.m3["md-sys-color-surface-container-high"],
                text_color=self.m3["md-sys-color-on-surface-variant"],
            )
            self.status_lbl.configure(
                text="Track loaded • Click '✦ Generate' for instant export or '✎ Generate & Edit' for the Sequencer."
            )

    def _set_status(self, message: str) -> None:
        self.after(0, lambda: self.status_lbl.configure(text=message))

    def _get_selected_stems(self) -> list[str]:
        return [stem for stem, var in self.stem_vars.items() if var.get()]

    def _validate_inputs(self) -> tuple[str, list[str], str] | None:
        in_path = self.input_file_path.get().strip()
        if not in_path or not os.path.isfile(in_path):
            messagebox.showwarning(
                "Missing Input",
                "Please select a valid MP3, WAV, or FLAC audio file first.",
            )
            return None

        selected_stems = self._get_selected_stems()
        if not selected_stems:
            messagebox.showwarning(
                "No Stems Selected",
                "Please select at least one Filter Chip (Drums, Bass, Lead, or Vocals) to drive the haptics.",
            )
            return None

        out_path = self._build_dst_path(in_path)
        self.output_file_path.set(out_path)
        return in_path, selected_stems, out_path

    def _lock_controls(self, active_mode: str) -> None:
        self.is_processing = True
        if active_mode == "generate":
            self.generate_btn.configure(state="disabled", text="Synthesizing...")
            self.generate_edit_btn.configure(state="disabled", text="✎  Generate & Edit")
        else:
            self.generate_btn.configure(state="disabled", text="✦  Generate")
            self.generate_edit_btn.configure(state="disabled", text="Transcribing...")

        self.browse_btn.configure(state="disabled")
        for grp in (
            self.sensitivity_group,
            self.tail_mode_group,
            self.velocity_group,
            self.compressor_group,
            self.lra_dynamic_group,
        ):
            grp.set_state("disabled")
        self.tail_slider.configure(state="disabled")
        for chip in self.stem_chips.values():
            chip.configure(state="disabled")
        self.open_folder_btn.configure(
            state="disabled",
            fg_color=self.m3["md-sys-color-surface-container-high"],
            text_color=self.m3["md-sys-color-on-surface-variant"],
        )
        self.wave_progress.start_wave()

    def _unlock_controls(self) -> None:
        self.is_processing = False
        self.generate_btn.configure(state="normal", text="✦  Generate")
        self.generate_edit_btn.configure(state="normal", text="✎  Generate & Edit")
        self.browse_btn.configure(state="normal")
        for grp in (
            self.sensitivity_group,
            self.tail_mode_group,
            self.velocity_group,
            self.compressor_group,
            self.lra_dynamic_group,
        ):
            grp.set_state("normal")
        if self.tail_mode_var.get() == "On":
            self.tail_slider.configure(state="normal")
        for chip in self.stem_chips.values():
            chip.configure(state="normal")

    # ==========================================================================
    # ACTION 1: "✦ GENERATE" (DIRECT EXPORT TO DOWNLOADS)
    # ==========================================================================
    def _start_generation(self) -> None:
        if self.is_processing:
            return
        validated = self._validate_inputs()
        if validated is None:
            return
        in_path, selected_stems, out_path = validated

        self._lock_controls(active_mode="generate")

        tail_enabled = self.tail_mode_var.get() == "On"
        tail_ms = float(round(self.tail_ms_var.get()))

        worker = threading.Thread(
            target=self._run_pipeline_thread,
            args=(
                in_path,
                out_path,
                selected_stems,
                self.sensitivity_var.get(),
                self.velocity_var.get(),
                self.compressor_var.get(),
                tail_enabled,
                tail_ms,
                self.lra_dynamic_var.get(),
            ),
            daemon=True,
        )
        worker.start()

    def _run_pipeline_thread(
        self,
        in_path: str,
        out_path: str,
        selected_stems: list[str],
        sensitivity_name: str,
        velocity_name: str,
        compressor_name: str,
        tail_enabled: bool,
        tail_ms: float,
        lra_dynamic_mode: str,
    ) -> None:
        try:
            HapticAudioProcessor.process_file(
                input_path=in_path,
                output_path=out_path,
                selected_stems=selected_stems,
                sensitivity_name=sensitivity_name,
                velocity_name=velocity_name,
                compressor_name=compressor_name,
                tail_enabled=tail_enabled,
                tail_ms=tail_ms,
                lra_dynamic_mode=lra_dynamic_mode,
                status_callback=self._set_status,
            )
            self.after(
                0,
                self._on_processing_success,
                out_path,
                selected_stems,
                sensitivity_name,
                velocity_name,
                compressor_name,
                tail_enabled,
                tail_ms,
                lra_dynamic_mode,
            )
        except Exception as exc:
            self.after(0, self._on_processing_error, str(exc))

    def _on_processing_success(
        self,
        out_path: str,
        selected_stems: list[str],
        sensitivity_name: str,
        velocity_name: str,
        compressor_name: str,
        tail_enabled: bool,
        tail_ms: float,
        lra_dynamic_mode: str,
    ) -> None:
        self._unlock_controls()
        self.wave_progress.stop_wave(complete=True)
        self.open_folder_btn.configure(
            state="normal",
            fg_color=self.m3["md-sys-color-secondary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-secondary-container"],
        )
        tail_str = f"{int(round(tail_ms))} ms" if tail_enabled else "Pizzicato (Off)"
        lra_cfg = HapticAudioProcessor.LRA_DYNAMIC_PRESETS.get(
            lra_dynamic_mode, HapticAudioProcessor.LRA_DYNAMIC_PRESETS["Off"]
        )
        lra_badge = lra_cfg["badge"]
        messagebox.showinfo(
            f"Export Complete — {self.APP_NAME} v{self.APP_VERSION}",
            f"Android Haptic Ringtone exported to Downloads!\n\n"
            f"File: {os.path.basename(out_path)}\n"
            f"Reference Stems: {', '.join(selected_stems)}\n"
            f"Audio Sensitivity: {sensitivity_name} (HPSS Sustain + Swells)\n"
            f"Haptic Tail: {tail_str}\n"
            f"Haptic Velocity: {velocity_name}\n"
            f"Velocity Compressor: {compressor_name}\n"
            f"LRA Frequency Mode: {lra_badge}\n"
            f"Format: 2-Channel [Mono Audio + Haptic] 48kHz OGG (ANDROID_HAPTIC=1)",
        )

    # ==========================================================================
    # ACTION 2: "✎ GENERATE & EDIT" (SEPARATE + TRANSCRIBE -> HAPTIC SEQUENCER)
    # ==========================================================================
    def _start_generate_and_edit(self) -> None:
        if self.is_processing:
            return
        validated = self._validate_inputs()
        if validated is None:
            return
        in_path, selected_stems, out_path = validated

        self._lock_controls(active_mode="edit")

        tail_enabled = self.tail_mode_var.get() == "On"
        tail_ms = float(round(self.tail_ms_var.get()))

        worker = threading.Thread(
            target=self._run_sequencer_prep_thread,
            args=(
                in_path,
                out_path,
                selected_stems,
                self.sensitivity_var.get(),
                self.velocity_var.get(),
                self.compressor_var.get(),
                tail_enabled,
                tail_ms,
                self.lra_dynamic_var.get(),
            ),
            daemon=True,
        )
        worker.start()

    def _run_sequencer_prep_thread(
        self,
        in_path: str,
        out_path: str,
        selected_stems: list[str],
        sensitivity_name: str,
        velocity_name: str,
        compressor_name: str,
        tail_enabled: bool,
        tail_ms: float,
        lra_dynamic_mode: str,
    ) -> None:
        try:
            session = HapticAudioProcessor.prepare_sequencer_session(
                input_path=in_path,
                selected_stems=selected_stems,
                sensitivity_name=sensitivity_name,
                velocity_name=velocity_name,
                compressor_name=compressor_name,
                tail_enabled=tail_enabled,
                tail_ms=tail_ms,
                lra_dynamic_mode=lra_dynamic_mode,
                status_callback=self._set_status,
            )
            self.after(0, self._open_sequencer_window, in_path, out_path, session)
        except Exception as exc:
            self.after(0, self._on_processing_error, str(exc))

    def _open_sequencer_window(self, in_path: str, out_path: str, session: dict) -> None:
        self._unlock_controls()
        self.wave_progress.stop_wave(complete=False)

        if self._sequencer_window is not None and self._sequencer_window.winfo_exists():
            try:
                self._sequencer_window.destroy()
            except Exception:
                pass

        self._sequencer_window = HapticSequencerWindow(
            master=self,
            tokens=self.m3,
            appearance_mode=self.appearance_mode,
            mono_audio=session["mono_audio"],
            sr=session["sr"],
            stem_ref_mix=session["stem_ref_mix"],
            clips=session["clips"],
            automation=session["automation"],
            bpm=session["bpm"],
            output_path=out_path,
            source_name=os.path.basename(in_path),
            on_export_complete=self._on_sequencer_export_complete,
        )
        self._sequencer_window.lift()
        self._sequencer_window.focus_force()

    def _on_sequencer_export_complete(self, exported_path: str) -> None:
        self.output_file_path.set(exported_path)
        self.wave_progress.stop_wave(complete=True)
        self.open_folder_btn.configure(
            state="normal",
            fg_color=self.m3["md-sys-color-secondary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-secondary-container"],
        )
        self.status_lbl.configure(
            text=f"Sequencer Export Complete • Saved {os.path.basename(exported_path)} (ANDROID_HAPTIC=1)"
        )

    def _on_processing_error(self, err_msg: str) -> None:
        self._unlock_controls()
        self.wave_progress.stop_wave(complete=False)
        self.status_lbl.configure(text="Error occurred during processing.")
        messagebox.showerror("Processing Error", f"An error occurred during haptic generation:\n\n{err_msg}")

    def _open_output_folder(self) -> None:
        out_path = self.output_file_path.get().strip()
        if not out_path:
            return
        folder = os.path.dirname(os.path.abspath(out_path))
        if not os.path.isdir(folder):
            return

        if sys.platform == "win32":
            if os.path.exists(out_path):
                subprocess.run(["explorer", "/select,", os.path.normpath(out_path)])
            else:
                os.startfile(folder)
        elif sys.platform == "darwin":
            subprocess.run(["open", "-R", out_path])
        else:
            subprocess.run(["xdg-open", folder])


if __name__ == "__main__":
    app = RingtoneHapticApp()
    app.mainloop()