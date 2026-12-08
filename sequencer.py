# ==============================================================================
# RINGTONE HAPTIC GENERATOR FOR ANDROID v1.0.0 — sequencer.py
# Material 3 Expressive DAW-like Haptic Sequencer Window with zoomable/scrollable
# waveform timeline, BPM Beat Grid (1/4, 1/8, 1/16 snap), organic-envelope &
# editable haptic clips (Original, Click, Punch, Swell, Rumble), Amplitude
# (0–100%) & Frequency (80–250 Hz) automation lanes with 12-TET musical note
# readouts, resizable lane dividers, Undo/Redo history, DAW keyboard shortcuts,
# LPF haptic preview transport, and ANDROID_HAPTIC=1 OGG export.
# ==============================================================================

import os
import sys
import math
import time
import tempfile
import threading
import subprocess
from pathlib import Path
from typing import Callable
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import scipy.signal
import soundfile as sf
import customtkinter as ctk
from mutagen.oggvorbis import OggVorbis

from theme import M3Animator, M3ExpressiveTheme
from widgets import M3ExpressiveButtonGroup


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def freq_to_note_name(hz: float) -> str:
    """Converts a frequency in Hz to its nearest 12-TET musical note and octave (A4 = 440 Hz)."""
    hz_val = float(hz)
    if hz_val <= 0.0:
        return "—"
    n = int(round(69 + 12.0 * math.log2(hz_val / 440.0)))
    note = NOTE_NAMES[n % 12]
    octave = (n // 12) - 1
    return f"{note}{octave}"


def format_freq_with_note(hz: float) -> str:
    """Formats frequency in Hz alongside its 12-TET musical note + octave, e.g. '160 Hz (D#3)'."""
    hz_int = int(round(float(hz)))
    return f"{hz_int} Hz ({freq_to_note_name(float(hz_int))})"


def _clone_clip(clip: dict) -> dict:
    """Deep-copies a clip dict including its optional organic envelope curves."""
    copied = dict(clip)
    if copied.get("env_curve") is not None:
        copied["env_curve"] = list(copied["env_curve"])
    if copied.get("orig_env_curve") is not None:
        copied["orig_env_curve"] = list(copied["orig_env_curve"])
    return copied


class HapticTimelineRenderer:
    """Pure DSP renderer turning timeline clips + automation lanes into 48kHz LRA waves."""

    VALID_SHAPES = ("Original", "Click", "Punch", "Swell", "Rumble")
    MIN_FREQ_HZ = 80.0
    MAX_FREQ_HZ = 250.0
    BASE_FREQ_HZ = 160.0
    WRITE_CHUNK_FRAMES = 32768

    @staticmethod
    def build_clip_shape_envelope(
        num_samples: int,
        sr: int,
        shape: str,
        env_curve: list[float] | None = None,
    ) -> np.ndarray:
        """Generates a normalized [0.0, 1.0] tactile envelope (organic or synthetic)."""
        if num_samples <= 1:
            return np.ones(max(1, num_samples), dtype=np.float32)

        # Organic transcribed envelope: preserves real audio double-hits, ripples & groove!
        if shape == "Original" and env_curve is not None and len(env_curve) >= 2:
            src = np.asarray(env_curve, dtype=np.float64)
            x_src = np.linspace(0.0, 1.0, len(src), dtype=np.float64)
            x_dst = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
            env = np.interp(x_dst, x_src, src)
            fade = max(1, min(num_samples // 10, int(round(0.0025 * sr))))
            if fade > 1:
                env[:fade] *= np.linspace(0.0, 1.0, fade, endpoint=True)
                env[-fade:] *= np.linspace(1.0, 0.0, fade, endpoint=True)
            return np.clip(env, 0.0, 1.0).astype(np.float32)

        u = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)

        if shape == "Click":
            atk = max(1, min(num_samples // 4, int(round(0.0012 * sr))))
            env = np.empty(num_samples, dtype=np.float64)
            env[:atk] = np.linspace(0.0, 1.0, atk, endpoint=True)
            decay_n = num_samples - atk
            if decay_n > 0:
                u_dec = np.linspace(0.0, 1.0, decay_n, dtype=np.float64)
                env[atk:] = np.exp(-9.0 * u_dec) * (1.0 - 0.12 * u_dec)
            return np.clip(env, 0.0, 1.0).astype(np.float32)

        if shape in ("Punch", "Original"):
            atk = max(1, min(num_samples // 6, int(round(0.0025 * sr))))
            hold = max(1, int(round(num_samples * 0.12)))
            hold_end = min(num_samples, atk + hold)
            env = np.ones(num_samples, dtype=np.float64)
            env[:atk] = np.linspace(0.0, 1.0, atk, endpoint=True)
            tail_n = num_samples - hold_end
            if tail_n > 0:
                u_tail = np.linspace(0.0, 1.0, tail_n, dtype=np.float64)
                env[hold_end:] = np.power(1.0 - u_tail, 2.05)
            return np.clip(env, 0.0, 1.0).astype(np.float32)

        if shape == "Swell":
            peak_pos = 0.74
            env = np.where(
                u <= peak_pos,
                np.power(0.5 * (1.0 - np.cos(np.pi * (u / peak_pos))), 1.35),
                0.5 * (1.0 + np.cos(np.pi * ((u - peak_pos) / (1.0 - peak_pos)))),
            )
            return np.clip(env, 0.0, 1.0).astype(np.float32)

        # Rumble: lively dual-modulated tactile texture with clean edge ramps
        ramp = max(1, min(num_samples // 4, int(round(0.008 * sr))))
        env = np.ones(num_samples, dtype=np.float64)
        env[:ramp] = np.linspace(0.0, 1.0, ramp, endpoint=True)
        env[-ramp:] = np.minimum(env[-ramp:], np.linspace(1.0, 0.0, ramp, endpoint=True))
        t_local = np.arange(num_samples, dtype=np.float64) / float(sr)
        texture = 0.84 + 0.10 * np.sin(2.0 * np.pi * 15.0 * t_local) + 0.06 * np.sin(2.0 * np.pi * 27.0 * t_local)
        return np.clip(env * texture, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _compute_wideband_compensation(inst_freq: np.ndarray) -> np.ndarray:
        """Gentle off-resonance LRA boost below 120 Hz and above 200 Hz."""
        low_boost = np.where(inst_freq < 120.0, ((120.0 - inst_freq) / 40.0) * 0.28, 0.0)
        high_boost = np.where(inst_freq > 200.0, ((inst_freq - 200.0) / 50.0) * 0.25, 0.0)
        return np.clip(1.0 + low_boost + high_boost, 1.0, 1.30)

    @classmethod
    def render_timeline(
        cls,
        num_samples: int,
        sr: int,
        clips: list[dict],
        amp_points: list[list[float]],
        freq_points: list[list[float]],
    ) -> np.ndarray:
        """Synthesizes the full-length float32 haptic carrier waveform from timeline data."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)

        clip_env = np.zeros(num_samples, dtype=np.float32)
        freq_offset_num = np.zeros(num_samples, dtype=np.float64)
        freq_offset_den = np.zeros(num_samples, dtype=np.float64)

        for clip in clips:
            start_s = float(clip.get("start", 0.0))
            dur_s = max(0.015, float(clip.get("duration", 0.08)))
            shape = str(clip.get("shape", "Punch"))
            if shape not in cls.VALID_SHAPES:
                shape = "Punch"
            amp = float(np.clip(clip.get("amplitude", 0.85), 0.0, 1.0))
            freq = float(np.clip(clip.get("frequency", cls.BASE_FREQ_HZ), cls.MIN_FREQ_HZ, cls.MAX_FREQ_HZ))

            s_idx = max(0, min(num_samples, int(round(start_s * sr))))
            e_idx = max(s_idx, min(num_samples, int(round((start_s + dur_s) * sr))))
            n_clip = e_idx - s_idx
            if n_clip < 2 or amp <= 1e-4:
                continue

            env = cls.build_clip_shape_envelope(n_clip, sr, shape, clip.get("env_curve")) * amp
            clip_env[s_idx:e_idx] = np.maximum(clip_env[s_idx:e_idx], env)

            offset = freq - cls.BASE_FREQ_HZ
            freq_offset_num[s_idx:e_idx] += env.astype(np.float64) * offset
            freq_offset_den[s_idx:e_idx] += env.astype(np.float64)

        sample_t = np.arange(num_samples, dtype=np.float64) / float(sr)

        # Interpolate Amplitude Automation Lane (0.0 .. 1.0)
        if amp_points:
            sorted_amp = sorted(amp_points, key=lambda p: p[0])
            a_t = np.array([p[0] for p in sorted_amp], dtype=np.float64)
            a_v = np.clip(np.array([p[1] for p in sorted_amp], dtype=np.float64), 0.0, 1.0)
            auto_amp = np.interp(sample_t, a_t, a_v).astype(np.float32)
        else:
            auto_amp = np.ones(num_samples, dtype=np.float32)

        # Interpolate Frequency Automation Lane (80 .. 250 Hz)
        if freq_points:
            sorted_freq = sorted(freq_points, key=lambda p: p[0])
            f_t = np.array([p[0] for p in sorted_freq], dtype=np.float64)
            f_v = np.clip(
                np.array([p[1] for p in sorted_freq], dtype=np.float64),
                cls.MIN_FREQ_HZ,
                cls.MAX_FREQ_HZ,
            )
            auto_freq = np.interp(sample_t, f_t, f_v)
        else:
            auto_freq = np.full(num_samples, cls.BASE_FREQ_HZ, dtype=np.float64)

        final_env = np.clip(clip_env * auto_amp, 0.0, 1.0).astype(np.float64)

        clip_freq_offset = np.where(
            freq_offset_den > 1e-5,
            freq_offset_num / np.maximum(freq_offset_den, 1e-5),
            0.0,
        )
        inst_freq = np.clip(auto_freq + clip_freq_offset, cls.MIN_FREQ_HZ, cls.MAX_FREQ_HZ)

        nyquist = 0.5 * float(sr)
        if num_samples > 24 and nyquist > 60.0:
            b_env, a_env = scipy.signal.butter(2, 38.0 / nyquist, btype="low")
            final_env = np.clip(scipy.signal.filtfilt(b_env, a_env, final_env), 0.0, 1.0)

            b_frq, a_frq = scipy.signal.butter(2, 16.0 / nyquist, btype="low")
            inst_freq = np.clip(
                scipy.signal.filtfilt(b_frq, a_frq, inst_freq),
                cls.MIN_FREQ_HZ,
                cls.MAX_FREQ_HZ,
            )

        # Gentle off-resonance LRA compensation whenever frequency sweeps outside 120–200 Hz
        comp_gain = cls._compute_wideband_compensation(inst_freq)
        final_env = np.clip(final_env * comp_gain, 0.0, 0.98)

        phase = np.cumsum((2.0 * np.pi * inst_freq) / float(sr), dtype=np.float64)
        return (final_env * np.sin(phase)).astype(np.float32)

    @staticmethod
    def build_lpf_preview(
        mono_audio: np.ndarray,
        haptic_wave: np.ndarray,
        sr: int,
        mode: str = "Mix",
    ) -> np.ndarray:
        """Creates an audible low-pass-filtered haptic preview mix (Mix | Audio | Haptic LPF)."""
        n = min(len(mono_audio), len(haptic_wave))
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        audio_seg = mono_audio[:n].astype(np.float64)
        haptic_seg = haptic_wave[:n].astype(np.float64)

        if mode == "Audio":
            return np.clip(audio_seg, -1.0, 1.0).astype(np.float32)

        nyquist = 0.5 * float(sr)
        if n > 32 and nyquist > 260.0:
            b, a = scipy.signal.butter(4, 220.0 / nyquist, btype="low")
            haptic_lpf = scipy.signal.filtfilt(b, a, haptic_seg)
        else:
            haptic_lpf = haptic_seg

        if mode == "Haptic LPF":
            return np.clip(haptic_lpf * 0.92, -1.0, 1.0).astype(np.float32)

        # Mix mode: balanced original audio + warm low-pass filtered haptic pulse
        mixed = np.tanh((0.72 * audio_seg) + (0.62 * haptic_lpf))
        return mixed.astype(np.float32)

    @classmethod
    def export_haptic_ogg(
        cls,
        mono_audio: np.ndarray,
        haptic_wave: np.ndarray,
        sr: int,
        output_path: str,
    ) -> None:
        """Streams 2-channel [Mono Audio, Mono Haptic] to OGG Vorbis with ANDROID_HAPTIC=1."""
        n = min(len(mono_audio), len(haptic_wave))
        multichannel = np.ascontiguousarray(
            np.column_stack([mono_audio[:n], haptic_wave[:n]]),
            dtype=np.float32,
        )

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if os.path.exists(output_path):
            os.remove(output_path)

        with sf.SoundFile(
            output_path,
            mode="w",
            samplerate=int(sr),
            channels=2,
            format="OGG",
            subtype="VORBIS",
        ) as ogg_file:
            for start_idx in range(0, n, cls.WRITE_CHUNK_FRAMES):
                end_idx = min(start_idx + cls.WRITE_CHUNK_FRAMES, n)
                ogg_file.write(multichannel[start_idx:end_idx])

        tags = OggVorbis(output_path)
        tags["ANDROID_HAPTIC"] = ["1"]
        tags.save()


class _AudioPreviewPlayer:
    """Zero-extra-dependency asynchronous WAV preview player (Windows/macOS/Linux)."""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._temp_path: str | None = None
        self.is_playing = False
        self.start_wall = 0.0
        self.start_sec = 0.0
        self.clip_duration = 0.0

    def play(self, samples: np.ndarray, sr: int, start_sec: float) -> bool:
        self.stop()
        if len(samples) < 16:
            return False

        fd, tmp_path = tempfile.mkstemp(prefix="android_haptic_prev_", suffix=".wav")
        os.close(fd)
        self._temp_path = tmp_path

        pcm16 = np.clip(samples, -1.0, 1.0)
        sf.write(tmp_path, pcm16, int(sr), subtype="PCM_16")

        self.start_sec = float(start_sec)
        self.clip_duration = len(samples) / float(sr)
        self.start_wall = time.perf_counter()

        try:
            if sys.platform == "win32":
                import winsound

                winsound.PlaySound(tmp_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                self.is_playing = True
                return True

            if sys.platform == "darwin":
                self._proc = subprocess.Popen(
                    ["afplay", tmp_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.is_playing = True
                return True

            # Linux: try ffplay, then aplay, then paplay
            for cmd in (
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", tmp_path],
                ["aplay", "-q", tmp_path],
                ["paplay", tmp_path],
            ):
                if subprocess.run(["which", cmd[0]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                    self._proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self.is_playing = True
                    return True
        except Exception:
            self.stop()
            return False

        self.stop()
        return False

    def current_position(self) -> float:
        if not self.is_playing:
            return self.start_sec
        elapsed = time.perf_counter() - self.start_wall
        return self.start_sec + elapsed

    def stop(self) -> None:
        self.is_playing = False
        if sys.platform == "win32":
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

        if self._temp_path and os.path.exists(self._temp_path):
            try:
                os.remove(self._temp_path)
            except OSError:
                pass
        self._temp_path = None


class HapticSequencerWindow(ctk.CTkToplevel):
    """
    Material 3 Expressive DAW-like Haptic Sequencer for editing transcribed
    organic haptic clips, Amplitude (0–100%) and Frequency (80–250 Hz) automation,
    auditioning LPF haptic previews, and exporting ANDROID_HAPTIC=1 OGG files.
    """

    WINDOW_TITLE = "Haptic Sequencer — Ringtone Haptic Generator for Android (ver. 1.0.0)"

    RULER_H = 34
    DEFAULT_WAVE_H = 112
    DEFAULT_CLIP_H = 118
    DEFAULT_AMP_H = 96
    DEFAULT_FREQ_H = 96
    MIN_LANE_H = 56
    MAX_LANE_H = 360

    EDGE_GRAB_PX = 7
    NODE_HIT_RADIUS_PX = 9
    DIVIDER_GRAB_PX = 5
    MAX_UNDO_STATES = 50

    SHAPE_COLORS = {
        "Original": ("#6D4AFF", "#C4B5FD"),
        "Click": ("#C93B5B", "#FFB1C1"),
        "Punch": ("#365CAE", "#AEC6FF"),
        "Swell": ("#006B6B", "#53DBD9"),
        "Rumble": ("#985A00", "#FFBA49"),
    }

    SNAP_DIVISIONS = {
        "Off": 0,
        "1/4": 1,
        "1/8": 2,
        "1/16": 4,
    }

    def __init__(
        self,
        master,
        tokens: dict[str, tuple[str, str]],
        appearance_mode: str,
        mono_audio: np.ndarray,
        sr: int,
        stem_ref_mix: np.ndarray | None = None,
        clips: list[dict] | None = None,
        automation: dict[str, list[tuple[float, float]]] | None = None,
        bpm: float = 120.0,
        output_path: str = "",
        source_name: str = "Audio Track",
        on_export_complete: Callable[[str], None] | None = None,
    ):
        super().__init__(master)

        self.m3 = tokens
        self.appearance_mode = appearance_mode
        self.mono_audio = np.asarray(mono_audio, dtype=np.float32).reshape(-1)
        self.sr = int(sr)
        self.num_samples = len(self.mono_audio)
        self.duration_sec = max(0.5, self.num_samples / float(self.sr))

        # Resizable lane heights (in raw canvas pixels)
        self.wave_h: int = self.DEFAULT_WAVE_H
        self.clip_h: int = self.DEFAULT_CLIP_H
        self.amp_h: int = self.DEFAULT_AMP_H
        self.freq_h: int = self.DEFAULT_FREQ_H
        self._lane_headers: dict[str, tk.Frame] = {}

        if stem_ref_mix is not None and len(stem_ref_mix) > 0:
            s_arr = np.asarray(stem_ref_mix, dtype=np.float32).reshape(-1)
            if len(s_arr) < self.num_samples:
                s_arr = np.pad(s_arr, (0, self.num_samples - len(s_arr)))
            self.stem_ref_mix = s_arr[: self.num_samples]
        else:
            self.stem_ref_mix = None

        self.output_path = output_path
        self.source_name = source_name
        self.on_export_complete = on_export_complete

        # Sequencer timeline state
        self._next_clip_id = 1
        self.clips: list[dict] = self._normalize_clips(clips or [])
        self.amp_points: list[list[float]] = self._normalize_automation(
            (automation or {}).get("amplitude"),
            min_v=0.0,
            max_v=1.0,
            default_v=1.0,
            scale_pct_if_over_one=True,
        )
        self.freq_points: list[list[float]] = self._normalize_automation(
            (automation or {}).get("frequency"),
            min_v=HapticTimelineRenderer.MIN_FREQ_HZ,
            max_v=HapticTimelineRenderer.MAX_FREQ_HZ,
            default_v=HapticTimelineRenderer.BASE_FREQ_HZ,
            scale_pct_if_over_one=False,
        )

        self.selected_clip_id: int | None = self.clips[0]["id"] if self.clips else None
        self.brush_shape = "Punch"

        # Undo / Redo & Clipboard state
        self._undo_stack: list[tuple[list[dict], list[list[float]], list[list[float]]]] = []
        self._redo_stack: list[tuple[list[dict], list[list[float]], list[list[float]]]] = []
        self._clipboard_clip: dict | None = None
        self._amp_slider_dragging = False
        self._freq_slider_dragging = False

        # Viewport & transport state
        self.bpm_val = float(np.clip(bpm if bpm and bpm > 0 else 120.0, 40.0, 240.0))
        self.bpm_var = ctk.StringVar(value=f"{self.bpm_val:.1f}")
        self.snap_var = ctk.StringVar(value="1/8")
        self.preview_mode_var = ctk.StringVar(value="Mix")
        self.show_stem_var = ctk.BooleanVar(value=self.stem_ref_mix is not None)

        self.clip_shape_var = ctk.StringVar(value="Punch")
        self.clip_amp_var = ctk.DoubleVar(value=85.0)
        self.clip_freq_var = ctk.DoubleVar(value=160.0)

        self.px_per_sec = max(40.0, min(260.0, 960.0 / max(1.0, min(self.duration_sec, 12.0))))
        self.view_start_sec = 0.0
        self.playhead_sec = 0.0

        # Drag & hover interaction state
        self._drag_state: dict | None = None
        self._hovered_divider: str | None = None
        self._hover_tooltip: tuple[float, float, str] | None = None
        self._is_exporting = False
        self._closed = False
        self._play_timer_id: str | None = None
        self._player = _AudioPreviewPlayer()

        # Window setup
        self.title(self.WINDOW_TITLE)
        self.geometry("1260x820")
        self.minsize(960, 680)
        self.configure(fg_color=self.m3["md-sys-color-surface"])
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._sync_inspector_from_selection()
        self._bind_shortcuts()

        self.after(60, self._fit_timeline_to_view)
        self.after(140, self._sync_dwm_caption)

    @property
    def total_canvas_h(self) -> int:
        return self.RULER_H + self.wave_h + self.clip_h + self.amp_h + self.freq_h

    def _get_lane_height(self, lane: str) -> int:
        if lane == "wave":
            return self.wave_h
        if lane == "clips":
            return self.clip_h
        if lane == "amp":
            return self.amp_h
        if lane == "freq":
            return self.freq_h
        return self.RULER_H

    def _set_lane_height(self, lane: str, height: int) -> None:
        clamped = int(np.clip(height, self.MIN_LANE_H, self.MAX_LANE_H))
        if lane == "wave":
            self.wave_h = clamped
        elif lane == "clips":
            self.clip_h = clamped
        elif lane == "amp":
            self.amp_h = clamped
        elif lane == "freq":
            self.freq_h = clamped

    def _default_lane_height(self, lane: str) -> int:
        return {
            "wave": self.DEFAULT_WAVE_H,
            "clips": self.DEFAULT_CLIP_H,
            "amp": self.DEFAULT_AMP_H,
            "freq": self.DEFAULT_FREQ_H,
        }.get(lane, self.RULER_H)

    # ==========================================================================
    # UNDO / REDO HISTORY MANAGEMENT
    # ==========================================================================
    def _capture_snapshot(self) -> tuple[list[dict], list[list[float]], list[list[float]]]:
        return (
            [_clone_clip(c) for c in self.clips],
            [list(p) for p in self.amp_points],
            [list(p) for p in self.freq_points],
        )

    def _push_undo(
        self,
        snapshot: tuple[list[dict], list[list[float]], list[list[float]]] | None = None,
    ) -> None:
        snap = snapshot if snapshot is not None else self._capture_snapshot()
        self._undo_stack.append(snap)
        if len(self._undo_stack) > self.MAX_UNDO_STATES:
            del self._undo_stack[: len(self._undo_stack) - self.MAX_UNDO_STATES]
        self._redo_stack.clear()

    def _restore_snapshot(
        self,
        snapshot: tuple[list[dict], list[list[float]], list[list[float]]],
    ) -> None:
        clips_snap, amp_snap, freq_snap = snapshot
        self.clips = [_clone_clip(c) for c in clips_snap]
        self.amp_points = [list(p) for p in amp_snap]
        self.freq_points = [list(p) for p in freq_snap]

        if self.clips:
            self._next_clip_id = max(self._next_clip_id, max(c["id"] for c in self.clips) + 1)

        valid_ids = {c["id"] for c in self.clips}
        if self.selected_clip_id not in valid_ids:
            self.selected_clip_id = self.clips[0]["id"] if self.clips else None

        self._amp_slider_dragging = False
        self._freq_slider_dragging = False
        self._sync_inspector_from_selection()
        self._redraw_timeline()

    def _undo(self) -> None:
        if not self._undo_stack:
            self.status_lbl.configure(text="Nothing to undo.")
            return
        self._redo_stack.append(self._capture_snapshot())
        if len(self._redo_stack) > self.MAX_UNDO_STATES:
            del self._redo_stack[: len(self._redo_stack) - self.MAX_UNDO_STATES]
        snap = self._undo_stack.pop()
        self._restore_snapshot(snap)
        self.status_lbl.configure(text=f"Undo ({len(self._undo_stack)} remaining).")

    def _redo(self) -> None:
        if not self._redo_stack:
            self.status_lbl.configure(text="Nothing to redo.")
            return
        self._undo_stack.append(self._capture_snapshot())
        if len(self._undo_stack) > self.MAX_UNDO_STATES:
            del self._undo_stack[: len(self._undo_stack) - self.MAX_UNDO_STATES]
        snap = self._redo_stack.pop()
        self._restore_snapshot(snap)
        self.status_lbl.configure(text=f"Redo ({len(self._redo_stack)} remaining).")

    # ==========================================================================
    # DATA NORMALIZATION
    # ==========================================================================
    def _normalize_clips(self, raw_clips: list[dict]) -> list[dict]:
        normalized = []
        for item in raw_clips:
            start = float(np.clip(item.get("start", 0.0), 0.0, max(0.0, self.duration_sec - 0.02)))
            dur = float(np.clip(item.get("duration", 0.08), 0.02, max(0.02, self.duration_sec - start)))
            shape = str(item.get("shape", "Punch"))
            if shape not in HapticTimelineRenderer.VALID_SHAPES:
                shape = "Punch"
            amp = float(item.get("amplitude", 0.85))
            if amp > 1.0:
                amp = amp / 100.0
            amp = float(np.clip(amp, 0.02, 1.0))
            freq = float(
                np.clip(
                    item.get("frequency", HapticTimelineRenderer.BASE_FREQ_HZ),
                    HapticTimelineRenderer.MIN_FREQ_HZ,
                    HapticTimelineRenderer.MAX_FREQ_HZ,
                )
            )
            raw_curve = item.get("env_curve")
            curve = [float(np.clip(v, 0.0, 1.0)) for v in raw_curve] if raw_curve else None
            orig_raw = item.get("orig_env_curve") or raw_curve
            orig_curve = [float(np.clip(v, 0.0, 1.0)) for v in orig_raw] if orig_raw else None

            normalized.append(
                {
                    "id": self._alloc_clip_id(),
                    "start": start,
                    "duration": dur,
                    "shape": shape,
                    "amplitude": amp,
                    "frequency": freq,
                    "env_curve": curve,
                    "orig_env_curve": orig_curve,
                }
            )
        normalized.sort(key=lambda c: c["start"])
        return normalized

    def _normalize_automation(
        self,
        raw_points: list[tuple[float, float]] | None,
        min_v: float,
        max_v: float,
        default_v: float,
        scale_pct_if_over_one: bool,
    ) -> list[list[float]]:
        if not raw_points:
            return [[0.0, default_v], [self.duration_sec, default_v]]

        pts: list[list[float]] = []
        vals = [float(p[1]) for p in raw_points]
        div = 100.0 if (scale_pct_if_over_one and vals and max(vals) > 1.01) else 1.0

        for t_raw, v_raw in raw_points:
            t_c = float(np.clip(t_raw, 0.0, self.duration_sec))
            v_c = float(np.clip(float(v_raw) / div, min_v, max_v))
            pts.append([t_c, v_c])

        pts.sort(key=lambda p: p[0])

        # Ensure clean endpoints spanning [0.0, duration_sec]
        if pts[0][0] > 0.02:
            pts.insert(0, [0.0, pts[0][1]])
        else:
            pts[0][0] = 0.0

        if pts[-1][0] < self.duration_sec - 0.02:
            pts.append([self.duration_sec, pts[-1][1]])
        else:
            pts[-1][0] = self.duration_sec

        return pts

    def _alloc_clip_id(self) -> int:
        cid = self._next_clip_id
        self._next_clip_id += 1
        return cid

    def _get_selected_clip(self) -> dict | None:
        if self.selected_clip_id is None:
            return None
        for clip in self.clips:
            if clip["id"] == self.selected_clip_id:
                return clip
        return None

    # ==========================================================================
    # UI CONSTRUCTION (MATERIAL 3 EXPRESSIVE)
    # ==========================================================================
    def _c(self, token_key: str) -> str:
        return M3Animator.resolve_mode_color(self.m3[token_key])

    def _sync_dwm_caption(self) -> None:
        if self._closed:
            return
        is_dark = self.appearance_mode == "Dark"
        surf_hex = self._c("md-sys-color-surface")
        M3ExpressiveTheme.apply_windows_dwm_titlebar(self.winfo_id(), is_dark, surf_hex)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        f_title = ctk.CTkFont(family="Segoe UI Variable Display", size=17, weight="bold")
        f_label = ctk.CTkFont(family="Segoe UI Variable Text", size=12, weight="bold")
        f_caption = ctk.CTkFont(family="Segoe UI Variable Text", size=11)
        f_mono = ctk.CTkFont(family="Consolas", size=12, weight="bold")

        # ----------------------------------------------------------------------
        # ROW 0: TOP TRANSPORT & BPM GRID BAR
        # ----------------------------------------------------------------------
        self.toolbar = ctk.CTkFrame(
            self,
            fg_color=self.m3["md-sys-color-surface-container"],
            corner_radius=22,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.toolbar.grid(row=0, column=0, padx=16, pady=(14, 8), sticky="ew")
        self.toolbar.grid_columnconfigure(1, weight=1)

        # Left Transport Group
        left_bar = ctk.CTkFrame(self.toolbar, fg_color="transparent")
        left_bar.grid(row=0, column=0, padx=(12, 6), pady=10, sticky="w")

        self.play_btn = ctk.CTkButton(
            left_bar,
            text="▶  Play",
            width=88,
            height=36,
            corner_radius=18,
            font=f_label,
            fg_color=self.m3["md-sys-color-primary"],
            hover_color=self.m3["md-sys-color-primary-hover"],
            text_color=self.m3["md-sys-color-on-primary"],
            command=self._toggle_playback,
        )
        self.play_btn.pack(side="left", padx=(0, 6))

        self.stop_btn = ctk.CTkButton(
            left_bar,
            text="⏹",
            width=36,
            height=36,
            corner_radius=18,
            font=f_label,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=self._stop_playback,
        )
        self.stop_btn.pack(side="left", padx=(0, 8))

        self.time_badge = ctk.CTkLabel(
            left_bar,
            text=self._format_timecode(0.0),
            width=128,
            height=34,
            corner_radius=14,
            font=f_mono,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.time_badge.pack(side="left", padx=(0, 8))

        self.preview_group = M3ExpressiveButtonGroup(
            left_bar,
            options=["Mix", "Audio", "Haptic LPF"],
            variable=self.preview_mode_var,
            tokens=self.m3,
            command=self._on_preview_mode_changed,
        )
        for opt_name, btn in self.preview_group.buttons.items():
            btn.configure(width=82 if opt_name == "Haptic LPF" else 62)
        self.preview_group.pack(side="left")

        # Center BPM, Snap & Zoom Controls
        mid_bar = ctk.CTkFrame(self.toolbar, fg_color="transparent")
        mid_bar.grid(row=0, column=1, padx=6, pady=10)

        ctk.CTkLabel(
            mid_bar,
            text="BPM",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface-variant"],
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            mid_bar,
            text="−",
            width=26,
            height=30,
            corner_radius=12,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=lambda: self._nudge_bpm(-1.0),
        ).pack(side="left", padx=2)

        self.bpm_entry = ctk.CTkEntry(
            mid_bar,
            textvariable=self.bpm_var,
            width=54,
            height=30,
            corner_radius=10,
            justify="center",
            font=f_mono,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            border_color=self.m3["md-sys-color-outline-variant"],
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.bpm_entry.pack(side="left", padx=2)
        self.bpm_entry.bind("<Return>", self._on_bpm_return)
        self.bpm_entry.bind("<FocusOut>", lambda _: self._commit_bpm_entry())

        ctk.CTkButton(
            mid_bar,
            text="+",
            width=26,
            height=30,
            corner_radius=12,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=lambda: self._nudge_bpm(1.0),
        ).pack(side="left", padx=(2, 10))

        ctk.CTkLabel(
            mid_bar,
            text="Snap",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface-variant"],
        ).pack(side="left", padx=(0, 5))

        self.snap_group = M3ExpressiveButtonGroup(
            mid_bar,
            options=["Off", "1/4", "1/8", "1/16"],
            variable=self.snap_var,
            tokens=self.m3,
            command=lambda _: self._redraw_timeline(),
        )
        for btn in self.snap_group.buttons.values():
            btn.configure(width=44)
        self.snap_group.pack(side="left", padx=(0, 10))

        # Zoom controls
        ctk.CTkButton(
            mid_bar,
            text="−",
            width=28,
            height=30,
            corner_radius=12,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=lambda: self._zoom_by(0.75),
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            mid_bar,
            text="Fit",
            width=40,
            height=30,
            corner_radius=12,
            font=f_caption,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=self._fit_timeline_to_view,
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            mid_bar,
            text="+",
            width=28,
            height=30,
            corner_radius=12,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=lambda: self._zoom_by(1.33),
        ).pack(side="left", padx=2)

        # Right Export Button
        right_bar = ctk.CTkFrame(self.toolbar, fg_color="transparent")
        right_bar.grid(row=0, column=2, padx=(6, 12), pady=10, sticky="e")

        self.export_btn = ctk.CTkButton(
            right_bar,
            text="✦  Export Haptic .OGG",
            width=168,
            height=38,
            corner_radius=19,
            font=f_label,
            fg_color=self.m3["md-sys-color-primary"],
            hover_color=self.m3["md-sys-color-primary-hover"],
            text_color=self.m3["md-sys-color-on-primary"],
            command=self._start_export,
        )
        self.export_btn.pack(side="right")

        # ----------------------------------------------------------------------
        # ROW 1: MULTI-LANE TIMELINE WORKSPACE (SYNCED HEADERS + VIRTUAL CANVAS)
        # ----------------------------------------------------------------------
        self.timeline_card = ctk.CTkFrame(
            self,
            fg_color=self.m3["md-sys-color-surface-container"],
            corner_radius=24,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.timeline_card.grid(row=1, column=0, padx=16, pady=6, sticky="nsew")
        self.timeline_card.grid_columnconfigure(1, weight=1)
        self.timeline_card.grid_rowconfigure(1, weight=1)

        # Sub-header strip showing track name & clip count
        hdr_strip = ctk.CTkFrame(self.timeline_card, fg_color="transparent")
        hdr_strip.grid(row=0, column=0, columnspan=3, padx=18, pady=(12, 6), sticky="ew")
        hdr_strip.grid_columnconfigure(0, weight=1)

        self.track_title_lbl = ctk.CTkLabel(
            hdr_strip,
            text=f"Track: {self.source_name}  •  {self.duration_sec:.2f}s @ {self.sr // 1000} kHz",
            font=f_title,
            text_color=self.m3["md-sys-color-on-surface"],
            anchor="w",
        )
        self.track_title_lbl.grid(row=0, column=0, sticky="w")

        self.clip_count_badge = ctk.CTkLabel(
            hdr_strip,
            text=f"{len(self.clips)} Haptic Clips",
            font=f_caption,
            fg_color=self.m3["md-sys-color-tertiary-container"],
            text_color=self.m3["md-sys-color-on-tertiary-container"],
            corner_radius=12,
            padx=12,
            pady=3,
        )
        self.clip_count_badge.grid(row=0, column=1, sticky="e")

        bg_low = self._c("md-sys-color-surface-container-low")

        # Fixed Left Track Header Column (vertically synced with timeline canvas)
        self.header_col = ctk.CTkFrame(
            self.timeline_card,
            width=164,
            height=self.total_canvas_h + 12,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            corner_radius=16,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.header_col.grid(row=1, column=0, padx=(14, 6), pady=(0, 8), sticky="ns")
        self.header_col.grid_propagate(False)
        self.header_col.pack_propagate(False)

        self.header_canvas = tk.Canvas(
            self.header_col,
            width=152,
            bg=bg_low,
            highlightthickness=0,
            bd=0,
        )
        self.header_canvas.pack(fill="both", expand=True, padx=4, pady=6)

        self.header_inner = tk.Frame(
            self.header_canvas,
            bg=bg_low,
            height=self.total_canvas_h,
        )
        self.header_inner.pack_propagate(False)
        self._header_win_id = self.header_canvas.create_window(
            (0, 0),
            window=self.header_inner,
            anchor="nw",
            width=152,
            height=self.total_canvas_h,
        )

        self._build_track_headers(f_label, f_caption)
        self.header_canvas.bind("<Configure>", lambda _: self._sync_lane_heights())
        self._bind_vertical_wheel_recursive(self.header_canvas)
        self._bind_vertical_wheel_recursive(self.header_inner)

        # Right Scrollable/Zoomable Timeline Canvas Container
        canvas_wrap = ctk.CTkFrame(
            self.timeline_card,
            height=self.total_canvas_h + 12,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            corner_radius=16,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        canvas_wrap.grid(row=1, column=1, padx=(0, 6), pady=(0, 8), sticky="nsew")
        canvas_wrap.grid_propagate(False)
        canvas_wrap.grid_columnconfigure(0, weight=1)
        canvas_wrap.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_wrap,
            height=self.total_canvas_h,
            bg=bg_low,
            highlightthickness=0,
            bd=0,
            yscrollcommand=self._on_canvas_yscroll,
        )
        self.canvas.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")

        self.v_scroll = ctk.CTkScrollbar(
            self.timeline_card,
            orientation="vertical",
            command=self._on_v_scrollbar,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            button_color=self.m3["md-sys-color-surface-container-highest"],
            button_hover_color=self.m3["md-sys-color-primary"],
        )
        self.v_scroll.grid(row=1, column=2, padx=(0, 14), pady=(0, 8), sticky="ns")

        self.h_scroll = ctk.CTkScrollbar(
            self.timeline_card,
            orientation="horizontal",
            command=self._on_scrollbar,
            fg_color=self.m3["md-sys-color-surface-container-low"],
            button_color=self.m3["md-sys-color-surface-container-highest"],
            button_hover_color=self.m3["md-sys-color-primary"],
        )
        self.h_scroll.grid(row=2, column=1, padx=(0, 6), pady=(0, 12), sticky="ew")

        # Bind canvas interactions
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.canvas.bind("<Button-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Double-Button-1>", self._on_canvas_double_click)
        self.canvas.bind("<Button-3>", self._on_canvas_right_click)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._on_linux_wheel(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self._on_linux_wheel(e, -1))

        # ----------------------------------------------------------------------
        # ROW 2: BOTTOM CLIP & AUTOMATION INSPECTOR DOCK
        # ----------------------------------------------------------------------
        self.inspector = ctk.CTkFrame(
            self,
            fg_color=self.m3["md-sys-color-surface-container"],
            corner_radius=22,
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
        )
        self.inspector.grid(row=2, column=0, padx=16, pady=(6, 14), sticky="ew")
        self.inspector.grid_columnconfigure(1, weight=1)

        # Left Inspector: Clip Shape & Parameters
        insp_left = ctk.CTkFrame(self.inspector, fg_color="transparent")
        insp_left.grid(row=0, column=0, padx=(18, 12), pady=12, sticky="w")

        self.sel_info_lbl = ctk.CTkLabel(
            insp_left,
            text="Clip Shape & Shaper",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
            anchor="w",
        )
        self.sel_info_lbl.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))

        self.shape_group = M3ExpressiveButtonGroup(
            insp_left,
            options=list(HapticTimelineRenderer.VALID_SHAPES),
            variable=self.clip_shape_var,
            tokens=self.m3,
            command=self._on_clip_shape_changed,
        )
        for opt_name, btn in self.shape_group.buttons.items():
            btn.configure(width=72 if opt_name == "Original" else 64)
        self.shape_group.grid(row=1, column=0, columnspan=3, sticky="ew")

        # Center Inspector: Sliders for Selected Clip Amplitude & Frequency
        insp_mid = ctk.CTkFrame(self.inspector, fg_color="transparent")
        insp_mid.grid(row=0, column=1, padx=12, pady=12, sticky="ew")
        insp_mid.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            insp_mid,
            text="Clip Amplitude",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        ).grid(row=0, column=0, padx=(0, 10), pady=4, sticky="w")

        self.clip_amp_slider = ctk.CTkSlider(
            insp_mid,
            from_=2.0,
            to=100.0,
            number_of_steps=98,
            variable=self.clip_amp_var,
            fg_color=self.m3["md-sys-color-surface-container-highest"],
            progress_color=self.m3["md-sys-color-primary"],
            button_color=self.m3["md-sys-color-primary"],
            button_hover_color=self.m3["md-sys-color-primary-hover"],
            command=self._on_clip_amp_slider,
        )
        self.clip_amp_slider.grid(row=0, column=1, sticky="ew", pady=4)
        self._bind_slider_release(self.clip_amp_slider, self._on_amp_slider_release)

        self.clip_amp_badge = ctk.CTkLabel(
            insp_mid,
            text="85%",
            width=124,
            corner_radius=12,
            font=f_mono,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.clip_amp_badge.grid(row=0, column=2, padx=(10, 0), pady=4)

        ctk.CTkLabel(
            insp_mid,
            text="Clip Base Freq",
            font=f_label,
            text_color=self.m3["md-sys-color-on-surface"],
        ).grid(row=1, column=0, padx=(0, 10), pady=4, sticky="w")

        self.clip_freq_slider = ctk.CTkSlider(
            insp_mid,
            from_=HapticTimelineRenderer.MIN_FREQ_HZ,
            to=HapticTimelineRenderer.MAX_FREQ_HZ,
            number_of_steps=170,
            variable=self.clip_freq_var,
            fg_color=self.m3["md-sys-color-surface-container-highest"],
            progress_color=self.m3["md-sys-color-primary"],
            button_color=self.m3["md-sys-color-primary"],
            button_hover_color=self.m3["md-sys-color-primary-hover"],
            command=self._on_clip_freq_slider,
        )
        self.clip_freq_slider.grid(row=1, column=1, sticky="ew", pady=4)
        self._bind_slider_release(self.clip_freq_slider, self._on_freq_slider_release)

        self.clip_freq_badge = ctk.CTkLabel(
            insp_mid,
            text=format_freq_with_note(HapticTimelineRenderer.BASE_FREQ_HZ),
            width=124,
            corner_radius=12,
            font=f_mono,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            text_color=self.m3["md-sys-color-on-surface"],
        )
        self.clip_freq_badge.grid(row=1, column=2, padx=(10, 0), pady=4)

        # Right Inspector: Quick Actions
        insp_right = ctk.CTkFrame(self.inspector, fg_color="transparent")
        insp_right.grid(row=0, column=2, padx=(12, 18), pady=12, sticky="e")

        row_top_btns = ctk.CTkFrame(insp_right, fg_color="transparent")
        row_top_btns.pack(fill="x", pady=(0, 6))

        ctk.CTkButton(
            row_top_btns,
            text="+ Add Clip",
            width=96,
            height=32,
            corner_radius=16,
            font=f_label,
            fg_color=self.m3["md-sys-color-secondary-container"],
            hover_color=self.m3["md-sys-color-secondary-container-hover"],
            text_color=self.m3["md-sys-color-on-secondary-container"],
            command=self._add_clip_at_playhead,
        ).pack(side="left", padx=(0, 6))

        self.del_clip_btn = ctk.CTkButton(
            row_top_btns,
            text="Delete Clip",
            width=96,
            height=32,
            corner_radius=16,
            font=f_label,
            fg_color=self.m3["md-sys-color-surface-container-high"],
            hover_color=self.m3["md-sys-color-surface-container-highest"],
            text_color=self.m3["md-sys-color-on-surface"],
            command=self._delete_selected_clip,
        )
        self.del_clip_btn.pack(side="left")

        row_bot_btns = ctk.CTkFrame(insp_right, fg_color="transparent")
        row_bot_btns.pack(fill="x")

        ctk.CTkButton(
            row_bot_btns,
            text="Flat Amp (100%)",
            width=96,
            height=28,
            corner_radius=14,
            font=f_caption,
            fg_color="transparent",
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
            hover_color=self.m3["md-sys-color-surface-container-high"],
            text_color=self.m3["md-sys-color-on-surface-variant"],
            command=self._reset_amp_lane,
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            row_bot_btns,
            text="Flat Freq (160Hz)",
            width=96,
            height=28,
            corner_radius=14,
            font=f_caption,
            fg_color="transparent",
            border_width=1,
            border_color=self.m3["md-sys-color-outline-variant"],
            hover_color=self.m3["md-sys-color-surface-container-high"],
            text_color=self.m3["md-sys-color-on-surface-variant"],
            command=self._reset_freq_lane,
        ).pack(side="left")

        # Bottom Status Bar inside Inspector
        self.status_lbl = ctk.CTkLabel(
            self.inspector,
            text=(
                "Ready • Transcribed clips preserve organic audio contours (Original) • "
                "Ctrl+Z/Y: Undo/Redo • Ctrl+C/X/V/D: Edit • Arrows: Nudge • Space: Play • Ctrl+S: Export"
            ),
            font=f_caption,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            anchor="w",
        )
        self.status_lbl.grid(row=1, column=0, columnspan=3, padx=18, pady=(0, 10), sticky="ew")

    @staticmethod
    def _bind_slider_release(slider: ctk.CTkSlider, callback: Callable) -> None:
        slider.bind("<ButtonRelease-1>", callback, add="+")
        inner_canvas = getattr(slider, "_canvas", None)
        if inner_canvas is not None:
            inner_canvas.bind("<ButtonRelease-1>", callback, add="+")

    def _on_amp_slider_release(self, _event=None) -> None:
        self._amp_slider_dragging = False

    def _on_freq_slider_release(self, _event=None) -> None:
        self._freq_slider_dragging = False

    def _build_track_headers(self, f_label, f_caption) -> None:
        """Builds pixel-exact track header rows aligned vertically with the 5 canvas lanes."""
        bg_low = self._c("md-sys-color-surface-container-low")
        bg_tok = self.m3["md-sys-color-surface-container-low"]
        outline_v = self._c("md-sys-color-outline-variant")

        def _make_lane_row(key: str, height_px: int) -> tk.Frame:
            row = tk.Frame(self.header_inner, height=int(height_px), bg=bg_low, bd=0, highlightthickness=0)
            row.pack(side="top", fill="x")
            row.pack_propagate(False)
            sep = tk.Frame(row, height=1, bg=outline_v, bd=0, highlightthickness=0)
            sep.pack(side="bottom", fill="x")
            body = tk.Frame(row, bg=bg_low, bd=0, highlightthickness=0)
            body.pack(side="top", fill="both", expand=True, padx=8)
            self._lane_headers[key] = row
            return body

        # Lane 0: Ruler
        h0 = _make_lane_row("ruler", self.RULER_H)
        ctk.CTkLabel(
            h0,
            text="GRID / TIME",
            font=f_caption,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            anchor="w",
        ).pack(fill="both", expand=True)

        # Lane 1: Audio Waveform
        h1 = _make_lane_row("wave", self.wave_h)
        ctk.CTkLabel(
            h1,
            text="AUDIO WAVEFORM",
            font=f_label,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-surface"],
            anchor="w",
        ).pack(anchor="w", pady=(8, 1))
        ctk.CTkLabel(
            h1,
            text="48 kHz Mono Source",
            font=f_caption,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            anchor="w",
        ).pack(anchor="w")
        if self.stem_ref_mix is not None:
            ctk.CTkCheckBox(
                h1,
                text="Stem Overlay",
                variable=self.show_stem_var,
                font=f_caption,
                bg_color=bg_tok,
                checkbox_width=16,
                checkbox_height=16,
                corner_radius=5,
                fg_color=self.m3["md-sys-color-primary"],
                hover_color=self.m3["md-sys-color-primary-hover"],
                text_color=self.m3["md-sys-color-on-surface-variant"],
                command=self._redraw_timeline,
            ).pack(anchor="w", pady=(6, 0))

        # Lane 2: Haptic Clips
        h2 = _make_lane_row("clips", self.clip_h)
        ctk.CTkLabel(
            h2,
            text="HAPTIC CLIPS",
            font=f_label,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-surface"],
            anchor="w",
        ).pack(anchor="w", pady=(8, 1))
        ctk.CTkLabel(
            h2,
            text="Original • Click • Punch\nSwell • Rumble",
            font=f_caption,
            justify="left",
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-surface-variant"],
            anchor="w",
        ).pack(anchor="w")

        # Lane 3: Amplitude Automation
        h3 = _make_lane_row("amp", self.amp_h)
        ctk.CTkLabel(
            h3,
            text="AMPLITUDE",
            font=f_label,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-surface"],
            anchor="w",
        ).pack(anchor="w", pady=(8, 1))
        ctk.CTkLabel(
            h3,
            text="0% – 100% Gain",
            font=f_caption,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-primary"],
            anchor="w",
        ).pack(anchor="w")

        # Lane 4: Frequency Automation
        h4 = _make_lane_row("freq", self.freq_h)
        ctk.CTkLabel(
            h4,
            text="LRA FREQUENCY",
            font=f_label,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-surface"],
            anchor="w",
        ).pack(anchor="w", pady=(8, 1))
        ctk.CTkLabel(
            h4,
            text="80–250 Hz (D#2–B3)",
            font=f_caption,
            fg_color="transparent",
            bg_color=bg_tok,
            text_color=self.m3["md-sys-color-on-tertiary-container"],
            anchor="w",
        ).pack(anchor="w")

    def _bind_vertical_wheel_recursive(self, widget) -> None:
        widget.bind("<MouseWheel>", self._on_header_mouse_wheel, add="+")
        widget.bind("<Button-4>", lambda e: self._on_header_linux_wheel(e, 1), add="+")
        widget.bind("<Button-5>", lambda e: self._on_header_linux_wheel(e, -1), add="+")
        for child in widget.winfo_children():
            self._bind_vertical_wheel_recursive(child)

    # ==========================================================================
    # LANE HEIGHT SYNC & VERTICAL SCROLLING
    # ==========================================================================
    def _sync_lane_heights(self) -> None:
        if self._closed:
            return
        lane_heights = {
            "ruler": self.RULER_H,
            "wave": self.wave_h,
            "clips": self.clip_h,
            "amp": self.amp_h,
            "freq": self.freq_h,
        }
        for lane_name, h_val in lane_heights.items():
            hdr = self._lane_headers.get(lane_name)
            if hdr is not None:
                hdr.configure(height=int(h_val))

        total_h = self.total_canvas_h
        vis_h = max(1, int(self.canvas.winfo_height()))
        sr_h = max(total_h, vis_h)
        cw = self._canvas_width()
        hw = max(120, int(self.header_canvas.winfo_width()))

        self.header_inner.configure(height=sr_h)
        self.header_canvas.itemconfigure(self._header_win_id, width=hw, height=sr_h)
        self.header_canvas.configure(scrollregion=(0, 0, hw, sr_h))
        self.canvas.configure(scrollregion=(0, 0, cw, sr_h))

        if total_h <= vis_h:
            self.canvas.yview_moveto(0.0)
            self.header_canvas.yview_moveto(0.0)
            if hasattr(self, "v_scroll"):
                self.v_scroll.set(0.0, 1.0)
        else:
            first, last = self.canvas.yview()
            self.header_canvas.yview_moveto(float(first))
            if hasattr(self, "v_scroll"):
                self.v_scroll.set(float(first), float(last))

    def _on_canvas_yscroll(self, first: str, last: str) -> None:
        if hasattr(self, "v_scroll"):
            self.v_scroll.set(float(first), float(last))
        self.header_canvas.yview_moveto(float(first))

    def _on_v_scrollbar(self, *args) -> None:
        if self.total_canvas_h <= max(1, int(self.canvas.winfo_height())):
            self.canvas.yview_moveto(0.0)
            self.header_canvas.yview_moveto(0.0)
            return
        self.canvas.yview(*args)
        first, _ = self.canvas.yview()
        self.header_canvas.yview_moveto(float(first))

    def _scroll_vertical(self, units: int) -> None:
        if self.total_canvas_h <= max(1, int(self.canvas.winfo_height())):
            return
        self.canvas.yview_scroll(units, "units")
        first, _ = self.canvas.yview()
        self.header_canvas.yview_moveto(float(first))

    def _on_header_mouse_wheel(self, event) -> None:
        delta = 1 if event.delta > 0 else -1
        self._scroll_vertical(-delta * 2)

    def _on_header_linux_wheel(self, _event, direction: int) -> None:
        self._scroll_vertical(-direction * 2)

    def _on_canvas_configure(self, _event=None) -> None:
        self._sync_lane_heights()
        self._redraw_timeline()

    def _on_canvas_leave(self, _event=None) -> None:
        if self._drag_state is None and self._hovered_divider is not None:
            self._hovered_divider = None
            self._redraw_timeline()

    # ==========================================================================
    # COORDINATE MAPPING, SNAP & VIEWPORT MATH
    # ==========================================================================
    def _lane_bounds(self) -> dict[str, tuple[int, int]]:
        y0 = 0
        y1 = y0 + self.RULER_H
        y2 = y1 + self.wave_h
        y3 = y2 + self.clip_h
        y4 = y3 + self.amp_h
        y5 = y4 + self.freq_h
        return {
            "ruler": (y0, y1),
            "wave": (y1, y2),
            "clips": (y2, y3),
            "amp": (y3, y4),
            "freq": (y4, y5),
        }

    def _divider_positions(self) -> list[tuple[str, int]]:
        bounds = self._lane_bounds()
        return [
            ("wave", bounds["wave"][1]),
            ("clips", bounds["clips"][1]),
            ("amp", bounds["amp"][1]),
            ("freq", bounds["freq"][1]),
        ]

    def _hit_test_divider(self, cy: float) -> str | None:
        best_lane: str | None = None
        best_dist = float(self.DIVIDER_GRAB_PX) + 0.5
        for lane_name, y_pos in self._divider_positions():
            dist = abs(cy - y_pos)
            if dist <= best_dist:
                best_dist = dist
                best_lane = lane_name
        return best_lane

    def _lane_at_y(self, y: float) -> str:
        for name, (top, bot) in self._lane_bounds().items():
            if top <= y < bot:
                return name
        return "freq" if y >= self.total_canvas_h else "ruler"

    def _canvas_width(self) -> int:
        return max(200, int(self.canvas.winfo_width()))

    def _visible_duration(self) -> float:
        return self._canvas_width() / max(1.0, self.px_per_sec)

    def _clamp_view_start(self) -> None:
        max_start = max(0.0, self.duration_sec - self._visible_duration())
        self.view_start_sec = float(np.clip(self.view_start_sec, 0.0, max_start))

    def _sec_to_x(self, sec: float) -> float:
        return (sec - self.view_start_sec) * self.px_per_sec

    def _x_to_sec(self, x: float) -> float:
        return float(np.clip(self.view_start_sec + (x / max(1.0, self.px_per_sec)), 0.0, self.duration_sec))

    def _snap_step_sec(self) -> float:
        div = self.SNAP_DIVISIONS.get(self.snap_var.get(), 0)
        if div <= 0:
            return 0.0
        beat_sec = 60.0 / max(40.0, self.bpm_val)
        return beat_sec / float(div)

    def _snap_time(self, sec: float) -> float:
        step = self._snap_step_sec()
        if step <= 0.0:
            return float(np.clip(sec, 0.0, self.duration_sec))
        snapped = round(sec / step) * step
        return float(np.clip(snapped, 0.0, self.duration_sec))

    def _amp_to_y(self, val_0_to_1: float) -> float:
        top, bot = self._lane_bounds()["amp"]
        pad = 12.0
        return (bot - pad) - np.clip(val_0_to_1, 0.0, 1.0) * ((bot - top) - 2.0 * pad)

    def _y_to_amp(self, y: float) -> float:
        top, bot = self._lane_bounds()["amp"]
        pad = 12.0
        span = max(1.0, (bot - top) - 2.0 * pad)
        return float(np.clip(((bot - pad) - y) / span, 0.0, 1.0))

    def _freq_to_y(self, hz: float) -> float:
        top, bot = self._lane_bounds()["freq"]
        pad = 12.0
        lo, hi = HapticTimelineRenderer.MIN_FREQ_HZ, HapticTimelineRenderer.MAX_FREQ_HZ
        norm = (np.clip(hz, lo, hi) - lo) / (hi - lo)
        return (bot - pad) - norm * ((bot - top) - 2.0 * pad)

    def _y_to_freq(self, y: float) -> float:
        top, bot = self._lane_bounds()["freq"]
        pad = 12.0
        lo, hi = HapticTimelineRenderer.MIN_FREQ_HZ, HapticTimelineRenderer.MAX_FREQ_HZ
        span = max(1.0, (bot - top) - 2.0 * pad)
        norm = np.clip(((bot - pad) - y) / span, 0.0, 1.0)
        return float(lo + norm * (hi - lo))

    @staticmethod
    def _format_timecode(sec: float, total: float | None = None) -> str:
        def _fmt(s: float) -> str:
            s = max(0.0, s)
            mins = int(s // 60)
            rem = s - mins * 60
            return f"{mins:02d}:{rem:05.2f}"

        if total is None:
            return _fmt(sec)
        return f"{_fmt(sec)} / {_fmt(total)}"

    # ==========================================================================
    # ZOOM & SCROLLBAR CONTROL
    # ==========================================================================
    def _fit_timeline_to_view(self) -> None:
        w = self._canvas_width()
        self.px_per_sec = max(12.0, min(1400.0, (w - 16) / max(0.5, self.duration_sec)))
        self.view_start_sec = 0.0
        self._sync_lane_heights()
        self._redraw_timeline()

    def _zoom_by(self, factor: float, anchor_x: float | None = None) -> None:
        w = self._canvas_width()
        if anchor_x is None:
            anchor_x = w * 0.5
        anchor_sec = self._x_to_sec(anchor_x)

        min_pps = max(8.0, (w - 16) / max(0.5, self.duration_sec))
        self.px_per_sec = float(np.clip(self.px_per_sec * factor, min_pps, 2200.0))
        self.view_start_sec = anchor_sec - (anchor_x / self.px_per_sec)
        self._clamp_view_start()
        self._redraw_timeline()

    def _on_scrollbar(self, *args) -> None:
        if not args:
            return
        action = args[0]
        vis_dur = self._visible_duration()
        if action == "moveto":
            frac = float(args[1])
            self.view_start_sec = frac * self.duration_sec
        elif action == "scroll":
            amount = float(args[1])
            unit = args[2] if len(args) > 2 else "units"
            step = vis_dur * (0.5 if unit == "pages" else 0.1)
            self.view_start_sec += amount * step
        self._clamp_view_start()
        self._redraw_timeline()

    def _sync_scrollbar(self) -> None:
        vis_dur = self._visible_duration()
        if self.duration_sec <= 1e-4 or vis_dur >= self.duration_sec:
            self.h_scroll.set(0.0, 1.0)
        else:
            first = np.clip(self.view_start_sec / self.duration_sec, 0.0, 1.0)
            last = np.clip((self.view_start_sec + vis_dur) / self.duration_sec, first, 1.0)
            self.h_scroll.set(float(first), float(last))

    def _on_mouse_wheel(self, event) -> None:
        cy = float(self.canvas.canvasy(event.y))
        ctrl_held = bool(event.state & 0x0004)
        shift_held = bool(event.state & 0x0001)
        delta = 1 if event.delta > 0 else -1
        if ctrl_held or self._lane_at_y(cy) == "ruler":
            self._zoom_by(1.22 if delta > 0 else 0.82, anchor_x=float(event.x))
        elif shift_held and self.total_canvas_h > int(self.canvas.winfo_height()):
            self._scroll_vertical(-delta * 2)
        else:
            shift = -delta * self._visible_duration() * 0.14
            self.view_start_sec += shift
            self._clamp_view_start()
            self._redraw_timeline()

    def _on_linux_wheel(self, event, direction: int) -> None:
        cy = float(self.canvas.canvasy(event.y))
        ctrl_held = bool(event.state & 0x0004)
        shift_held = bool(event.state & 0x0001)
        if ctrl_held or self._lane_at_y(cy) == "ruler":
            self._zoom_by(1.22 if direction > 0 else 0.82, anchor_x=float(event.x))
        elif shift_held and self.total_canvas_h > int(self.canvas.winfo_height()):
            self._scroll_vertical(-direction * 2)
        else:
            shift = -direction * self._visible_duration() * 0.14
            self.view_start_sec += shift
            self._clamp_view_start()
            self._redraw_timeline()

    # ==========================================================================
    # CANVAS DRAWING ENGINE (VIEWPORT-VIRTUALIZED 60 FPS)
    # ==========================================================================
    def _redraw_timeline(self) -> None:
        if self._closed:
            return
        self._clamp_view_start()
        self._sync_scrollbar()

        c = self.canvas
        c.delete("all")

        w = self._canvas_width()
        total_h = self.total_canvas_h
        vis_h = max(1, int(c.winfo_height()))
        bounds = self._lane_bounds()

        bg_low = self._c("md-sys-color-surface-container-low")
        bg_mid = self._c("md-sys-color-surface-container")
        bg_high = self._c("md-sys-color-surface-container-high")
        outline_v = self._c("md-sys-color-outline-variant")
        outline = self._c("md-sys-color-outline")
        on_surf = self._c("md-sys-color-on-surface")
        on_var = self._c("md-sys-color-on-surface-variant")
        primary = self._c("md-sys-color-primary")
        on_pri = self._c("md-sys-color-on-primary")
        tert_bg = self._c("md-sys-color-tertiary-container")
        tert_fg = self._c("md-sys-color-on-tertiary-container")

        c.configure(bg=bg_low)

        # 1. Lane Backgrounds & Dividers
        lane_bgs = {
            "ruler": bg_high,
            "wave": bg_low,
            "clips": bg_mid,
            "amp": bg_low,
            "freq": bg_mid,
        }
        for name, (top, bot) in bounds.items():
            c.create_rectangle(0, top, w, bot, fill=lane_bgs[name], outline="")
            c.create_line(0, bot, w, bot, fill=outline_v, width=1)

        vis_start = self.view_start_sec
        vis_end = min(self.duration_sec, vis_start + (w / max(1.0, self.px_per_sec)))

        # 2. BPM Beat Grid Lines & Collision-Free Ruler Ticks
        beat_sec = 60.0 / max(40.0, self.bpm_val)
        sub_div = max(1, self.SNAP_DIVISIONS.get(self.snap_var.get(), 1))
        sub_sec = beat_sec / float(sub_div)
        sub_px = sub_sec * self.px_per_sec

        draw_sub = sub_div > 1 and sub_px >= 14.0
        step_sec = sub_sec if draw_sub else beat_sec
        while step_sec * self.px_per_sec < 18.0:
            step_sec *= 2.0

        bar_px = beat_sec * 4.0 * self.px_per_sec
        bar_stride = 1
        while bar_px * bar_stride < 68.0:
            bar_stride *= 2

        first_idx = max(0, int(math.floor(vis_start / step_sec)))
        last_idx = int(math.ceil(vis_end / step_sec)) + 1

        ruler_top, ruler_bot = bounds["ruler"]
        last_bar_label_x = -1e9
        last_time_label_x = -1e9

        for idx in range(first_idx, last_idx):
            t_sec = idx * step_sec
            if t_sec > self.duration_sec + 1e-6:
                break
            x = self._sec_to_x(t_sec)
            if x < -2 or x > w + 2:
                continue

            beat_num = t_sec / beat_sec
            beat_int = int(round(beat_num))
            is_beat = abs(beat_num - beat_int) < 1e-3
            is_bar = is_beat and (beat_int % 4 == 0)

            if is_bar:
                bar_zero_idx = beat_int // 4
                is_major_bar = (bar_zero_idx % bar_stride == 0)
                if is_major_bar:
                    c.create_line(x, ruler_top, x, total_h, fill=outline, width=1)
                    if x - last_bar_label_x >= 60.0:
                        c.create_text(
                            x + 4,
                            ruler_top + 10,
                            text=f"Bar {bar_zero_idx + 1}",
                            fill=on_surf,
                            font=("Segoe UI Variable Text", 9, "bold"),
                            anchor="w",
                        )
                        last_bar_label_x = x
                    if x - last_time_label_x >= 56.0:
                        c.create_text(
                            x + 4,
                            ruler_top + 23,
                            text=f"{t_sec:.2f}s",
                            fill=on_var,
                            font=("Consolas", 8),
                            anchor="w",
                        )
                        last_time_label_x = x
                elif bar_px >= 12.0:
                    c.create_line(x, ruler_bot, x, total_h, fill=outline_v, width=1)
                    c.create_line(x, ruler_bot - 6, x, ruler_bot, fill=on_var, width=1)
            elif is_beat:
                c.create_line(x, ruler_bot, x, total_h, fill=outline_v, width=1)
                c.create_line(x, ruler_bot - 8, x, ruler_bot, fill=on_var, width=1)
                if beat_sec * self.px_per_sec >= 58.0 and (x - last_time_label_x >= 54.0):
                    c.create_text(
                        x + 3,
                        ruler_top + 23,
                        text=f"{t_sec:.2f}s",
                        fill=on_var,
                        font=("Consolas", 8),
                        anchor="w",
                    )
                    last_time_label_x = x
            else:
                c.create_line(
                    x,
                    ruler_bot,
                    x,
                    total_h,
                    fill=outline_v,
                    width=1,
                    dash=(2, 4),
                )

        # 3. Audio Waveform Lane (+ Optional Stem Reference Overlay)
        self._draw_waveform_lane(c, w, bounds["wave"], vis_start, vis_end, primary, tert_fg, outline_v)

        # 4. Haptic Clips Lane
        self._draw_clips_lane(c, w, bounds["clips"], vis_start, vis_end, primary, on_surf, on_pri)

        # 5. Amplitude Automation Lane (0–100%)
        self._draw_automation_lane(
            canvas=c,
            w=w,
            lane_bounds=bounds["amp"],
            points=self.amp_points,
            y_fn=self._amp_to_y,
            line_color=primary,
            guide_labels=[(1.0, "100%"), (0.5, "50%"), (0.0, "0%")],
            outline_v=outline_v,
            label_color=on_var,
            bg_fill=bg_high,
        )

        # 6. Frequency Automation Lane (80–250 Hz with 12-TET Musical Notes)
        self._draw_automation_lane(
            canvas=c,
            w=w,
            lane_bounds=bounds["freq"],
            points=self.freq_points,
            y_fn=self._freq_to_y,
            line_color=tert_fg,
            guide_labels=[
                (250.0, format_freq_with_note(250.0)),
                (160.0, format_freq_with_note(160.0)),
                (80.0, format_freq_with_note(80.0)),
            ],
            outline_v=outline_v,
            label_color=on_var,
            bg_fill=tert_bg,
        )

        # 7. Resizable Lane Divider Grip Indicators & Active Hover Highlight
        active_div = (
            self._drag_state["lane"]
            if (self._drag_state is not None and self._drag_state.get("type") == "divider")
            else self._hovered_divider
        )
        mid_x = w * 0.5
        for lane_name, div_y in self._divider_positions():
            if lane_name == active_div:
                c.create_line(0, div_y, w, div_y, fill=primary, width=2.5)
                c.create_rectangle(
                    mid_x - 22,
                    div_y - 2,
                    mid_x + 22,
                    div_y + 2,
                    fill=primary,
                    outline="",
                )
            else:
                c.create_line(mid_x - 16, div_y, mid_x + 16, div_y, fill=outline, width=2)

        # 8. Playhead Vertical Line & Ruler Handle
        px = self._sec_to_x(self.playhead_sec)
        if -4 <= px <= w + 4:
            play_col = "#FF5252" if self.appearance_mode == "Dark" else "#D32F2F"
            c.create_line(px, 0, px, total_h, fill=play_col, width=2)
            c.create_polygon(
                px - 6, 0,
                px + 6, 0,
                px + 6, 10,
                px, 16,
                px - 6, 10,
                fill=play_col,
                outline="",
            )

        # 9. Live Drag / Hover Tooltip
        if self._hover_tooltip is not None:
            tx, ty, text = self._hover_tooltip
            pad_x = max(40, int(len(text) * 4.2) + 14)
            tx = max(pad_x + 4, min(w - pad_x - 4, tx))
            y_vis_top = float(c.canvasy(0))
            y_vis_bot = float(c.canvasy(vis_h))
            ty = max(y_vis_top + 18, min(y_vis_bot - 18, ty - 18))
            c.create_rectangle(
                tx - pad_x, ty - 11, tx + pad_x, ty + 11,
                fill=bg_high,
                outline=primary,
                width=1,
            )
            c.create_text(tx, ty, text=text, fill=on_surf, font=("Consolas", 9, "bold"))

        # Update timecode display
        self.time_badge.configure(text=self._format_timecode(self.playhead_sec, self.duration_sec))
        self.clip_count_badge.configure(text=f"{len(self.clips)} Haptic Clips")

    def _draw_waveform_lane(
        self,
        c: tk.Canvas,
        w: int,
        lane_bounds: tuple[int, int],
        vis_start: float,
        vis_end: float,
        wave_color: str,
        stem_color: str,
        outline_v: str,
    ) -> None:
        top, bot = lane_bounds
        mid_y = 0.5 * (top + bot)
        half_h = max(8.0, 0.5 * (bot - top) - 8.0)
        c.create_line(0, mid_y, w, mid_y, fill=outline_v, width=1)

        s0 = max(0, int(vis_start * self.sr))
        s1 = min(self.num_samples, int(math.ceil(vis_end * self.sr)))
        if s1 - s0 < 2:
            return

        x_end = int(min(w, math.ceil(self._sec_to_x(vis_end))))
        cols = max(1, x_end)
        seg = self.mono_audio[s0:s1]

        def _draw_series(arr: np.ndarray, color: str, scale: float) -> None:
            n_seg = len(arr)
            if n_seg < 2:
                return
            if n_seg >= cols * 2:
                step = n_seg // cols
                trimmed = arr[: cols * step].reshape(cols, step)
                mins = trimmed.min(axis=1)
                maxs = trimmed.max(axis=1)
                poly_top = []
                poly_bot = []
                for x in range(0, cols, 2):
                    poly_top.extend([x, mid_y - float(maxs[x]) * half_h * scale])
                    poly_bot.extend([x, mid_y - float(mins[x]) * half_h * scale])
                if len(poly_top) >= 4:
                    rev_bot = []
                    for i in range(len(poly_bot) - 2, -1, -2):
                        rev_bot.extend([poly_bot[i], poly_bot[i + 1]])
                    c.create_polygon(*poly_top, *rev_bot, fill=color, outline="")
            else:
                pts = []
                xs = np.linspace(0, cols, n_seg)
                for xi, val in zip(xs, arr):
                    pts.extend([float(xi), mid_y - float(val) * half_h * scale])
                if len(pts) >= 4:
                    c.create_line(*pts, fill=color, width=1.5)

        wave_soft = M3Animator.lerp_hex(self._c("md-sys-color-surface-container-low"), wave_color, 0.52)
        _draw_series(seg, wave_soft, 0.95)

        if self.show_stem_var.get() and self.stem_ref_mix is not None:
            stem_seg = self.stem_ref_mix[s0:s1]
            stem_soft = M3Animator.lerp_hex(self._c("md-sys-color-surface-container-low"), stem_color, 0.72)
            _draw_series(stem_seg, stem_soft, 0.75)

    def _draw_clips_lane(
        self,
        c: tk.Canvas,
        w: int,
        lane_bounds: tuple[int, int],
        vis_start: float,
        vis_end: float,
        primary: str,
        on_surf: str,
        on_pri: str,
    ) -> None:
        top, bot = lane_bounds
        lane_h = bot - top
        pad_y = min(14, max(5, int(lane_h * 0.12)))
        y_top = top + pad_y
        y_bot = bot - pad_y
        clip_h = max(12, y_bot - y_top)
        bg_mid = self._c("md-sys-color-surface-container")

        for clip in self.clips:
            c_start = clip["start"]
            c_end = c_start + clip["duration"]
            if c_end < vis_start or c_start > vis_end:
                continue

            x0 = max(-2.0, self._sec_to_x(c_start))
            x1 = min(float(w + 2), self._sec_to_x(c_end))
            if x1 - x0 < 3.0:
                x1 = x0 + 3.0

            shape = clip["shape"]
            base_col = M3Animator.resolve_mode_color(self.SHAPE_COLORS.get(shape, self.SHAPE_COLORS["Punch"]))
            fill_col = M3Animator.lerp_hex(bg_mid, base_col, 0.32)
            is_sel = clip["id"] == self.selected_clip_id
            border_col = primary if is_sel else base_col
            border_w = 2.5 if is_sel else 1.2

            # Main clip container rectangle
            c.create_rectangle(x0, y_top, x1, y_bot, fill=fill_col, outline=border_col, width=border_w)

            # Top accent header bar inside clip
            hdr_h = min(18, max(12, int(clip_h * 0.34)))
            c.create_rectangle(x0 + 1, y_top + 1, x1 - 1, y_top + hdr_h, fill=base_col, outline="")

            # Internal tactile shape envelope curve preview (shows real organic contour for Original!)
            inner_w = int(x1 - x0)
            if inner_w >= 8 and clip_h > hdr_h + 6:
                n_pts = max(8, min(64, inner_w // 2))
                env = HapticTimelineRenderer.build_clip_shape_envelope(
                    n_pts, 400, shape, clip.get("env_curve")
                ) * clip["amplitude"]
                pts = []
                env_top = y_top + hdr_h + 4
                env_bot = y_bot - 4
                env_span = max(4.0, env_bot - env_top)
                for i in range(n_pts):
                    px = x0 + 2 + (i / max(1, n_pts - 1)) * max(1.0, (x1 - x0) - 4)
                    py = env_bot - float(env[i]) * env_span
                    pts.extend([px, py])
                if len(pts) >= 4:
                    c.create_line(*pts, fill=base_col, width=2.0, smooth=(shape != "Original"))

            # Clip header label if wide enough
            if x1 - x0 >= 42:
                label_txt = f"{shape}"
                if x1 - x0 >= 156:
                    label_txt = (
                        f"{shape} • {int(round(clip['amplitude'] * 100))}% • "
                        f"{format_freq_with_note(clip['frequency'])}"
                    )
                elif x1 - x0 >= 112:
                    label_txt = f"{shape} • {int(round(clip['amplitude'] * 100))}% • {int(round(clip['frequency']))}Hz"
                txt_col = on_pri if self.appearance_mode == "Light" else "#101216"
                c.create_text(
                    x0 + 5,
                    y_top + hdr_h * 0.5,
                    text=label_txt,
                    fill=txt_col,
                    font=("Segoe UI Variable Text", 8, "bold"),
                    anchor="w",
                )

            # Resize handles on selected clip
            if is_sel and (x1 - x0) >= 14:
                c.create_rectangle(x0, y_top + clip_h * 0.3, x0 + 4, y_bot - clip_h * 0.3, fill=primary, outline="")
                c.create_rectangle(x1 - 4, y_top + clip_h * 0.3, x1, y_bot - clip_h * 0.3, fill=primary, outline="")

    def _draw_automation_lane(
        self,
        canvas: tk.Canvas,
        w: int,
        lane_bounds: tuple[int, int],
        points: list[list[float]],
        y_fn: Callable[[float], float],
        line_color: str,
        guide_labels: list[tuple[float, str]],
        outline_v: str,
        label_color: str,
        bg_fill: str,
    ) -> None:
        top, bot = lane_bounds

        # Horizontal value guide lines
        for val, lbl in guide_labels:
            gy = y_fn(val)
            canvas.create_line(0, gy, w, gy, fill=outline_v, width=1, dash=(3, 5))
            canvas.create_text(
                w - 6,
                gy - 1,
                text=lbl,
                fill=label_color,
                font=("Consolas", 8),
                anchor="se",
            )

        if not points:
            return

        sorted_pts = sorted(points, key=lambda p: p[0])
        line_coords = []
        for t_s, val in sorted_pts:
            line_coords.extend([self._sec_to_x(t_s), y_fn(val)])

        if len(line_coords) >= 4:
            # Soft shaded area beneath automation curve
            poly = [line_coords[0], bot - 2, *line_coords, line_coords[-2], bot - 2]
            tint = M3Animator.lerp_hex(bg_fill, line_color, 0.20)
            canvas.create_polygon(*poly, fill=tint, outline="")
            canvas.create_line(*line_coords, fill=line_color, width=2.4)

        # Breakpoint handles
        r = 4.5
        for t_s, val in sorted_pts:
            nx = self._sec_to_x(t_s)
            if -12 <= nx <= w + 12:
                ny = y_fn(val)
                canvas.create_oval(
                    nx - r, ny - r, nx + r, ny + r,
                    fill=line_color,
                    outline=self._c("md-sys-color-surface"),
                    width=1.5,
                )

    # ==========================================================================
    # MOUSE & DIRECT MANIPULATION HANDLERS
    # ==========================================================================
    def _hit_test_clip(self, x: float, y: float) -> tuple[dict | None, str]:
        """Returns (clip, zone) where zone is 'left' | 'right' | 'body' | ''."""
        top, bot = self._lane_bounds()["clips"]
        lane_h = bot - top
        pad_y = min(14, max(5, int(lane_h * 0.12)))
        margin = max(3, pad_y - 4)
        if not (top + margin <= y <= bot - margin):
            return None, ""

        for clip in reversed(self.clips):
            x0 = self._sec_to_x(clip["start"])
            x1 = self._sec_to_x(clip["start"] + clip["duration"])
            if x1 - x0 < 8:
                x1 = x0 + 8
            if x0 - 3 <= x <= x1 + 3:
                if abs(x - x0) <= self.EDGE_GRAB_PX and (x1 - x0) > 12:
                    return clip, "left"
                if abs(x - x1) <= self.EDGE_GRAB_PX and (x1 - x0) > 12:
                    return clip, "right"
                return clip, "body"
        return None, ""

    def _hit_test_auto_node(
        self,
        x: float,
        y: float,
        points: list[list[float]],
        y_fn: Callable[[float], float],
    ) -> int | None:
        best_idx = None
        best_dist = self.NODE_HIT_RADIUS_PX + 1.0
        for idx, (t_s, val) in enumerate(points):
            nx = self._sec_to_x(t_s)
            ny = y_fn(val)
            d = math.hypot(x - nx, y - ny)
            if d < best_dist:
                best_dist = d
                best_idx = idx
        return best_idx

    def _on_canvas_motion(self, event) -> None:
        if self._drag_state is not None:
            return
        cy = float(self.canvas.canvasy(event.y))

        div_lane = self._hit_test_divider(cy)
        if div_lane is not None:
            self.canvas.configure(cursor="sb_v_double_arrow")
            if self._hovered_divider != div_lane:
                self._hovered_divider = div_lane
                self._redraw_timeline()
            return

        if self._hovered_divider is not None:
            self._hovered_divider = None
            self._redraw_timeline()

        if cy > self.total_canvas_h:
            self.canvas.configure(cursor="arrow")
            return

        lane = self._lane_at_y(cy)
        if lane == "clips":
            _, zone = self._hit_test_clip(event.x, cy)
            if zone in ("left", "right"):
                self.canvas.configure(cursor="sb_h_double_arrow")
            elif zone == "body":
                self.canvas.configure(cursor="fleur")
            else:
                self.canvas.configure(cursor="crosshair")
        elif lane in ("amp", "freq"):
            pts = self.amp_points if lane == "amp" else self.freq_points
            y_fn = self._amp_to_y if lane == "amp" else self._freq_to_y
            idx = self._hit_test_auto_node(event.x, cy, pts, y_fn)
            self.canvas.configure(cursor="hand2" if idx is not None else "crosshair")
        else:
            self.canvas.configure(cursor="arrow")

    def _on_canvas_press(self, event) -> None:
        self.focus_set()
        cy = float(self.canvas.canvasy(event.y))
        self._hover_tooltip = None

        # Check draggable lane dividers first
        div_lane = self._hit_test_divider(cy)
        if div_lane is not None:
            orig_h = self._get_lane_height(div_lane)
            self._hovered_divider = div_lane
            self._drag_state = {
                "type": "divider",
                "lane": div_lane,
                "press_y_root": float(event.y_root),
                "orig_h": orig_h,
            }
            self.canvas.configure(cursor="sb_v_double_arrow")
            self._hover_tooltip = (float(event.x), cy, f"{div_lane.upper()} height: {orig_h} px")
            self._redraw_timeline()
            return

        if cy > self.total_canvas_h:
            return

        lane = self._lane_at_y(cy)

        if lane in ("ruler", "wave"):
            self._seek_playhead(self._x_to_sec(event.x))
            self._drag_state = {"type": "scrub"}
            return

        if lane == "clips":
            clip, zone = self._hit_test_clip(event.x, cy)
            if clip is not None:
                self.selected_clip_id = clip["id"]
                self._sync_inspector_from_selection()
                self._drag_state = {
                    "type": f"clip_{zone}",
                    "clip": clip,
                    "orig_start": clip["start"],
                    "orig_dur": clip["duration"],
                    "press_sec": self._x_to_sec(event.x),
                    "pre_drag_snapshot": self._capture_snapshot(),
                    "undo_pushed": False,
                }
                self._redraw_timeline()
            else:
                self._seek_playhead(self._x_to_sec(event.x))
            return

        if lane == "amp":
            idx = self._hit_test_auto_node(event.x, cy, self.amp_points, self._amp_to_y)
            added_new = False
            pre_snap = None
            if idx is None:
                self._push_undo()
                added_new = True
                t_new = self._snap_time(self._x_to_sec(event.x))
                v_new = self._y_to_amp(cy)
                self.amp_points.append([t_new, v_new])
                self.amp_points.sort(key=lambda p: p[0])
                idx = self._hit_test_auto_node(event.x, cy, self.amp_points, self._amp_to_y)
            else:
                pre_snap = self._capture_snapshot()
            if idx is not None:
                self._drag_state = {
                    "type": "amp_node",
                    "idx": idx,
                    "pre_drag_snapshot": pre_snap,
                    "undo_pushed": added_new,
                }
                pt = self.amp_points[idx]
                self._hover_tooltip = (float(event.x), cy, f"{pt[0]:.2f}s • {int(round(pt[1] * 100))}%")
                self._redraw_timeline()
            return

        if lane == "freq":
            idx = self._hit_test_auto_node(event.x, cy, self.freq_points, self._freq_to_y)
            added_new = False
            pre_snap = None
            if idx is None:
                self._push_undo()
                added_new = True
                t_new = self._snap_time(self._x_to_sec(event.x))
                v_new = self._y_to_freq(cy)
                self.freq_points.append([t_new, v_new])
                self.freq_points.sort(key=lambda p: p[0])
                idx = self._hit_test_auto_node(event.x, cy, self.freq_points, self._freq_to_y)
            else:
                pre_snap = self._capture_snapshot()
            if idx is not None:
                self._drag_state = {
                    "type": "freq_node",
                    "idx": idx,
                    "pre_drag_snapshot": pre_snap,
                    "undo_pushed": added_new,
                }
                pt = self.freq_points[idx]
                self._hover_tooltip = (float(event.x), cy, f"{pt[0]:.2f}s • {format_freq_with_note(pt[1])}")
                self._redraw_timeline()

    def _on_canvas_drag(self, event) -> None:
        st = self._drag_state
        if st is None:
            return
        kind = st["type"]
        cy = float(self.canvas.canvasy(event.y))

        if kind == "divider":
            div_lane = st["lane"]
            delta_y = float(event.y_root) - st["press_y_root"]
            new_h = int(round(np.clip(st["orig_h"] + delta_y, self.MIN_LANE_H, self.MAX_LANE_H)))
            if new_h != self._get_lane_height(div_lane):
                self._set_lane_height(div_lane, new_h)
                self._sync_lane_heights()
            div_y = self._lane_bounds()[div_lane][1]
            self._hover_tooltip = (float(event.x), float(div_y), f"{div_lane.upper()} height: {new_h} px")
            self._redraw_timeline()
            return

        if kind == "scrub":
            self._seek_playhead(self._x_to_sec(event.x))
            return

        if kind == "clip_body":
            clip = st["clip"]
            delta_s = self._x_to_sec(event.x) - st["press_sec"]
            new_start = self._snap_time(st["orig_start"] + delta_s)
            clamped_start = float(np.clip(new_start, 0.0, max(0.0, self.duration_sec - clip["duration"])))
            if abs(clamped_start - clip["start"]) > 1e-6:
                if not st.get("undo_pushed"):
                    self._push_undo(st.get("pre_drag_snapshot"))
                    st["undo_pushed"] = True
                clip["start"] = clamped_start
            self._hover_tooltip = (
                float(event.x),
                cy,
                f"{clip['shape']} @ {clip['start']:.2f}s ({clip['duration'] * 1000:.0f}ms)",
            )
            self._sync_inspector_from_selection()
            self._redraw_timeline()
            return

        if kind == "clip_right":
            clip = st["clip"]
            target_end = self._snap_time(self._x_to_sec(event.x))
            new_dur = float(max(0.02, min(self.duration_sec - clip["start"], target_end - clip["start"])))
            if abs(new_dur - clip["duration"]) > 1e-6:
                if not st.get("undo_pushed"):
                    self._push_undo(st.get("pre_drag_snapshot"))
                    st["undo_pushed"] = True
                clip["duration"] = new_dur
            self._hover_tooltip = (float(event.x), cy, f"Len: {clip['duration'] * 1000:.0f} ms")
            self._sync_inspector_from_selection()
            self._redraw_timeline()
            return

        if kind == "clip_left":
            clip = st["clip"]
            orig_end = st["orig_start"] + st["orig_dur"]
            target_start = self._snap_time(self._x_to_sec(event.x))
            new_start = float(np.clip(target_start, 0.0, max(0.0, orig_end - 0.02)))
            new_dur = float(max(0.02, orig_end - new_start))
            if abs(new_start - clip["start"]) > 1e-6 or abs(new_dur - clip["duration"]) > 1e-6:
                if not st.get("undo_pushed"):
                    self._push_undo(st.get("pre_drag_snapshot"))
                    st["undo_pushed"] = True
                clip["start"] = new_start
                clip["duration"] = new_dur
            self._hover_tooltip = (
                float(event.x),
                cy,
                f"Start: {clip['start']:.2f}s ({clip['duration'] * 1000:.0f}ms)",
            )
            self._sync_inspector_from_selection()
            self._redraw_timeline()
            return

        if kind == "amp_node":
            idx = st["idx"]
            if 0 <= idx < len(self.amp_points):
                new_v = self._y_to_amp(cy)
                if idx == 0:
                    new_t = 0.0
                elif idx == len(self.amp_points) - 1:
                    new_t = self.duration_sec
                else:
                    lo_t = self.amp_points[idx - 1][0] + 0.01
                    hi_t = self.amp_points[idx + 1][0] - 0.01
                    new_t = float(np.clip(self._snap_time(self._x_to_sec(event.x)), lo_t, max(lo_t, hi_t)))
                cur_t, cur_v = self.amp_points[idx]
                if abs(new_t - cur_t) > 1e-6 or abs(new_v - cur_v) > 1e-6:
                    if not st.get("undo_pushed"):
                        self._push_undo(st.get("pre_drag_snapshot"))
                        st["undo_pushed"] = True
                    self.amp_points[idx][0] = new_t
                    self.amp_points[idx][1] = new_v
                self._hover_tooltip = (float(event.x), cy, f"{new_t:.2f}s • {int(round(new_v * 100))}%")
                self._redraw_timeline()
            return

        if kind == "freq_node":
            idx = st["idx"]
            if 0 <= idx < len(self.freq_points):
                new_v = self._y_to_freq(cy)
                if idx == 0:
                    new_t = 0.0
                elif idx == len(self.freq_points) - 1:
                    new_t = self.duration_sec
                else:
                    lo_t = self.freq_points[idx - 1][0] + 0.01
                    hi_t = self.freq_points[idx + 1][0] - 0.01
                    new_t = float(np.clip(self._snap_time(self._x_to_sec(event.x)), lo_t, max(lo_t, hi_t)))
                cur_t, cur_v = self.freq_points[idx]
                if abs(new_t - cur_t) > 1e-6 or abs(new_v - cur_v) > 1e-6:
                    if not st.get("undo_pushed"):
                        self._push_undo(st.get("pre_drag_snapshot"))
                        st["undo_pushed"] = True
                    self.freq_points[idx][0] = new_t
                    self.freq_points[idx][1] = new_v
                self._hover_tooltip = (float(event.x), cy, f"{new_t:.2f}s • {format_freq_with_note(new_v)}")
                self._redraw_timeline()

    def _on_canvas_release(self, event) -> None:
        if self._drag_state:
            if self._drag_state["type"].startswith("clip_"):
                self.clips.sort(key=lambda c: c["start"])
            elif self._drag_state["type"] == "divider":
                self._sync_lane_heights()
        self._drag_state = None
        self._hover_tooltip = None
        cy = float(self.canvas.canvasy(event.y))
        self._hovered_divider = self._hit_test_divider(cy)
        self._redraw_timeline()

    def _on_canvas_double_click(self, event) -> None:
        cy = float(self.canvas.canvasy(event.y))
        div_lane = self._hit_test_divider(cy)
        if div_lane is not None:
            self._set_lane_height(div_lane, self._default_lane_height(div_lane))
            self._sync_lane_heights()
            self._redraw_timeline()
            self.status_lbl.configure(text=f"Reset {div_lane.upper()} lane height to default.")
            return

        if cy > self.total_canvas_h:
            return

        lane = self._lane_at_y(cy)
        if lane == "clips":
            clip, _ = self._hit_test_clip(event.x, cy)
            if clip is None:
                t_start = self._snap_time(self._x_to_sec(event.x))
                self._insert_clip(t_start)

    def _on_canvas_right_click(self, event) -> None:
        cy = float(self.canvas.canvasy(event.y))
        if cy > self.total_canvas_h:
            return
        lane = self._lane_at_y(cy)
        if lane == "clips":
            clip, _ = self._hit_test_clip(event.x, cy)
            if clip is not None:
                self._push_undo()
                self.clips = [c for c in self.clips if c["id"] != clip["id"]]
                if self.selected_clip_id == clip["id"]:
                    self.selected_clip_id = self.clips[0]["id"] if self.clips else None
                self._sync_inspector_from_selection()
                self._redraw_timeline()
                self.status_lbl.configure(text=f"Deleted {clip['shape']} clip.")
        elif lane == "amp":
            idx = self._hit_test_auto_node(event.x, cy, self.amp_points, self._amp_to_y)
            if idx is not None and 0 < idx < len(self.amp_points) - 1:
                self._push_undo()
                self.amp_points.pop(idx)
                self._redraw_timeline()
        elif lane == "freq":
            idx = self._hit_test_auto_node(event.x, cy, self.freq_points, self._freq_to_y)
            if idx is not None and 0 < idx < len(self.freq_points) - 1:
                self._push_undo()
                self.freq_points.pop(idx)
                self._redraw_timeline()

    # ==========================================================================
    # CLIP & AUTOMATION INSPECTOR ACTIONS
    # ==========================================================================
    def _insert_clip(self, start_sec: float) -> None:
        # Manually inserted clips use a synthetic shape (default Punch if brush was Original)
        new_shape = "Punch" if self.brush_shape == "Original" else self.brush_shape
        step = self._snap_step_sec()
        default_dur = step if step >= 0.04 else 0.12
        if new_shape == "Click":
            default_dur = min(default_dur, 0.045)
        elif new_shape == "Swell":
            default_dur = max(default_dur, 0.28)
        elif new_shape == "Rumble":
            default_dur = max(default_dur, 0.24)

        start_c = float(np.clip(start_sec, 0.0, max(0.0, self.duration_sec - 0.02)))
        dur_c = float(min(default_dur, max(0.02, self.duration_sec - start_c)))

        self._push_undo()
        new_clip = {
            "id": self._alloc_clip_id(),
            "start": start_c,
            "duration": dur_c,
            "shape": new_shape,
            "amplitude": float(np.clip(self.clip_amp_var.get() / 100.0, 0.02, 1.0)),
            "frequency": float(
                np.clip(
                    self.clip_freq_var.get(),
                    HapticTimelineRenderer.MIN_FREQ_HZ,
                    HapticTimelineRenderer.MAX_FREQ_HZ,
                )
            ),
            "env_curve": None,
            "orig_env_curve": None,
        }
        self.clips.append(new_clip)
        self.clips.sort(key=lambda c: c["start"])
        self.selected_clip_id = new_clip["id"]
        self._sync_inspector_from_selection()
        self._redraw_timeline()
        self.status_lbl.configure(text=f"Added {new_clip['shape']} clip at {start_c:.2f}s.")

    def _add_clip_at_playhead(self) -> None:
        self._insert_clip(self._snap_time(self.playhead_sec))

    def _delete_selected_clip(self) -> None:
        clip = self._get_selected_clip()
        if clip is None:
            return
        self._push_undo()
        self.clips = [c for c in self.clips if c["id"] != clip["id"]]
        self.selected_clip_id = self.clips[0]["id"] if self.clips else None
        self._sync_inspector_from_selection()
        self._redraw_timeline()
        self.status_lbl.configure(text=f"Removed {clip['shape']} clip.")

    def _copy_selected_clip(self) -> None:
        clip = self._get_selected_clip()
        if clip is None:
            self.status_lbl.configure(text="No clip selected to copy.")
            return
        self._clipboard_clip = _clone_clip(clip)
        self.status_lbl.configure(
            text=(
                f"Copied {clip['shape']} clip "
                f"({int(round(clip['amplitude'] * 100))}% • {format_freq_with_note(clip['frequency'])})."
            )
        )

    def _cut_selected_clip(self) -> None:
        clip = self._get_selected_clip()
        if clip is None:
            self.status_lbl.configure(text="No clip selected to cut.")
            return
        self._clipboard_clip = _clone_clip(clip)
        self._push_undo()
        self.clips = [c for c in self.clips if c["id"] != clip["id"]]
        self.selected_clip_id = self.clips[0]["id"] if self.clips else None
        self._sync_inspector_from_selection()
        self._redraw_timeline()
        self.status_lbl.configure(text=f"Cut {clip['shape']} clip to clipboard.")

    def _paste_clip(self) -> None:
        if self._clipboard_clip is None:
            self.status_lbl.configure(text="Clipboard is empty.")
            return
        src = _clone_clip(self._clipboard_clip)
        start_c = float(np.clip(self._snap_time(self.playhead_sec), 0.0, max(0.0, self.duration_sec - 0.02)))
        dur_c = float(np.clip(src["duration"], 0.02, max(0.02, self.duration_sec - start_c)))

        self._push_undo()
        pasted = {
            "id": self._alloc_clip_id(),
            "start": start_c,
            "duration": dur_c,
            "shape": src["shape"],
            "amplitude": float(np.clip(src["amplitude"], 0.02, 1.0)),
            "frequency": float(
                np.clip(
                    src["frequency"],
                    HapticTimelineRenderer.MIN_FREQ_HZ,
                    HapticTimelineRenderer.MAX_FREQ_HZ,
                )
            ),
            "env_curve": src.get("env_curve"),
            "orig_env_curve": src.get("orig_env_curve"),
        }
        self.clips.append(pasted)
        self.clips.sort(key=lambda c: c["start"])
        self.selected_clip_id = pasted["id"]
        self._sync_inspector_from_selection()
        self._redraw_timeline()
        self.status_lbl.configure(text=f"Pasted {pasted['shape']} clip at {start_c:.2f}s.")

    def _duplicate_selected_clip(self) -> None:
        clip = self._get_selected_clip()
        if clip is None:
            self.status_lbl.configure(text="No clip selected to duplicate.")
            return
        src = _clone_clip(clip)
        raw_start = src["start"] + src["duration"]
        start_c = float(np.clip(raw_start, 0.0, max(0.0, self.duration_sec - 0.02)))
        dur_c = float(np.clip(src["duration"], 0.02, max(0.02, self.duration_sec - start_c)))

        self._push_undo()
        dup = {
            "id": self._alloc_clip_id(),
            "start": start_c,
            "duration": dur_c,
            "shape": src["shape"],
            "amplitude": float(np.clip(src["amplitude"], 0.02, 1.0)),
            "frequency": float(
                np.clip(
                    src["frequency"],
                    HapticTimelineRenderer.MIN_FREQ_HZ,
                    HapticTimelineRenderer.MAX_FREQ_HZ,
                )
            ),
            "env_curve": src.get("env_curve"),
            "orig_env_curve": src.get("orig_env_curve"),
        }
        self.clips.append(dup)
        self.clips.sort(key=lambda c: c["start"])
        self.selected_clip_id = dup["id"]
        self._sync_inspector_from_selection()
        self._redraw_timeline()
        self.status_lbl.configure(text=f"Duplicated {dup['shape']} clip at {start_c:.2f}s.")

    def _nudge_selected_clip_time(self, direction: int) -> None:
        clip = self._get_selected_clip()
        if clip is None:
            return
        step = self._snap_step_sec()
        if step <= 0.0:
            step = 0.01
        new_start = float(np.clip(clip["start"] + (direction * step), 0.0, max(0.0, self.duration_sec - clip["duration"])))
        if abs(new_start - clip["start"]) <= 1e-6:
            return
        self._push_undo()
        clip["start"] = new_start
        self.clips.sort(key=lambda c: c["start"])
        self._sync_inspector_from_selection()
        self._redraw_timeline()
        self.status_lbl.configure(text=f"Nudged clip #{clip['id']} to {new_start:.2f}s.")

    def _nudge_selected_clip_freq(self, semitones: int) -> None:
        clip = self._get_selected_clip()
        if clip is None:
            return
        ratio = 2.0 ** (1.0 / 12.0)
        raw_freq = clip["frequency"] * ratio if semitones > 0 else clip["frequency"] / ratio
        new_freq = float(
            np.clip(
                raw_freq,
                HapticTimelineRenderer.MIN_FREQ_HZ,
                HapticTimelineRenderer.MAX_FREQ_HZ,
            )
        )
        if abs(new_freq - clip["frequency"]) <= 1e-6:
            return
        self._push_undo()
        clip["frequency"] = new_freq
        self._sync_inspector_from_selection()
        self._redraw_timeline()
        self.status_lbl.configure(
            text=f"Nudged clip #{clip['id']} frequency to {format_freq_with_note(new_freq)}."
        )

    def _sync_inspector_from_selection(self) -> None:
        clip = self._get_selected_clip()
        if clip is None:
            self.sel_info_lbl.configure(text=f"Clip Brush Shape (No Clip Selected • New = {self.brush_shape})")
            self.del_clip_btn.configure(state="disabled")
            self.clip_freq_badge.configure(text=format_freq_with_note(self.clip_freq_var.get()))
            return

        self.del_clip_btn.configure(state="normal")
        self.brush_shape = clip["shape"]
        self.clip_shape_var.set(clip["shape"])
        self.shape_group._previous_val = clip["shape"]
        self.shape_group.refresh_style(animate=False)

        amp_pct = max(2, round(clip["amplitude"] * 100.0))
        freq_hz = round(clip["frequency"])
        self.clip_amp_var.set(float(amp_pct))
        self.clip_freq_var.set(float(freq_hz))
        self.clip_amp_badge.configure(text=f"{int(amp_pct)}%")
        self.clip_freq_badge.configure(text=format_freq_with_note(freq_hz))
        self.sel_info_lbl.configure(
            text=f"Selected Clip #{clip['id']}  •  Start {clip['start']:.2f}s  •  Len {clip['duration'] * 1000:.0f} ms"
        )

    def _on_clip_shape_changed(self, shape: str) -> None:
        self.brush_shape = shape
        clip = self._get_selected_clip()
        if clip is not None:
            if clip["shape"] != shape:
                self._push_undo()
                clip["shape"] = shape
                if shape == "Original" and clip.get("orig_env_curve"):
                    clip["env_curve"] = list(clip["orig_env_curve"])
                self._redraw_timeline()
                self.status_lbl.configure(text=f"Shaped clip #{clip['id']} to {shape}.")
        else:
            self._sync_inspector_from_selection()

    def _on_clip_amp_slider(self, val: float) -> None:
        pct = int(round(val))
        self.clip_amp_badge.configure(text=f"{pct}%")
        clip = self._get_selected_clip()
        if clip is not None:
            new_amp = float(np.clip(pct / 100.0, 0.02, 1.0))
            if abs(new_amp - clip["amplitude"]) > 1e-6:
                if not self._amp_slider_dragging:
                    self._push_undo()
                    self._amp_slider_dragging = True
                clip["amplitude"] = new_amp
                self._redraw_timeline()

    def _on_clip_freq_slider(self, val: float) -> None:
        hz = int(round(val))
        self.clip_freq_badge.configure(text=format_freq_with_note(hz))
        clip = self._get_selected_clip()
        if clip is not None:
            new_freq = float(
                np.clip(hz, HapticTimelineRenderer.MIN_FREQ_HZ, HapticTimelineRenderer.MAX_FREQ_HZ)
            )
            if abs(new_freq - clip["frequency"]) > 1e-6:
                if not self._freq_slider_dragging:
                    self._push_undo()
                    self._freq_slider_dragging = True
                clip["frequency"] = new_freq
                self._redraw_timeline()

    def _reset_amp_lane(self) -> None:
        self._push_undo()
        self.amp_points = [[0.0, 1.0], [self.duration_sec, 1.0]]
        self._redraw_timeline()
        self.status_lbl.configure(text="Reset Amplitude automation lane to flat 100%.")

    def _reset_freq_lane(self) -> None:
        self._push_undo()
        self.freq_points = [
            [0.0, HapticTimelineRenderer.BASE_FREQ_HZ],
            [self.duration_sec, HapticTimelineRenderer.BASE_FREQ_HZ],
        ]
        self._redraw_timeline()
        self.status_lbl.configure(
            text=f"Reset LRA Frequency automation lane to flat {format_freq_with_note(HapticTimelineRenderer.BASE_FREQ_HZ)}."
        )

    # ==========================================================================
    # BPM & KEYBOARD SHORTCUTS
    # ==========================================================================
    def _nudge_bpm(self, delta: float) -> None:
        self.bpm_val = float(np.clip(self.bpm_val + delta, 40.0, 240.0))
        self.bpm_var.set(f"{self.bpm_val:.1f}")
        self._redraw_timeline()

    def _on_bpm_return(self, _event=None) -> None:
        self._commit_bpm_entry()
        self.focus_set()

    def _commit_bpm_entry(self) -> None:
        try:
            parsed = float(self.bpm_var.get().strip())
            self.bpm_val = float(np.clip(parsed, 40.0, 240.0))
        except ValueError:
            pass
        self.bpm_var.set(f"{self.bpm_val:.1f}")
        self._redraw_timeline()

    def _bind_shortcuts(self) -> None:
        # Transport & Deletion
        self.bind("<space>", self._on_space_key)
        self.bind("<Delete>", self._on_delete_key)
        self.bind("<BackSpace>", self._on_delete_key)
        self.bind("<Home>", self._on_home_key)

        # Fine-Nudge (Arrows)
        self.bind("<Left>", self._on_left_key)
        self.bind("<Right>", self._on_right_key)
        self.bind("<Up>", self._on_up_key)
        self.bind("<Down>", self._on_down_key)

        # Undo / Redo (Windows & Linux)
        self.bind("<Control-z>", self._on_undo_key)
        self.bind("<Control-y>", self._on_redo_key)
        self.bind("<Control-Y>", self._on_redo_key)
        self.bind("<Control-Shift-Z>", self._on_redo_key)
        self.bind("<Control-Shift-z>", self._on_redo_key)

        # Clipboard, Quick Edit & Export (Windows & Linux)
        self.bind("<Control-c>", self._on_copy_key)
        self.bind("<Control-C>", self._on_copy_key)
        self.bind("<Control-x>", self._on_cut_key)
        self.bind("<Control-X>", self._on_cut_key)
        self.bind("<Control-v>", self._on_paste_key)
        self.bind("<Control-V>", self._on_paste_key)
        self.bind("<Control-d>", self._on_duplicate_key)
        self.bind("<Control-D>", self._on_duplicate_key)
        self.bind("<Control-s>", self._on_save_key)
        self.bind("<Control-S>", self._on_save_key)

        # macOS Command equivalents
        if sys.platform == "darwin":
            self.bind("<Command-z>", self._on_undo_key)
            self.bind("<Command-y>", self._on_redo_key)
            self.bind("<Command-Y>", self._on_redo_key)
            self.bind("<Command-Shift-Z>", self._on_redo_key)
            self.bind("<Command-Shift-z>", self._on_redo_key)
            self.bind("<Command-c>", self._on_copy_key)
            self.bind("<Command-C>", self._on_copy_key)
            self.bind("<Command-x>", self._on_cut_key)
            self.bind("<Command-X>", self._on_cut_key)
            self.bind("<Command-v>", self._on_paste_key)
            self.bind("<Command-V>", self._on_paste_key)
            self.bind("<Command-d>", self._on_duplicate_key)
            self.bind("<Command-D>", self._on_duplicate_key)
            self.bind("<Command-s>", self._on_save_key)
            self.bind("<Command-S>", self._on_save_key)

    def _is_text_focused(self) -> bool:
        focused = self.focus_get()
        return focused is not None and focused.__class__.__name__.lower() == "entry"

    def _on_space_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._toggle_playback()
            return "break"
        return None

    def _on_delete_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._delete_selected_clip()
            return "break"
        return None

    def _on_home_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self.view_start_sec = 0.0
            self._seek_playhead(0.0)
            self.status_lbl.configure(text="Playhead reset to 00:00.00.")
            return "break"
        return None

    def _on_left_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._nudge_selected_clip_time(-1)
            return "break"
        return None

    def _on_right_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._nudge_selected_clip_time(1)
            return "break"
        return None

    def _on_up_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._nudge_selected_clip_freq(1)
            return "break"
        return None

    def _on_down_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._nudge_selected_clip_freq(-1)
            return "break"
        return None

    def _on_undo_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._undo()
            return "break"
        return None

    def _on_redo_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._redo()
            return "break"
        return None

    def _on_copy_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._copy_selected_clip()
            return "break"
        return None

    def _on_cut_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._cut_selected_clip()
            return "break"
        return None

    def _on_paste_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._paste_clip()
            return "break"
        return None

    def _on_duplicate_key(self, _event) -> str | None:
        if not self._is_text_focused():
            self._duplicate_selected_clip()
            return "break"
        return None

    def _on_save_key(self, _event) -> str:
        if self._is_text_focused():
            self._commit_bpm_entry()
        self._start_export()
        return "break"

    # ==========================================================================
    # TRANSPORT PLAYBACK (AUDIO + LOW-PASS FILTERED HAPTIC PREVIEW)
    # ==========================================================================
    def _seek_playhead(self, sec: float) -> None:
        was_playing = self._player.is_playing
        if was_playing:
            self._pause_playback()
        self.playhead_sec = float(np.clip(sec, 0.0, self.duration_sec))
        self._redraw_timeline()
        if was_playing:
            self._start_playback()

    def _on_preview_mode_changed(self, _mode: str) -> None:
        if self._player.is_playing:
            self._pause_playback()
            self._start_playback()

    def _toggle_playback(self) -> None:
        if self._player.is_playing:
            self._pause_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        if self.playhead_sec >= self.duration_sec - 0.05:
            self.playhead_sec = 0.0

        start_sample = max(0, min(self.num_samples - 1, int(round(self.playhead_sec * self.sr))))
        haptic_full = HapticTimelineRenderer.render_timeline(
            num_samples=self.num_samples,
            sr=self.sr,
            clips=self.clips,
            amp_points=self.amp_points,
            freq_points=self.freq_points,
        )
        mode = self.preview_mode_var.get()
        preview_mix = HapticTimelineRenderer.build_lpf_preview(
            mono_audio=self.mono_audio[start_sample:],
            haptic_wave=haptic_full[start_sample:],
            sr=self.sr,
            mode=mode,
        )

        started = self._player.play(preview_mix, self.sr, self.playhead_sec)
        if not started:
            self.status_lbl.configure(text="Audio preview backend unavailable on this OS.")
            return

        self.play_btn.configure(text="⏸  Pause")
        self.status_lbl.configure(text=f"Playing preview ({mode}) from {self.playhead_sec:.2f}s...")
        self._schedule_playhead_tick()

    def _pause_playback(self) -> None:
        if self._player.is_playing:
            self.playhead_sec = float(np.clip(self._player.current_position(), 0.0, self.duration_sec))
        self._player.stop()
        if self._play_timer_id is not None:
            try:
                self.after_cancel(self._play_timer_id)
            except Exception:
                pass
            self._play_timer_id = None
        self.play_btn.configure(text="▶  Play")
        self._redraw_timeline()

    def _stop_playback(self) -> None:
        self._pause_playback()
        self.playhead_sec = 0.0
        self.view_start_sec = 0.0
        self._redraw_timeline()
        self.status_lbl.configure(text="Playback stopped.")

    def _schedule_playhead_tick(self) -> None:
        if self._closed or not self._player.is_playing:
            return
        cur = self._player.current_position()
        if cur >= self.duration_sec:
            self._pause_playback()
            self.playhead_sec = self.duration_sec
            self._redraw_timeline()
            self.status_lbl.configure(text="Preview playback finished.")
            return

        self.playhead_sec = cur
        # Smooth viewport page-follow during playback
        vis_end = self.view_start_sec + self._visible_duration()
        if self.playhead_sec > vis_end - (self._visible_duration() * 0.08):
            self.view_start_sec = self.playhead_sec - (self._visible_duration() * 0.15)
            self._clamp_view_start()

        self._redraw_timeline()
        self._play_timer_id = self.after(33, self._schedule_playhead_tick)

    # ==========================================================================
    # EXPORT EDITED TIMELINE TO ANDROID_HAPTIC=1 OGG VORBIS
    # ==========================================================================
    def _default_export_path(self) -> str:
        if self.output_path:
            return self.output_path
        downloads = Path.home() / "Downloads"
        downloads.mkdir(parents=True, exist_ok=True)
        safe_stem = Path(self.source_name).stem or "sequencer_track"
        return str(downloads / f"{safe_stem}_android_haptic.ogg")

    def _start_export(self) -> None:
        if self._is_exporting:
            return
        self._pause_playback()

        suggested = self._default_export_path()
        chosen = filedialog.asksaveasfilename(
            parent=self,
            title="Export Edited Haptic Ringtone (.OGG)",
            initialdir=os.path.dirname(suggested),
            initialfile=os.path.basename(suggested),
            defaultextension=".ogg",
            filetypes=[("Android Haptic OGG Vorbis", "*.ogg"), ("All Files", "*.*")],
        )
        if not chosen:
            return

        self.output_path = chosen
        self._is_exporting = True
        self.export_btn.configure(state="disabled", text="Rendering .OGG...")
        self.status_lbl.configure(text="Rendering edited clips & automation lanes to ANDROID_HAPTIC=1 OGG...")

        clips_snapshot = [_clone_clip(c) for c in self.clips]
        amp_snapshot = [list(p) for p in self.amp_points]
        freq_snapshot = [list(p) for p in self.freq_points]

        def _worker() -> None:
            try:
                haptic_wave = HapticTimelineRenderer.render_timeline(
                    num_samples=self.num_samples,
                    sr=self.sr,
                    clips=clips_snapshot,
                    amp_points=amp_snapshot,
                    freq_points=freq_snapshot,
                )
                HapticTimelineRenderer.export_haptic_ogg(
                    mono_audio=self.mono_audio,
                    haptic_wave=haptic_wave,
                    sr=self.sr,
                    output_path=chosen,
                )
                if not self._closed:
                    self.after(0, self._on_export_success, chosen, len(clips_snapshot))
            except Exception as exc:
                if not self._closed:
                    self.after(0, self._on_export_error, str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_export_success(self, out_path: str, clip_count: int) -> None:
        self._is_exporting = False
        self.export_btn.configure(state="normal", text="✦  Export Haptic .OGG")
        self.status_lbl.configure(text=f"Exported {os.path.basename(out_path)} ({clip_count} clips • ANDROID_HAPTIC=1)")
        if self.on_export_complete:
            try:
                self.on_export_complete(out_path)
            except Exception:
                pass
        messagebox.showinfo(
            "Haptic Export Complete",
            f"Edited Haptic Ringtone saved successfully!\n\n"
            f"File: {out_path}\n"
            f"Timeline Clips: {clip_count}\n"
            f"Format: 2-Channel [Mono Audio + Haptic] {self.sr // 1000} kHz OGG Vorbis\n"
            f"Metadata: ANDROID_HAPTIC=1",
            parent=self,
        )

    def _on_export_error(self, err_msg: str) -> None:
        self._is_exporting = False
        self.export_btn.configure(state="normal", text="✦  Export Haptic .OGG")
        self.status_lbl.configure(text="Export failed.")
        messagebox.showerror("Export Error", f"Failed to export Haptic OGG:\n\n{err_msg}", parent=self)

    # ==========================================================================
    # CLEANUP
    # ==========================================================================
    def _on_close(self) -> None:
        self._closed = True
        self._player.stop()
        if self._play_timer_id is not None:
            try:
                self.after_cancel(self._play_timer_id)
            except Exception:
                pass
            self._play_timer_id = None
        self.destroy()
