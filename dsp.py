# ==============================================================================
# RINGTONE HAPTIC GENERATOR FOR ANDROID v1.0.0 — dsp.py
# Hardware-agnostic htdemucs stem separation (NVIDIA CUDA, AMD ROCm, Intel XPU,
# Apple MPS, CPU), 3-stream HPSS sustain & swell DSP synthesis, Pizzicato/Tail
# shaping, expressive musical log-pitch LRA carrier + transient pitch-drop,
# Organic Envelope + Pitch-Slide Sequencer transcription, and OGG export.
# ==============================================================================

import os
import sys
import math
import subprocess
from typing import Callable

import numpy as np
import scipy.signal
import scipy.ndimage
import librosa
import soundfile as sf
import torch
from demucs.pretrained import get_model
from demucs.apply import apply_model
from mutagen.oggvorbis import OggVorbis


class HapticAudioProcessor:
    TARGET_SR = 48000
    WRITE_CHUNK_FRAMES = 32768
    _cached_htdemucs_model = None

    SENSITIVITY_PRESETS = {
        "Minimal": {
            "hit_gate": 0.30,
            "sustain_gate": 0.26,
            "hit_weight": 0.80,
            "sustain_weight": 0.35,
            "swell_weight": 0.25,
            "description": "High threshold • Focuses on primary beats and strong held notes.",
        },
        "Balanced": {
            "hit_gate": 0.19,
            "sustain_gate": 0.14,
            "hit_weight": 0.72,
            "sustain_weight": 0.68,
            "swell_weight": 0.55,
            "description": "Balanced threshold • Tracks crisp hits AND holds vibrations for the full length of sustained notes.",
        },
        "Detailed": {
            "hit_gate": 0.08,
            "sustain_gate": 0.06,
            "hit_weight": 0.65,
            "sustain_weight": 0.90,
            "swell_weight": 0.88,
            "description": "High nuance • Captures subtle swells, crescendos, vibrato, ghost notes, and long harmonic sustain.",
        },
    }

    VELOCITY_PRESETS = {
        "Weak": {
            "sharpness": 2.00,
            "drive": 1.0,
            "ceiling": 0.45,
            "description": "Subtle, light tactile response (45% LRA actuator ceiling).",
        },
        "Default": {
            "sharpness": 1.60,
            "drive": 1.35,
            "ceiling": 0.80,
            "description": "Standard crisp Android ringtone vibration force (80% LRA actuator ceiling).",
        },
        "Amplified": {
            "sharpness": 1.25,
            "drive": 2.20,
            "ceiling": 0.95,
            "description": "Heavy saturation & maximum physical LRA punch (95% LRA actuator ceiling).",
        },
    }

    COMPRESSOR_PRESETS = {
        "Off": {
            "levels": None,
            "description": "Uncompressed continuous dynamics • Natural analog-style amplitude & swell curves.",
        },
        "Dynamic": {
            "levels": (0.25, 0.50, 0.75, 1.00),
            "description": "Stepped compression • Quantizes hits & sustained plateaus to 25%, 50%, 75%, or 100% of ceiling.",
        },
        "Narrow": {
            "levels": (0.50, 1.00),
            "description": "Dual-stage compression • Locks vibrations to 50% (sustain/swells) and 100% (main accents) of ceiling.",
        },
        "Tight": {
            "levels": (1.00,),
            "description": "Brickwall compression • Active hits and held notes fire at 100% of ceiling.",
        },
    }

    TAIL_MODES = {
        "Off": "Proper Pizzicato (0 ms tail) • Crisp, dry plucks and exact note cutoffs with zero artificial ring-out.",
        "On": "Resonant Tail Active • Adds an adjustable millisecond decay tail to every hit.",
    }

    LRA_DYNAMIC_PRESETS = {
        "Off": {
            "mode": "off",
            "dynamic": False,
            "min_hz": 160.0,
            "max_hz": 160.0,
            "wideband_comp": False,
            "badge": "160 Hz Locked",
            "description": "Strictly locked to 160 Hz • Pure single-frequency LRA resonance.",
        },
        "On": {
            "mode": "on",
            "dynamic": True,
            "min_hz": 140.0,
            "max_hz": 180.0,
            "wideband_comp": False,
            "badge": "140–180 Hz Dynamic",
            "description": "Dynamic 140–180 Hz range • Modulates LRA frequency around the 160 Hz resonance peak.",
        },
        "Max": {
            "mode": "max",
            "dynamic": True,
            "min_hz": 80.0,
            "max_hz": 250.0,
            "wideband_comp": True,
            "badge": "80–250 Hz Wideband",
            "description": "Wideband 80–250 Hz range • Full tactile spectrum with automatic off-resonance amplitude compensation.",
        },
    }

    STEM_MAP = {
        "Drums": "drums",
        "Bass": "bass",
        "Lead": "other",
        "Vocals": "vocals",
    }

    VALID_CLIP_SHAPES = ("Original", "Click", "Punch", "Swell", "Rumble")

    # ==========================================================================
    # PLATFORM-AGNOSTIC HARDWARE COMPUTE DETECTION & MEMORY CLEANUP
    # ==========================================================================
    @staticmethod
    def get_compute_device() -> tuple[str, str]:
        py_tag = f"Py {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

        if torch.cuda.is_available():
            hip_ver = getattr(torch.version, "hip", None)
            try:
                device_name = torch.cuda.get_device_name(0)
            except Exception:
                device_name = "GPU"
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                vram_str = f" ({vram_gb:.1f} GB)"
            except Exception:
                vram_str = ""

            if hip_ver:
                return "cuda", f"{py_tag} • AMD ROCm {hip_ver} • {device_name}{vram_str}"

            cuda_ver = getattr(torch.version, "cuda", None) or "12.x"
            return "cuda", f"{py_tag} • NVIDIA CUDA {cuda_ver} • {device_name}{vram_str}"

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            try:
                device_name = torch.xpu.get_device_name(0)
            except Exception:
                device_name = "Intel XPU"
            try:
                props = torch.xpu.get_device_properties(0)
                vram_gb = getattr(props, "total_memory", 0) / (1024 ** 3)
                vram_str = f" ({vram_gb:.1f} GB)" if vram_gb > 0.1 else ""
            except Exception:
                vram_str = ""
            return "xpu", f"{py_tag} • Intel XPU • {device_name}{vram_str}"

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", f"{py_tag} • Apple Silicon MPS (Metal)"

        return "cpu", f"{py_tag} • CPU Mode (No GPU Accelerator Detected)"

    @staticmethod
    def _clear_device_cache(device: str) -> None:
        try:
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                if hasattr(torch.xpu, "empty_cache"):
                    torch.xpu.empty_cache()
            elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass

    # ==========================================================================
    # AUDIO DECODING, RESAMPLING & IN-MEMORY HTDEMUCS SEPARATION
    # ==========================================================================
    @classmethod
    def _decode_audio_stereo_native(cls, file_path: str) -> tuple[np.ndarray, int]:
        try:
            data, sr = sf.read(file_path, dtype="float32", always_2d=True)
            if data.shape[1] == 1:
                stereo = np.vstack([data[:, 0], data[:, 0]])
            else:
                stereo = np.vstack([data[:, 0], data[:, 1]])
            return np.ascontiguousarray(stereo, dtype=np.float32), int(sr)
        except Exception:
            cmd = [
                "ffmpeg", "-v", "error", "-i", file_path,
                "-f", "f32le", "-acodec", "pcm_f32le",
                "-ac", "2", "-ar", str(cls.TARGET_SR), "-",
            ]
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
            if proc.returncode != 0:
                raise RuntimeError(f"Audio decode failed:\n{proc.stderr.decode('utf-8', errors='replace')}")
            raw = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            frames = len(raw) // 2
            raw = raw[: frames * 2].reshape(frames, 2)
            stereo = np.vstack([raw[:, 0], raw[:, 1]]).astype(np.float32)
            return np.ascontiguousarray(stereo, dtype=np.float32), cls.TARGET_SR

    @staticmethod
    def _resample_stereo(stereo: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr:
            return stereo
        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        ch0 = scipy.signal.resample_poly(stereo[0], up, down)
        ch1 = scipy.signal.resample_poly(stereo[1], up, down)
        return np.vstack([ch0, ch1]).astype(np.float32)

    @classmethod
    def _separate_stems_in_memory(
        cls,
        stereo_native: np.ndarray,
        native_sr: int,
        device: str,
        demucs_stems: list[str],
        target_sr: int,
        num_target_samples: int,
    ) -> np.ndarray:
        if cls._cached_htdemucs_model is None:
            model = get_model("htdemucs")
            model.eval()
            cls._cached_htdemucs_model = model
        else:
            model = cls._cached_htdemucs_model

        model_sr = int(getattr(model, "samplerate", 44100))
        wav_stereo = cls._resample_stereo(stereo_native, orig_sr=native_sr, target_sr=model_sr)

        active_device = device

        def _run_on_device(dev: str):
            model.to(dev)
            w_t = torch.from_numpy(wav_stereo).to(dev)
            ref = w_t.mean(0)
            mean, std = ref.mean(), ref.std() + 1e-8
            w_n = (w_t - mean) / std
            with torch.no_grad():
                out = apply_model(
                    model,
                    w_n[None],
                    device=dev,
                    split=True,
                    segment=7.0,
                    overlap=0.25,
                    progress=False,
                )[0]
                out = out * std + mean
            return out, w_t, w_n

        try:
            sources, wav_tensor, wav_norm = _run_on_device(active_device)
        except (RuntimeError, NotImplementedError):
            if active_device == "cpu":
                raise
            cls._clear_device_cache(active_device)
            active_device = "cpu"
            sources, wav_tensor, wav_norm = _run_on_device("cpu")

        source_names = list(model.sources)
        y_ref_mix = np.zeros(num_target_samples, dtype=np.float32)
        g = math.gcd(model_sr, target_sr)
        up, down = target_sr // g, model_sr // g

        for stem_name in demucs_stems:
            if stem_name not in source_names:
                continue
            s_idx = source_names.index(stem_name)
            stem_mono_44k = sources[s_idx].mean(0).detach().cpu().numpy().astype(np.float32)
            stem_mono_48k = (
                scipy.signal.resample_poly(stem_mono_44k, up, down).astype(np.float32)
                if model_sr != target_sr
                else stem_mono_44k
            )

            if len(stem_mono_48k) < num_target_samples:
                stem_mono_48k = np.pad(stem_mono_48k, (0, num_target_samples - len(stem_mono_48k)))
            else:
                stem_mono_48k = stem_mono_48k[:num_target_samples]

            stem_peak = float(np.max(np.abs(stem_mono_48k))) if len(stem_mono_48k) > 0 else 0.0
            if stem_peak > 1e-4:
                stem_mono_48k = stem_mono_48k / stem_peak
            y_ref_mix += stem_mono_48k

        del sources, wav_tensor, wav_norm
        cls._clear_device_cache(active_device)

        mix_peak = float(np.max(np.abs(y_ref_mix))) if len(y_ref_mix) > 0 else 0.0
        if mix_peak > 1e-4:
            y_ref_mix = y_ref_mix / mix_peak

        return y_ref_mix

    @classmethod
    def _decode_and_separate(
        cls,
        input_path: str,
        selected_stems: list[str],
        status_callback: Callable[[str], None],
    ) -> tuple[np.ndarray, np.ndarray, str]:
        if not selected_stems:
            raise ValueError("At least one stem must be selected as a haptic reference.")

        device, device_desc = cls.get_compute_device()

        status_callback("Step 1/5 • Decoding source audio (single-pass) & resampling to 48kHz Mono...")
        stereo_native, native_sr = cls._decode_audio_stereo_native(input_path)
        stereo_48k = cls._resample_stereo(stereo_native, orig_sr=native_sr, target_sr=cls.TARGET_SR)
        y_orig_mono = np.mean(stereo_48k, axis=0, dtype=np.float32)
        num_samples = len(y_orig_mono)

        stem_label_str = ", ".join(selected_stems)
        backend_tag = "ROCm" if (device == "cuda" and getattr(torch.version, "hip", None)) else device.upper()
        status_callback(
            f"Step 2/5 • Separating [{stem_label_str}] in-memory via htdemucs on {backend_tag}..."
        )
        demucs_stems = [cls.STEM_MAP[s] for s in selected_stems if s in cls.STEM_MAP]
        y_ref_mix = cls._separate_stems_in_memory(
            stereo_native=stereo_native,
            native_sr=native_sr,
            device=device,
            demucs_stems=demucs_stems,
            target_sr=cls.TARGET_SR,
            num_target_samples=num_samples,
        )

        del stereo_native, stereo_48k
        return y_orig_mono, y_ref_mix, device_desc

    # ==========================================================================
    # 3-STREAM HPSS HAPTIC SYNTHESIS & EXPRESSIVE LOG-PITCH LRA CARRIER
    # ==========================================================================
    @staticmethod
    def _apply_velocity_compressor(env: np.ndarray, mode: str) -> np.ndarray:
        if mode == "Off":
            return env
        active_floor = 0.05
        if mode == "Dynamic":
            return np.where(
                env <= active_floor, 0.0,
                np.where(
                    env <= 0.32, 0.25,
                    np.where(
                        env <= 0.58, 0.50,
                        np.where(env <= 0.82, 0.75, 1.00),
                    ),
                ),
            )
        if mode == "Narrow":
            return np.where(env <= active_floor, 0.0, np.where(env <= 0.55, 0.50, 1.00))
        if mode == "Tight":
            return np.where(env > active_floor, 1.00, 0.0)
        return env

    @staticmethod
    def _apply_tail_release(
        frame_env: np.ndarray,
        frame_rate: float,
        tail_enabled: bool,
        tail_ms: float,
    ) -> np.ndarray:
        if not tail_enabled or tail_ms <= 1.0:
            return frame_env

        release_samples = (tail_ms / 1000.0) * frame_rate
        alpha = float(np.exp(-1.0 / max(1.0, release_samples)))

        out = np.empty_like(frame_env)
        state = 0.0
        for i, val in enumerate(frame_env):
            if val >= state:
                state = val
            else:
                state = val + alpha * (state - val)
                if state < 0.008:
                    state = 0.0
            out[i] = state
        return out

    @staticmethod
    def _compute_wideband_compensation(inst_freq: np.ndarray) -> np.ndarray:
        low_boost = np.where(inst_freq < 120.0, ((120.0 - inst_freq) / 40.0) * 0.28, 0.0)
        high_boost = np.where(inst_freq > 200.0, ((inst_freq - 200.0) / 50.0) * 0.25, 0.0)
        return np.clip(1.0 + low_boost + high_boost, 1.0, 1.30)

    @classmethod
    def _synthesize_carrier_wave(
        cls,
        y_ref: np.ndarray,
        sr: int,
        hop_length: int,
        min_frames: int,
        lra_cfg: dict,
        onset_perc: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Expressive Musical Pitch-Slide Carrier:
        - Off: Strictly locked to 160 Hz.
        - On / Max: Uses n_fft=2048 logarithmic (musical) spectral centroid
          plus a lively ~65ms transient pitch-drop sweep on percussive hits so
          beats and bass/synth phrases glide expressively instead of sitting flat.
        """
        num_samples = len(y_ref)
        min_hz = float(lra_cfg["min_hz"])
        max_hz = float(lra_cfg["max_hz"])
        span_hz = max_hz - min_hz

        if not lra_cfg["dynamic"] or abs(span_hz) < 1e-3:
            t = np.arange(num_samples, dtype=np.float64) / float(sr)
            inst_freq = np.full(num_samples, 160.0, dtype=np.float64)
            freq_frames = np.full(min_frames, 160.0, dtype=np.float64)
            return np.sin(2.0 * np.pi * 160.0 * t), inst_freq, freq_frames

        # 1. Higher bass/mid resolution (n_fft=2048) + musical log-frequency mapping
        centroid = librosa.feature.spectral_centroid(
            y=y_ref, sr=sr, n_fft=2048, hop_length=hop_length
        )[0][:min_frames]
        log_c = np.log2(np.maximum(centroid, 45.0))

        active_mask = centroid > 1e-3
        if np.any(active_mask):
            c_low = float(np.percentile(log_c[active_mask], 5))
            c_high = float(np.percentile(log_c[active_mask], 95))
        else:
            c_low, c_high = math.log2(140.0), math.log2(2400.0)

        log_span = max(0.35, c_high - c_low)
        norm_c = np.clip((log_c - c_low) / log_span, 0.0, 1.0)
        # Gentle S-curve contrast keeps slides vibrant across the full min..max span
        norm_c = np.clip(0.5 - 0.5 * np.cos(np.pi * norm_c), 0.0, 1.0)

        # 2. Lively transient pitch-drop on percussive attacks (crisp snap -> warm drop)
        if onset_perc is not None and len(onset_perc) >= min_frames:
            frame_rate = sr / float(hop_length)
            attack_impulse = np.maximum(0.0, np.diff(onset_perc[:min_frames], prepend=onset_perc[0]))
            decay_frames = max(1.0, 0.065 * frame_rate)
            alpha = float(np.exp(-1.0 / decay_frames))
            pitch_kick = np.empty(min_frames, dtype=np.float64)
            s_val = 0.0
            for i, imp in enumerate(attack_impulse):
                s_val = max(float(imp), s_val * alpha)
                pitch_kick[i] = s_val
            if np.max(pitch_kick) > 1e-4:
                pitch_kick = np.clip(pitch_kick / max(0.35, float(np.percentile(pitch_kick, 98))), 0.0, 1.0)
            # Base melodic/timbral contour (78% span) + crisp attack pitch-drop boost (up to 28% span)
            freq_frames = np.clip(
                min_hz + (0.78 * span_hz * norm_c) + (0.28 * span_hz * pitch_kick),
                min_hz,
                max_hz,
            )
        else:
            freq_frames = min_hz + (span_hz * norm_c)

        frame_times = librosa.frames_to_samples(np.arange(len(freq_frames)), hop_length=hop_length)
        inst_freq = np.interp(np.arange(num_samples), frame_times, freq_frames)

        nyquist = 0.5 * float(sr)
        if num_samples > 24 and nyquist > 24.0:
            # 18 Hz smoothing preserves snappy 40-60ms pitch slides while eliminating step noise
            b_f, a_f = scipy.signal.butter(2, 18.0 / nyquist, btype="low")
            inst_freq = np.clip(scipy.signal.filtfilt(b_f, a_f, inst_freq), min_hz, max_hz)
        else:
            inst_freq = np.clip(inst_freq, min_hz, max_hz)

        phase = np.cumsum((2.0 * np.pi * inst_freq) / float(sr), dtype=np.float64)
        return np.sin(phase), inst_freq, freq_frames

    @classmethod
    def _analyze_hpss_streams(
        cls,
        y_ref: np.ndarray,
        sr: int,
        sens_cfg: dict,
        sharpness: float,
        drive: float,
        ceiling: float,
        compressor_mode: str,
        tail_enabled: bool,
        tail_ms: float,
        lra_cfg: dict,
    ) -> dict:
        hop_length = 256
        frame_rate = sr / float(hop_length)

        D = librosa.stft(y_ref, n_fft=1024, hop_length=hop_length)
        D_harm, D_perc = librosa.decompose.hpss(D, margin=1.4)
        mag_harm = np.abs(D_harm)
        mag_perc = np.abs(D_perc)

        # STREAM 1: Percussive Hits & Attacks
        onset_perc = librosa.onset.onset_strength(
            S=librosa.amplitude_to_db(mag_perc, ref=np.max),
            sr=sr,
            hop_length=hop_length,
        )
        if len(onset_perc) > 0 and np.max(onset_perc) > 0:
            onset_perc = onset_perc / np.max(onset_perc)

        # STREAM 2: Harmonic Sustained Notes
        rms_harm = librosa.feature.rms(S=mag_harm, frame_length=1024, hop_length=hop_length)[0]
        if len(rms_harm) > 0 and np.max(rms_harm) > 0:
            rms_harm = rms_harm / np.max(rms_harm)

        # STREAM 3: Swells & Finer Musical Details
        rms_smooth = scipy.ndimage.uniform_filter1d(rms_harm, size=6)
        swell_diff = np.maximum(0.0, np.diff(rms_smooth, prepend=rms_smooth[0]))
        spec_flux = np.sqrt(
            np.mean(np.maximum(0.0, np.diff(mag_harm, axis=1, prepend=mag_harm[:, :1])) ** 2, axis=0)
        )
        if len(swell_diff) > 0 and np.max(swell_diff) > 0:
            swell_diff = swell_diff / np.max(swell_diff)
        if len(spec_flux) > 0 and np.max(spec_flux) > 0:
            spec_flux = spec_flux / np.max(spec_flux)

        min_frames = min(len(onset_perc), len(rms_harm), len(swell_diff), len(spec_flux))
        onset_perc = onset_perc[:min_frames]
        rms_harm = rms_harm[:min_frames]
        swell_env = (0.55 * swell_diff[:min_frames]) + (0.45 * spec_flux[:min_frames])
        if len(swell_env) > 0 and np.max(swell_env) > 0:
            swell_env = swell_env / np.max(swell_env)

        # Gate & shape Stream 1 (Percussive Hits)
        hit_gate = sens_cfg["hit_gate"]
        gated_hits = np.where(
            onset_perc < hit_gate,
            0.0,
            (onset_perc - hit_gate) / max(1e-5, 1.0 - hit_gate),
        )
        shaped_hits = np.power(np.clip(gated_hits, 0.0, 1.0), sharpness) * sens_cfg["hit_weight"]

        tailed_hits = cls._apply_tail_release(
            shaped_hits, frame_rate=frame_rate, tail_enabled=tail_enabled, tail_ms=tail_ms
        )

        # Gate & shape Stream 2 (Sustained Notes) + Stream 3 (Swells & Fine Details)
        sustain_raw = (sens_cfg["sustain_weight"] * rms_harm) + (sens_cfg["swell_weight"] * swell_env)
        if len(sustain_raw) > 0 and np.max(sustain_raw) > 0:
            sustain_raw = sustain_raw / np.max(sustain_raw)

        sus_gate = sens_cfg["sustain_gate"]
        gated_sustain = np.where(
            sustain_raw < sus_gate,
            0.0,
            (sustain_raw - sus_gate) / max(1e-5, 1.0 - sus_gate),
        )
        shaped_sustain = np.power(np.clip(gated_sustain, 0.0, 1.0), 0.85) * sens_cfg["sustain_weight"]

        merged_frames = np.maximum(tailed_hits, shaped_sustain)
        if len(merged_frames) > 0 and np.max(merged_frames) > 1e-5:
            merged_frames = merged_frames / np.max(merged_frames)
            merged_frames = np.tanh(merged_frames * drive) / np.tanh(drive)

        compressed_frames = cls._apply_velocity_compressor(merged_frames, mode=compressor_mode)

        frame_times = librosa.frames_to_samples(np.arange(min_frames), hop_length=hop_length)
        sample_indices = np.arange(len(y_ref))
        envelope = np.interp(sample_indices, frame_times, compressed_frames)

        nyquist = 0.5 * float(sr)
        if len(envelope) > 24 and nyquist > 45.0:
            b, a = scipy.signal.butter(2, 35.0 / nyquist, btype="low")
            envelope = scipy.signal.filtfilt(b, a, envelope)
        envelope = np.clip(envelope, 0.0, 1.0)

        scaled_envelope = envelope * ceiling

        carrier, inst_freq, freq_frames = cls._synthesize_carrier_wave(
            y_ref=y_ref,
            sr=sr,
            hop_length=hop_length,
            min_frames=min_frames,
            lra_cfg=lra_cfg,
            onset_perc=onset_perc,
        )

        if lra_cfg.get("wideband_comp", False):
            comp_gain = cls._compute_wideband_compensation(inst_freq)
            compensated_envelope = np.clip(scaled_envelope * comp_gain, 0.0, 0.98)
        else:
            compensated_envelope = scaled_envelope

        haptic_wave = (compensated_envelope * carrier).astype(np.float32)

        return {
            "haptic_wave": haptic_wave,
            "compressed_frames": compressed_frames,
            "tailed_hits": tailed_hits,
            "shaped_sustain": shaped_sustain,
            "swell_env": swell_env,
            "freq_frames": freq_frames,
            "hop_length": hop_length,
            "frame_rate": frame_rate,
            "min_frames": min_frames,
            "ceiling": ceiling,
        }

    # ==========================================================================
    # SEQUENCER TRANSCRIPTION (ORGANIC AMPLITUDE + FAST PITCH-SLIDE CURVES)
    # ==========================================================================
    @staticmethod
    def _estimate_bpm(y_ref: np.ndarray, sr: int) -> float:
        try:
            tempo, _ = librosa.beat.beat_track(y=y_ref, sr=sr)
            bpm_val = float(np.atleast_1d(tempo)[0])
            if math.isfinite(bpm_val) and 40.0 <= bpm_val <= 240.0:
                return round(bpm_val, 1)
        except Exception:
            pass
        return 120.0

    @classmethod
    def _transcribe_to_sequencer_data(
        cls,
        analysis: dict,
        duration_sec: float,
        lra_cfg: dict,
    ) -> tuple[list[dict], dict[str, list[tuple[float, float]]]]:
        """
        Transcribes the 3-stream HPSS analysis into editable DAW clips preserving:
        - Real organic amplitude contour (`env_curve`) including ghost taps
        - Real fast pitch slides (`freq_curve` + per-clip `frequency`) on top of
          a clean macro Frequency Automation lane (`freq_points`)
        """
        comp = analysis["compressed_frames"]
        hits = analysis["tailed_hits"]
        freq_frames = analysis["freq_frames"]
        frame_rate = float(analysis["frame_rate"])
        ceiling = float(analysis["ceiling"])
        n_frames = len(comp)

        if n_frames == 0:
            return [], {
                "amplitude": [(0.0, ceiling), (duration_sec, ceiling)],
                "frequency": [(0.0, 160.0), (duration_sec, 160.0)],
            }

        # 1. Build clean macro automation lanes first so clips can store fast residual slides
        n_auto = max(2, min(96, int(round(duration_sec / 0.55)) + 1))
        auto_times = np.linspace(0.0, duration_sec, n_auto)
        amp_points: list[tuple[float, float]] = [(round(float(t), 3), round(ceiling, 3)) for t in auto_times]

        is_dynamic_freq = bool(lra_cfg["dynamic"])
        if not is_dynamic_freq:
            freq_points = [(0.0, 160.0), (round(duration_sec, 3), 160.0)]
            macro_freq_frames = np.full(n_frames, 160.0, dtype=np.float64)
        else:
            f_times_all = np.linspace(0.0, duration_sec, n_frames)
            f_macro_smooth = scipy.ndimage.uniform_filter1d(
                freq_frames, size=max(3, int(round(0.45 * frame_rate)))
            )
            sampled_freqs = np.interp(auto_times, f_times_all, f_macro_smooth)
            freq_points = [
                (round(float(t), 3), round(float(np.clip(hz, 80.0, 250.0)), 1))
                for t, hz in zip(auto_times, sampled_freqs)
            ]
            macro_freq_frames = np.interp(
                f_times_all, [p[0] for p in freq_points], [p[1] for p in freq_points]
            )

        # 2. Detect active haptic regions (0.015 threshold preserves ghost taps!)
        active = comp > 0.015
        min_gap_frames = max(1, int(round(0.012 * frame_rate)))

        closed = active.copy()
        idx = 0
        while idx < n_frames:
            if not closed[idx]:
                gap_start = idx
                while idx < n_frames and not closed[idx]:
                    idx += 1
                if gap_start > 0 and idx < n_frames and (idx - gap_start) <= min_gap_frames:
                    closed[gap_start:idx] = True
            else:
                idx += 1

        min_peak_dist = max(2, int(round(0.11 * frame_rate)))
        peaks, _ = scipy.signal.find_peaks(hits, height=0.28, distance=min_peak_dist, prominence=0.18)
        peak_set = set(int(p) for p in peaks)

        raw_segments: list[tuple[int, int]] = []
        i = 0
        while i < n_frames:
            if not closed[i]:
                i += 1
                continue
            seg_start = i
            while i < n_frames and closed[i]:
                i += 1
            seg_end = i

            interior_splits = [
                p for p in sorted(peak_set)
                if seg_start + min_peak_dist <= p <= seg_end - max(2, min_peak_dist // 2)
            ]
            bounds = [seg_start, *interior_splits, seg_end]
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                if b1 - b0 >= 2:
                    raw_segments.append((b0, b1))

        # 3. Build clips preserving both organic amplitude AND fast pitch slides!
        clips: list[dict] = []
        for s_f, e_f in raw_segments:
            t_start = float(s_f / frame_rate)
            t_dur = float(max(0.020, (e_f - s_f) / frame_rate))
            if t_start >= duration_sec - 0.010:
                continue
            t_dur = min(t_dur, max(0.020, duration_sec - t_start))

            seg_comp = comp[s_f:e_f]
            peak_amp = float(np.clip(np.max(seg_comp), 0.02, 1.0))

            norm_seg = np.clip(seg_comp / max(1e-5, peak_amp), 0.0, 1.0)
            n_curve = max(8, min(96, len(norm_seg)))
            if len(norm_seg) != n_curve:
                x_in = np.linspace(0.0, 1.0, len(norm_seg), dtype=np.float64)
                x_out = np.linspace(0.0, 1.0, n_curve, dtype=np.float64)
                curve_pts = np.interp(x_out, x_in, norm_seg)
            else:
                curve_pts = norm_seg
            env_curve = [round(float(v), 4) for v in curve_pts]

            # Preserve exact fast pitch slides relative to the macro Frequency Automation lane
            if is_dynamic_freq:
                seg_res = freq_frames[s_f:e_f] - macro_freq_frames[s_f:e_f]
                mean_res = float(np.mean(seg_res))
                clip_base_freq = float(np.clip(160.0 + mean_res, 80.0, 250.0))
                delta_hz = seg_res - (clip_base_freq - 160.0)
                if len(delta_hz) != n_curve:
                    x_in_f = np.linspace(0.0, 1.0, len(delta_hz), dtype=np.float64)
                    x_out_f = np.linspace(0.0, 1.0, n_curve, dtype=np.float64)
                    f_pts = np.interp(x_out_f, x_in_f, delta_hz)
                else:
                    f_pts = delta_hz
                freq_curve = [round(float(v), 2) for v in f_pts]
            else:
                clip_base_freq = 160.0
                freq_curve = None

            clips.append(
                {
                    "start": round(t_start, 4),
                    "duration": round(t_dur, 4),
                    "shape": "Original",
                    "amplitude": round(peak_amp, 3),
                    "frequency": round(clip_base_freq, 1),
                    "env_curve": env_curve,
                    "orig_env_curve": list(env_curve),
                    "freq_curve": freq_curve,
                    "orig_freq_curve": list(freq_curve) if freq_curve is not None else None,
                }
            )

        if len(clips) > 2000:
            clips.sort(key=lambda c: c["amplitude"] * min(0.4, c["duration"]), reverse=True)
            clips = clips[:2000]
            clips.sort(key=lambda c: c["start"])

        return clips, {"amplitude": amp_points, "frequency": freq_points}

    # ==========================================================================
    # SHARED OGG VORBIS PACKAGING & CLIP-TO-OGG RENDERER
    # ==========================================================================
    @staticmethod
    def _build_clip_shape_envelope(
        num_samples: int,
        sr: int,
        shape: str,
        env_curve: list[float] | None = None,
    ) -> np.ndarray:
        if num_samples <= 1:
            return np.ones(max(1, num_samples), dtype=np.float32)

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

        ramp = max(1, min(num_samples // 4, int(round(0.008 * sr))))
        env = np.ones(num_samples, dtype=np.float64)
        env[:ramp] = np.linspace(0.0, 1.0, ramp, endpoint=True)
        env[-ramp:] = np.minimum(env[-ramp:], np.linspace(1.0, 0.0, ramp, endpoint=True))
        t_local = np.arange(num_samples, dtype=np.float64) / float(sr)
        texture = 0.84 + 0.10 * np.sin(2.0 * np.pi * 15.0 * t_local) + 0.06 * np.sin(2.0 * np.pi * 27.0 * t_local)
        return np.clip(env * texture, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _build_clip_freq_delta(
        num_samples: int,
        shape: str,
        freq_curve: list[float] | None = None,
    ) -> np.ndarray:
        """Generates sample-accurate Hz pitch-slide deltas for Original or synthetic clips."""
        if num_samples <= 1:
            return np.zeros(max(1, num_samples), dtype=np.float64)

        if shape == "Original" and freq_curve is not None and len(freq_curve) >= 2:
            src = np.asarray(freq_curve, dtype=np.float64)
            x_src = np.linspace(0.0, 1.0, len(src), dtype=np.float64)
            x_dst = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
            return np.interp(x_dst, x_src, src)

        u = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
        if shape == "Click":
            return 28.0 * np.exp(-7.5 * u)
        if shape == "Punch":
            return 24.0 * np.exp(-5.0 * u) - 12.0 * u
        if shape == "Swell":
            return -16.0 + 38.0 * np.power(u, 1.25)
        if shape == "Rumble":
            return 6.0 * np.sin(2.0 * np.pi * 2.5 * u)
        return np.zeros(num_samples, dtype=np.float64)

    @classmethod
    def _write_haptic_ogg(
        cls,
        mono_audio: np.ndarray,
        haptic_wave: np.ndarray,
        sr: int,
        output_path: str,
    ) -> None:
        total_frames = min(len(mono_audio), len(haptic_wave))
        multichannel_audio = np.ascontiguousarray(
            np.column_stack([mono_audio[:total_frames], haptic_wave[:total_frames]]),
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
            for start_idx in range(0, total_frames, cls.WRITE_CHUNK_FRAMES):
                end_idx = min(start_idx + cls.WRITE_CHUNK_FRAMES, total_frames)
                ogg_file.write(multichannel_audio[start_idx:end_idx])

        cls._inject_android_metadata(output_path)

    @classmethod
    def render_clips_to_ogg(
        cls,
        mono_audio: np.ndarray,
        sr: int,
        clips: list[dict],
        automation: dict[str, list[tuple[float, float]]] | None,
        output_path: str,
        apply_wideband_comp: bool = True,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        mono_arr = np.asarray(mono_audio, dtype=np.float32).reshape(-1)
        num_samples = len(mono_arr)
        if num_samples == 0:
            raise ValueError("Cannot export empty audio buffer.")

        if status_callback:
            status_callback("Rendering edited haptic clips & pitch slides...")

        clip_env = np.zeros(num_samples, dtype=np.float32)
        freq_offset_num = np.zeros(num_samples, dtype=np.float64)
        freq_offset_den = np.zeros(num_samples, dtype=np.float64)

        for clip in clips:
            start_s = float(clip.get("start", 0.0))
            dur_s = max(0.015, float(clip.get("duration", 0.08)))
            shape = str(clip.get("shape", "Punch"))
            if shape not in cls.VALID_CLIP_SHAPES:
                shape = "Punch"
            amp = float(clip.get("amplitude", 0.85))
            if amp > 1.0:
                amp /= 100.0
            amp = float(np.clip(amp, 0.0, 1.0))
            freq = float(np.clip(clip.get("frequency", 160.0), 80.0, 250.0))

            s_idx = max(0, min(num_samples, int(round(start_s * sr))))
            e_idx = max(s_idx, min(num_samples, int(round((start_s + dur_s) * sr))))
            n_clip = e_idx - s_idx
            if n_clip < 2 or amp <= 1e-4:
                continue

            env = cls._build_clip_shape_envelope(n_clip, sr, shape, clip.get("env_curve")) * amp
            clip_env[s_idx:e_idx] = np.maximum(clip_env[s_idx:e_idx], env)

            freq_delta = cls._build_clip_freq_delta(n_clip, shape, clip.get("freq_curve"))
            offset = (freq - 160.0) + freq_delta
            freq_offset_num[s_idx:e_idx] += env.astype(np.float64) * offset
            freq_offset_den[s_idx:e_idx] += env.astype(np.float64)

        sample_t = np.arange(num_samples, dtype=np.float64) / float(sr)
        auto = automation or {}
        amp_pts = auto.get("amplitude") or []
        freq_pts = auto.get("frequency") or []

        if amp_pts:
            s_amp = sorted(amp_pts, key=lambda p: p[0])
            a_vals = np.array([float(p[1]) for p in s_amp], dtype=np.float64)
            if np.max(a_vals) > 1.01:
                a_vals = a_vals / 100.0
            auto_amp = np.interp(sample_t, [float(p[0]) for p in s_amp], np.clip(a_vals, 0.0, 1.0))
        else:
            auto_amp = np.ones(num_samples, dtype=np.float64)

        if freq_pts:
            s_freq = sorted(freq_pts, key=lambda p: p[0])
            f_vals = np.clip(np.array([float(p[1]) for p in s_freq], dtype=np.float64), 80.0, 250.0)
            auto_freq = np.interp(sample_t, [float(p[0]) for p in s_freq], f_vals)
        else:
            auto_freq = np.full(num_samples, 160.0, dtype=np.float64)

        final_env = np.clip(clip_env.astype(np.float64) * auto_amp, 0.0, 1.0)
        clip_freq_offset = np.where(
            freq_offset_den > 1e-5,
            freq_offset_num / np.maximum(freq_offset_den, 1e-5),
            0.0,
        )
        inst_freq = np.clip(auto_freq + clip_freq_offset, 80.0, 250.0)

        nyquist = 0.5 * float(sr)
        if num_samples > 24 and nyquist > 60.0:
            b_env, a_env = scipy.signal.butter(2, 38.0 / nyquist, btype="low")
            final_env = np.clip(scipy.signal.filtfilt(b_env, a_env, final_env), 0.0, 1.0)

            b_frq, a_frq = scipy.signal.butter(2, 18.0 / nyquist, btype="low")
            inst_freq = np.clip(scipy.signal.filtfilt(b_frq, a_frq, inst_freq), 80.0, 250.0)

        if apply_wideband_comp:
            comp_gain = cls._compute_wideband_compensation(inst_freq)
            final_env = np.clip(final_env * comp_gain, 0.0, 0.98)

        phase = np.cumsum((2.0 * np.pi * inst_freq) / float(sr), dtype=np.float64)
        haptic_wave = (final_env * np.sin(phase)).astype(np.float32)

        if status_callback:
            status_callback("Packaging 2-channel OGG Vorbis with ANDROID_HAPTIC=1 metadata...")

        cls._write_haptic_ogg(
            mono_audio=mono_arr,
            haptic_wave=haptic_wave,
            sr=sr,
            output_path=output_path,
        )

    # ==========================================================================
    # PUBLIC PIPELINES: "✦ GENERATE" & "✎ GENERATE & EDIT"
    # ==========================================================================
    @classmethod
    def process_file(
        cls,
        input_path: str,
        output_path: str,
        selected_stems: list[str],
        sensitivity_name: str,
        velocity_name: str,
        compressor_name: str,
        tail_enabled: bool,
        tail_ms: float,
        lra_dynamic_mode: str,
        status_callback: Callable[[str], None],
    ) -> None:
        sens = cls.SENSITIVITY_PRESETS.get(sensitivity_name, cls.SENSITIVITY_PRESETS["Balanced"])
        vel = cls.VELOCITY_PRESETS.get(velocity_name, cls.VELOCITY_PRESETS["Default"])
        lra_cfg = cls.LRA_DYNAMIC_PRESETS.get(lra_dynamic_mode, cls.LRA_DYNAMIC_PRESETS["Off"])

        y_orig_mono, y_ref_mix, _ = cls._decode_and_separate(
            input_path=input_path,
            selected_stems=selected_stems,
            status_callback=status_callback,
        )

        stem_label_str = ", ".join(selected_stems)
        tail_label = f"{int(round(tail_ms))}ms Tail" if tail_enabled else "Pizzicato (No Tail)"
        freq_desc = lra_cfg["badge"]

        status_callback(
            f"Step 3/5 • Synthesizing HPSS sustain, swells & pitch slides ({tail_label} | {freq_desc})..."
        )
        analysis = cls._analyze_hpss_streams(
            y_ref=y_ref_mix,
            sr=cls.TARGET_SR,
            sens_cfg=sens,
            sharpness=vel["sharpness"],
            drive=vel["drive"],
            ceiling=vel["ceiling"],
            compressor_mode=compressor_name,
            tail_enabled=tail_enabled,
            tail_ms=tail_ms,
            lra_cfg=lra_cfg,
        )

        status_callback("Step 4/5 • Packaging 2-channel [Mono Audio + Haptic] Vorbis matrix...")
        cls._write_haptic_ogg(
            mono_audio=y_orig_mono,
            haptic_wave=analysis["haptic_wave"],
            sr=cls.TARGET_SR,
            output_path=output_path,
        )

        status_callback("Step 5/5 • Injected ANDROID_HAPTIC=1 Vorbis metadata.")
        status_callback(
            f"Complete • Saved to Downloads [{stem_label_str} | {sensitivity_name} | {tail_label} | {freq_desc}]"
        )

    @classmethod
    def prepare_sequencer_session(
        cls,
        input_path: str,
        selected_stems: list[str],
        sensitivity_name: str,
        velocity_name: str,
        compressor_name: str,
        tail_enabled: bool,
        tail_ms: float,
        lra_dynamic_mode: str,
        status_callback: Callable[[str], None],
    ) -> dict:
        sens = cls.SENSITIVITY_PRESETS.get(sensitivity_name, cls.SENSITIVITY_PRESETS["Balanced"])
        vel = cls.VELOCITY_PRESETS.get(velocity_name, cls.VELOCITY_PRESETS["Default"])
        lra_cfg = cls.LRA_DYNAMIC_PRESETS.get(lra_dynamic_mode, cls.LRA_DYNAMIC_PRESETS["Off"])

        y_orig_mono, y_ref_mix, _ = cls._decode_and_separate(
            input_path=input_path,
            selected_stems=selected_stems,
            status_callback=status_callback,
        )

        freq_desc = lra_cfg["badge"]
        status_callback(f"Step 3/4 • Analyzing HPSS hits, sustain & pitch slides ({freq_desc})...")
        analysis = cls._analyze_hpss_streams(
            y_ref=y_ref_mix,
            sr=cls.TARGET_SR,
            sens_cfg=sens,
            sharpness=vel["sharpness"],
            drive=vel["drive"],
            ceiling=vel["ceiling"],
            compressor_mode=compressor_name,
            tail_enabled=tail_enabled,
            tail_ms=tail_ms,
            lra_cfg=lra_cfg,
        )

        status_callback("Step 4/4 • Transcribing organic envelopes & pitch slides into DAW clips...")
        duration_sec = len(y_orig_mono) / float(cls.TARGET_SR)
        detected_bpm = cls._estimate_bpm(y_ref_mix, cls.TARGET_SR)
        clips, automation = cls._transcribe_to_sequencer_data(
            analysis=analysis,
            duration_sec=duration_sec,
            lra_cfg=lra_cfg,
        )

        status_callback(
            f"Sequencer Ready • Transcribed {len(clips)} organic clips @ {detected_bpm:.1f} BPM ({freq_desc})"
        )

        return {
            "mono_audio": y_orig_mono,
            "sr": cls.TARGET_SR,
            "stem_ref_mix": y_ref_mix,
            "clips": clips,
            "automation": automation,
            "bpm": detected_bpm,
            "lra_mode": lra_dynamic_mode,
        }

    @staticmethod
    def _inject_android_metadata(ogg_path: str) -> None:
        audio_tags = OggVorbis(ogg_path)
        audio_tags["ANDROID_HAPTIC"] = ["1"]
        audio_tags.save()
