# Ringtone Haptic Generator for Android

An open-source desktop studio that converts MP3, WAV, and FLAC tracks into 2-channel **48 kHz OGG Vorbis** ringtones (`ANDROID_HAPTIC=1`) for modern Android Linear Resonant Actuators (LRAs) such as Google Pixel phones.

## Features
- **AI Stem Separation:** Isolates Drums, Bass, Lead, and Vocals in-memory using `htdemucs` (supports NVIDIA CUDA, AMD ROCm, Intel XPU, Apple Silicon MPS, and CPU).
- **3-Stream HPSS Tactile Synthesis:** Tracks percussive attacks, sustained harmonic notes, and swells with adjustable sensitivity, velocity, compression, Pizzicato/tail release, and 80–250 Hz LRA pitch slides.
- **DAW Haptic Sequencer:** Visual timeline editor with BPM snap grid, editable clips (`Original`, `Click`, `Punch`, `Swell`, `Rumble`), amplitude & LRA frequency automation lanes, and audible LPF haptic preview.

<img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/98e1fe44-a9a5-4ed3-80d1-4d8b487feac0" />

<img width="1920" height="1032" alt="image" src="https://github.com/user-attachments/assets/2be70905-64f4-44bf-a4fc-62aeb1254aef" />


## Downloads
Download installers for **Windows** (`.exe`, `.msi`), **macOS** (`.dmg`), and **Linux** (`.deb`, `.rpm`, `.AppImage`) from the [GitHub Releases](https://github.com/flchn/Ringtone-Haptic-Generator-for-Android/releases) page.

> **Note on Unsigned Builds:** Until code signing is active, Windows SmartScreen or macOS Gatekeeper may warn on first run. On Windows click **More info → Run anyway**; on macOS run `xattr -cr "/Applications/RingtoneHapticGenerator.app"`.

## Privacy Policy
Ringtone Haptic Generator for Android processes all audio locally on your device. It does **not** collect telemetry, analytics, or personal user data. Network access is used only to download PyTorch/Python dependencies on first launch and the `htdemucs` model weights from PyTorch/Meta's public CDN.

## Code signing policy
Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

- **Maintainer, Reviewer & Approver:** [@flchn](https://github.com/flchn)
- All release binaries are built automatically from public source code via GitHub Actions (`.github/workflows/release.yml`).

## License
Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).


