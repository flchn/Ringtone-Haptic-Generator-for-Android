# ==============================================================================
# RINGTONE HAPTIC GENERATOR FOR ANDROID — launcher.py
# Thin native entry point compiled by PyInstaller into the ~40 MB installer.
# ==============================================================================

import multiprocessing
from bootstrap import run_packaged_launcher


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_packaged_launcher()