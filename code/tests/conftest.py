"""Make `pytest` work from the repository root as well as from code/ (modules live in the folders of code/)."""
import os
import sys

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# code/ is split into folders by role; every module is imported by its plain name (import main, ...).
for sub in ("", "look", "recording_study", "features_ml", "core_engine", "apps"):
    path = os.path.join(CODE_DIR, sub) if sub else CODE_DIR
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
