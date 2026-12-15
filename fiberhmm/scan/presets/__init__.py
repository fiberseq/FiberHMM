"""Parameter presets for ``fiberhmm-scan --parameters NAME`` (package data ``<NAME>.json``).

``browser_defaults``: FiberBrowser's default read policy (Min footprints 5, reads without footprint calls hidden,
Hide terminal gaps on at Max gap 500). A scan made with it is the scan FiberBrowser plans for a view at its default
settings, so the browser can reuse it. FiberHMM's own defaults stay unfiltered.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

_HERE = Path(__file__).parent


def preset_names() -> List[str]:
    """The shipped presets' names."""
    return sorted(p.stem for p in _HERE.glob('*.json'))


def load_preset(name: str) -> dict:
    """A shipped preset's parameters (a fresh copy). ``KeyError`` for an unknown name."""
    path = _HERE / f'{name}.json'
    if name not in preset_names():
        raise KeyError(f'no parameters preset {name!r} (presets: {", ".join(preset_names())})')
    return json.loads(path.read_text())
