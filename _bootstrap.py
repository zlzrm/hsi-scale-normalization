# -*- coding: utf-8 -*-
"""Path bootstrap: locate the SiamBAG release and the HOT2020 data.

Neither is redistributed with this repository.  Two environment variables
point at them; if they are unset, the default drop-in locations are used:

    SIAMBAG_ROOT   official SiamBAG code release   (default ./external/SiamBAG)
    HOT2020_ROOT   HOT2020 ``whispers`` directory  (default ./data/HOT2020/whispers)

The four scripts that need only the committed JSON report files
(config_audit.py, repro_table.py, report_degrade.py, make_figures.py) do not
import this module and run with nothing but NumPy/matplotlib installed.

Import this module *before* importing ``siambag``, ``HyperTools`` or
``got10k``::

    import _bootstrap          # noqa: F401
    from siambag import TrackerSiamBAG
"""
from __future__ import absolute_import

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _first_dir(candidates):
    for c in candidates:
        if c and os.path.isdir(c):
            return os.path.abspath(c)
    return None


#: Root of the SiamBAG code release, or None if it cannot be found.
SIAMBAG_ROOT = _first_dir([
    os.environ.get("SIAMBAG_ROOT"),
    os.path.join(HERE, "external", "SiamBAG"),
])

#: Root of the HOT2020 ``whispers`` directory, or None.
HOT2020_ROOT = _first_dir([
    os.environ.get("HOT2020_ROOT"),
    os.path.join(HERE, "data", "HOT2020", "whispers"),
])

if SIAMBAG_ROOT and SIAMBAG_ROOT not in sys.path:
    sys.path.insert(0, SIAMBAG_ROOT)


_SIAMBAG_HELP = """\
Cannot find the SiamBAG code release.

This repository does not redistribute it (the original release carries no
licence, so it cannot be republished here).  Obtain it from the authors:

    https://github.com/YZCU/Hyperspectral-Object-Tracking-SiamBAG

then either

    export SIAMBAG_ROOT=/path/to/Hyperspectral-Object-Tracking-SiamBAG/SiamBAG

or unpack it as ./external/SiamBAG so that ./external/SiamBAG/siambag.py exists.
"""

_DATA_HELP = """\
Cannot find the HOT2020 data.

Download the benchmark from https://www.hsitracking.com/hot2020/ and point
HOT2020_ROOT at the directory that contains the per-sequence folders
(usually .../HOT2020/whispers), or unpack it as ./data/HOT2020/whispers.
"""


def require_siambag():
    """Return SIAMBAG_ROOT or abort with setup instructions."""
    if not SIAMBAG_ROOT:
        raise SystemExit(_SIAMBAG_HELP)
    return SIAMBAG_ROOT


def data_root():
    """Return HOT2020_ROOT or abort with setup instructions."""
    if not HOT2020_ROOT:
        raise SystemExit(_DATA_HELP)
    return HOT2020_ROOT
