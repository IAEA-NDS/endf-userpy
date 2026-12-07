############################################################
#
# Author(s):       Daniel Lopez Aldama
# Email:           dlopezaldama@gmail.com
# Creation date:   2026/12/07
# Last modified:   2026/12/07
# License:         MIT
# Copyright (c) 2026 International Atomic Energy Agency (IAEA)
#
############################################################

"""Paths shared by the examples of endf_userpy.njoy_outputs: the test
tapes of the repository and the output directory of the examples."""

from pathlib import Path


# directory of the examples
HERE = Path(__file__).resolve().parent

# NJOY output tapes used by the examples (small test tapes)
DATA = HERE.parent.parent / "tests" / "data" / "njoy_outputs"

# tables and plots written by the examples
OUTPUT = HERE / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)


def data(name: str) -> Path:
    """
    Path of a test tape.
    """

    return DATA / name


def output(name: str) -> Path:
    """
    Path of an output file of the examples.
    """

    return OUTPUT / name
