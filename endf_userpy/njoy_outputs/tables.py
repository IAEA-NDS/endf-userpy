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

"""Printing of vectors and matrices and writing of tables (plain text
with fixed-width columns, or CSV)."""

from typing import Dict, List, Optional

import numpy as np


def print_vector(v, nline: int = 10, fmt: str = "{:12.5e}"):
    """
    Print a vector (cross sections, variances, ...), nline values
    per line.
    """

    for i in range(0, len(v), nline):
        print(" ".join(fmt.format(x) for x in v[i:i+nline]))


def print_matrix(a, nline: int = 10, fmt: str = "{:12.5e}"):
    """
    Print a matrix (covariance, correlation, ...) row by row,
    nline values per line.
    """

    for row in a:
        for j in range(0, len(row), nline):
            print(" ".join(fmt.format(x) for x in row[j:j+nline]))


def format_table(columns: Dict[str, np.ndarray],
                 fmt: str = "{:13.6e}", width: int = 13,
                 title: Optional[str] = None) -> str:
    """
    Table of columns as text: a header line with the column names
    and one line per row, right aligned in fixed-width columns.
      columns : {name: values}, all of the same length
      fmt     : format of the numbers (integers are written as such)
      width   : width of each column
      title   : optional first line
    """

    names = list(columns.keys())
    nrows = len(columns[names[0]])
    lines = []
    if title is not None:
        lines.append(title)

    # header
    header = " ".join(f"{name:>{width}}" for name in names)
    lines.append(header)

    # rows
    for i in range(nrows):
        words = []
        for name in names:
            value = columns[name][i]
            if isinstance(value, (int, np.integer)):
                words.append(f"{value:>{width}d}")
            else:
                words.append(fmt.format(value).rjust(width))
        lines.append(" ".join(words))
    return "\n".join(lines) + "\n"


def write_table(path, columns: Dict[str, np.ndarray],
                fmt: str = "{:13.6e}", width: int = 13,
                title: Optional[str] = None):
    """
    Write a table of columns as plain text (see format_table).
    """

    text = format_table(columns, fmt, width, title)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_csv(path, columns: Dict[str, np.ndarray], fmt: str = "{:.8e}"):
    """
    Write a table of columns as CSV (comma separated values) with a
    header line.
    """

    names = list(columns.keys())
    nrows = len(columns[names[0]])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(names) + "\n")
        for i in range(nrows):
            words = []
            for name in names:
                value = columns[name][i]
                if isinstance(value, (int, np.integer)):
                    words.append(f"{value}")
                else:
                    words.append(fmt.format(value))
            f.write(",".join(words) + "\n")


def write_matrix(path, a: np.ndarray, fmt: str = "{:13.6e}",
                 row_labels: Optional[List] = None,
                 col_labels: Optional[List] = None):
    """
    Write a matrix as plain text, one row per line, with optional
    labels of the rows (first column) and of the columns (first line).
    """

    with open(path, "w", encoding="utf-8") as f:
        if col_labels is not None:
            first = " " * 13 if row_labels is not None else ""
            f.write(first + " ".join(f"{c:>13}" for c in col_labels) + "\n")
        for i in range(a.shape[0]):
            line = " ".join(fmt.format(x) for x in a[i])
            if row_labels is not None:
                line = f"{row_labels[i]:>13} " + line
            f.write(line + "\n")
