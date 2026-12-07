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

"""Directory and file operations used to run NJOY and keep its tapes."""

from pathlib import Path
import shutil


def build_path(*parts):
    """
    Build a path by joining all parts safely.
    Example: build_path("folder", "sub", "file.txt")
    """
    # every part must be a string or a Path
    if not all(isinstance(p, (str, Path)) for p in parts):
        raise TypeError("All path parts must be str or Path")
    # join the parts
    return Path(*parts)


def exists(path):
    """Return True if the path exists."""
    return Path(path).exists()


def is_dir(path):
    """Return True if the path is a directory."""
    return Path(path).is_dir()


def is_file(path):
    """Return True if the path is a file."""
    return Path(path).is_file()


def create_dir(path, parents=True, exist_ok=True):
    """
    Create a directory.
    parents=True  : create intermediate directories.
    exist_ok=True : do not raise an error if it exists.
    """
    Path(path).mkdir(parents=parents, exist_ok=exist_ok)


def list_dir(path):
    """
    List all files/subdirectories inside the directory.
    Returns a list of Path objects.
    """
    return list(Path(path).iterdir())


def copy_file(src, dst):
    """
    Copy file from src to dst.
    """
    shutil.copy(src, dst)


def move_file(src, dst):
    """
    Move file from src to dst (dst is replaced if it exists).
    """
    Path(src).replace(dst)


def delete_file(path):
    """
    Delete a file if it exists.
    """
    p = Path(path)
    if p.is_file():
        p.unlink()
