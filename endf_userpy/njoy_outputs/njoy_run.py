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

"""Run NJOY for the covariance processing of one material and keep its
output tapes (see njoy_input for the input).

Example:

    from endf_parserpy import EndfParserFactory
    from endf_userpy.njoy_outputs import njoy_input, njoy_run

    d_endf = EndfParserFactory.create().parsefile("n-092_U_235.endf")
    options = njoy_input.setting_njoy_input_options(
        d_endf, mf_cov="out_angle", e_struct="lanl_30", legord=2, il0=2,
        njoy_path="/path/to/njoy", wrk_dir="u235_mf34")
    results = njoy_run.run_njoy(d_endf, options)
    print(results['COV'])
"""

import re
import subprocess
from typing import Dict

from endf_parserpy import EndfParserFactory

from .files import build_path, create_dir, delete_file, move_file
from .njoy_input import create_njoy_input_file


# scratch tapes of the NJOY run, deleted after the run
SCRATCH_TAPES = [
    "tape20",
    "tape21",
    "tape22",
    "tape23",
    "tape25",
    "tape39",
    "tape41",
    "tape60",
]


def njoy_version(listing: str) -> str:
    """
    NJOY version written in the heading of the listing, e.g.
    "2016.80+ 06Dec26" ("" if not found).
    """

    match = re.search(r"njoy\s+(\S+)\s+(\S+)", listing, re.IGNORECASE)
    if match is None:
        return ""
    return f"{match.group(1)} {match.group(2)}"


def run_njoy(endf_dict: Dict, njoy_input_options: Dict) -> Dict:
    """
    Run NJOY
    endf_dict : ENDF dictionary
    njoy_input_options : Dictionary created by setting_njoy_input_options
    create the njoy output dictionary which contains:

     key[str]   : value
     'NAME'     : name of the set
     'VERSION'  : NJOY version of the listing
     'RETURNCODE': return code of NJOY (0: normal end)
     'IGN'      : group structure option for covariances
     'IWT'      : averaging flux option for covariances
     'MFCOV'    : covariance file processed (0: none)
     'LST'      : path to NJOY listing file
     'LOG'      : path to NJOY log file
     'OUT'      : path to NJOY output file
     'COV'      : path to covariance output file from ERRORR
     'PS'       : path to covariance plots in PS format COVR+VIEWR
     'PENDF'    : path to pointwise data in PENDF format
     'GENDF'    : path to group data in GENDF format from GROUPR
    """

    if 'NJOY' not in njoy_input_options:
        raise FileNotFoundError("NJOY executable not found: give njoy_path")

    # create njoy input files
    wrk_dir = njoy_input_options['WRKDIR']
    create_dir(wrk_dir, parents=True, exist_ok=True)
    tape20 = build_path(wrk_dir, "tape20")
    parser = EndfParserFactory.create()
    parser.writefile(tape20, endf_dict, overwrite=True)
    njoyinp = create_njoy_input_file(njoy_input_options)

    # run njoy
    with open(njoyinp, "r") as f_in:
        results = subprocess.run(
            [str(njoy_input_options['NJOY'])],
            stdin=f_in,
            capture_output=True,
            text=True,
            cwd=wrk_dir
        )

    # create results dictionary and save NJOY output tapes
    njoy_results = {}
    sym = njoy_input_options['SYM']
    fn = njoy_input_options['IPART'] + "_" + sym.replace(" ", "")
    njoy_results['NAME'] = fn
    njoy_results['VERSION'] = njoy_version(results.stdout)
    njoy_results['RETURNCODE'] = results.returncode
    njoy_results['MFCOV'] = njoy_input_options['MFCOV']

    if njoy_input_options['MFCOV'] == 0:
        filename = fn
    else:
        filename = fn + "_" + f"{njoy_input_options['MFCOV']}"

    lst = build_path(wrk_dir, filename + ".lst")
    with open(lst, "w", encoding="utf-8") as f:
        f.write(results.stdout)
    njoy_results['LST'] = str(lst)

    log = build_path(wrk_dir, filename + ".log")
    with open(log, "w", encoding="utf-8") as f:
        f.write(results.stderr)
    njoy_results['LOG'] = str(log)

    # output tapes: (key, NJOY tape)
    outapes = [("OUT", "output"), ("COV", "tape40"), ("PS", "tape50")]
    tape70 = build_path(wrk_dir, "tape70")
    if tape70.is_file():
        outapes.append(("PENDF", "tape70"))
    else:
        outapes.append(("PENDF", "tape60"))
    tape80 = build_path(wrk_dir, "tape80")
    if tape80.is_file():
        outapes.append(("GENDF", "tape80"))

    for key, tape in outapes:
        src = build_path(wrk_dir, tape)
        dst = build_path(wrk_dir, filename + "." + key.lower())
        if src.is_file():
            move_file(src, dst)
            njoy_results[key] = str(dst)

    # Add some input options that could be required afterwards
    njoy_results['IGN'] = njoy_input_options['IGN']
    njoy_results['IWT'] = njoy_input_options['IWT']
    njoy_results['IREL'] = njoy_input_options['IREL']

    # delete the scratch tapes of NJOY
    for tape in SCRATCH_TAPES:
        delete_file(build_path(wrk_dir, tape))

    return njoy_results
