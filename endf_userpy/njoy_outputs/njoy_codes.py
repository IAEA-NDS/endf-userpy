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

"""Codes of the NJOY input (group structures, weight functions,
covariance files) and of the ENDF-6 MF1/MT451 section (library,
sublibrary)."""


# Group structure names and the IGN code of GROUPR and ERRORR
GROUP_STRUCTURES = {
    "evaluator": -1,
    "arbitrary": 1,
    "csewg_239": 2,
    "lanl_30": 3,
    "anl_27": 4,
    "rrd_50": 5,
    "gam-i_68": 6,
    "gam-ii_100": 7,
    "laser-thermos_35": 8,
    "epri-cpm_69": 9,
    "lanl_187": 10,
    "lanl_70": 11,
    "sand-ii_620": 12,
    "lanl_80": 13,
    "eurlib_100": 14,
    "sand-iia_640": 15,
    "vitamin-e_174": 16,
    "vitamin-j_175": 17,
    "xmas_nea-lanl": 18,
    "ecco_33": 19,
    "ecco_1968": 20,
    "tripoli_315": 21,
    "xmas_lwpc_172": 22,
    "vit-j_lwpc_175": 23,
    "shem_cea_281": 24,
    "shem_epm_295": 25,
    "shem_cea_epm_361": 26,
    "shem_epm_315": 27,
    "rahab_aecl_89": 28,
    "ccfe_660": 29,
    "ukaea_1025": 30,
    "ukaea_1067": 31,
    "ukaea_1102": 32,
    "ukaea_142": 33,
    "lanl_618": 34,
}


# Weight function names and the IWT code of GROUPR and ERRORR
WEIGHT_FUNCTIONS = {
    "const": 2,
    "1/e": 3,
    "epri-cell-lwr": 5,
    "thermal": 6,
    "ther_temp": 7,
    "fast": 8,
    "claw": 9,
    "claw_temp": 10,
    "vit-e": 11,
    "vit-e_temp": 12,
}


# Kind of covariance data and the MFCOV of ERRORR (card 7)
COVARIANCE_FILES = {
    "nubar": 31,
    "xs": 33,
    "out_angle": 34,
    "out_energy": 35,
    "production": 40,
}


# NLIB of MF1/MT451 and the library name
LIBRARIES = {
    0: "ENDF/B",
    1: "ENDF/A",
    2: "JEFF",
    3: "EFF",
    4: "ENDF/B-HE",
    5: "CENDL",
    6: "JENDL",
    17: "TENDL",
    18: "ROSFOND",
    21: "SG-23",
    31: "INDL/V",
    32: "INDL/A",
    33: "FENDL",
    34: "IRDFF",
    35: "BROND/IAEA",
    36: "INGDB-90",
    37: "FENDL/A",
    41: "BROND",
}


# NSUB of MF1/MT451 and the incident particle symbol
SUBLIBRARIES = {
    0: "g",
    3: "g",
    10: "n",
    10010: "p",
    10020: "d",
    10030: "t",
    20030: "he3",
    20040: "a",
}


def energy_group_structure(e_struct: str) -> int:
    """
    Return the IGN code for a given energy group structure.
    Parameters:
        e_struct (str): Energy group structure name
    Returns:
        int: Corresponding IGN code
    Raises:
        ValueError: If the structure name is not recognized
    """
    # names are not case sensitive
    key = (e_struct or "").lower()
    if key not in GROUP_STRUCTURES:
        raise ValueError(f"Unknown energy structure: {e_struct}")
    return GROUP_STRUCTURES[key]


def averaging_flux(ave_flux: str) -> int:
    """
    Return the IWT code corresponding to a given flux averaging type.
    Parameters:
        ave_flux (str): Flux averaging type
    Returns:
        int: Corresponding IWT code
    Raises:
        ValueError: If the flux type is unknown
    """
    # names are not case sensitive
    key = (ave_flux or "").lower()
    if key not in WEIGHT_FUNCTIONS:
        raise ValueError(f"Unknown averaging flux: {ave_flux}")
    return WEIGHT_FUNCTIONS[key]


def cov_MF_file(mf_cov: str) -> int:
    """
    Return the MF covariance file corresponding to a magnitude.
    Parameters:
        mf_cov (str): magnitude type
                      [nubar, xs, out_angle, out_energy, production]
    Returns:
        MF number (int): [31, 33, 34, 35, 40]
    """
    # names are not case sensitive
    key = (mf_cov or "").lower()
    if key not in COVARIANCE_FILES:
        raise ValueError(f"Unknown type of covariance file: {mf_cov}")
    return COVARIANCE_FILES[key]


def get_lib(NLIB: int) -> str:
    """
    Return the library name corresponding to the NLIB code
    ("ENDLIB" for an unknown code).
    """
    return LIBRARIES.get(NLIB, "ENDLIB")


def get_part(NSUB: int) -> str:
    """
    Return particle symbol corresponding to NSUB code.
    Parameters:
        NSUB (int): Sublibrary code
    Returns:
        str: Particle symbol ('g', 'n', 'p', 'd', 't', 'he3', 'a')
    Raises:
        ValueError: If NSUB code is not recognized
    """
    if NSUB not in SUBLIBRARIES:
        raise ValueError(f"Sublibrary {NSUB} not allowed")
    return SUBLIBRARIES[NSUB]


def int_to_roman(num: int) -> str:
    """
    Convert an integer number to a roman number
    (numbers outside 1-3999 are returned as they are).
    """
    values = [
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ]
    # numbers that have no roman form
    if num <= 0 or num >= 4000:
        return f"{num}"
    roman_num = ""
    for value, roman in values:
        while num >= value:
            roman_num += roman
            num -= value
    return roman_num


def library_name(NLIB: int, NVER: int, LREL: int) -> str:
    """
    Library name with version and release, e.g. "ENDF/B-VIII.0",
    "JEFF-4.0" (roman version only for ENDF/x libraries).
    """
    name = get_lib(NLIB)
    if name.lower()[:5] == "endf/":
        version = int_to_roman(NVER)
    else:
        version = f"{NVER}"
    return f"{name}-{version}.{LREL}"
