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

"""NJOY input for the covariance processing of one material:
MODER, RECONR, BROADR (if needed), GROUPR (if needed), ERRORR, COVR,
VIEWR and the conversion of the binary tapes with MODER.

The ERRORR options of NJOY2016-IAEA/NDS (card 3: ndop, npg; card 7:
ireg, mt34, il0, legord > 1) are written only when they differ from
their defaults, so that the input of the default options is also an
input of the LANL NJOY2016.
"""

from typing import Optional, Union, Dict, List
from pathlib import Path

from .files import build_path, exists
from .njoy_codes import energy_group_structure
from .njoy_codes import averaging_flux
from .njoy_codes import cov_MF_file
from .njoy_codes import get_part
from .njoy_codes import library_name


# NJOY units of the tapes (negative: binary)
UNIT_ENDF = 20
UNIT_ENDF_BIN = -21
UNIT_PENDF = -22
UNIT_BROADR = -23
UNIT_GENDF = -25
UNIT_COV_NIN = 39
UNIT_COV = 40
UNIT_COVR_PLOT = 41
UNIT_PS = 50
UNIT_PENDF_ASCII = 60
UNIT_BROADR_ASCII = 70
UNIT_GENDF_ASCII = 80


def setting_njoy_input_options(
    dendf: Dict, *,
    tol: float = 0.001,
    e_struct: str = "evaluator",
    ave_flux: str = "const",
    mf_cov: str = "xs",
    rel_cov: bool = True,
    temp: float = 0,
    sig0: Union[float, List[float]] = 1.0E10,
    e_grid: Optional[List[float]] = None,
    legord: int = 1,
    mt34: int = 2,
    il0: int = 0,
    efmean: float = 2.0E6,
    irespr: int = 1,
    dap: float = 0.0,
    ireg: int = 0,
    ndop: int = 0,
    npg: int = 0,
    plots: bool = True,
    groupr_nubar: bool = True,
    gendf: bool = False,
    gendf_reactions: Optional[List[str]] = None,
    lord: int = 3,
    njoy_path: Optional[Union[str, Path]] = None,
    wrk_dir: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Set the NJOY input options.
    First parameter: ENDF dictionary read by endf-parserpy;
    then the following named parameters are available:
       tol      : RECONR and BROADR tolerances
       e_struct : group energy grid structure for GROUPR and ERRORR
                  (see njoy_codes.GROUP_STRUCTURES)
       ave_flux : averaging flux used by GROUPR and ERRORR
                  (see njoy_codes.WEIGHT_FUNCTIONS)
       mf_cov   : kind of covariances: nubar (MF31), xs (MF33 with MF32),
                  out_angle (MF34), out_energy (MF35), production (MF40)
       rel_cov  : relative (True) or absolute (False) covariances
       temp     : required temperature in Kelvin
       sig0     : Bondarenko sig0 cross section(s) (1.0E10 = infinity),
                  a value or a list
       e_grid   : energy grid boundaries for GROUPR and ERRORR
                  (e_struct "arbitrary" or "evaluator")
       legord   : MF34, highest Legendre order (> 1: NJOY2016-IAEA/NDS)
       mt34     : MF34, reaction (2 elastic, 51 first inelastic level:
                  NJOY2016-IAEA/NDS)
       il0      : MF34, cross section - angle correlation
                  (0 none, 1 (0,l) blocks, 2 sigma*a_l: NJOY2016-IAEA/NDS;
                  il0=2 runs ERRORR twice, MF33 then MF34, both with the
                  averages of the pendf tape: no GROUPR tape for them)
       efmean   : MF35, incident energy of the spectrum (eV)
       irespr   : MF32, 0 area sensitivity, 1 1% sensitivity method
       dap      : MF32, user scattering radius uncertainty (fraction)
       ireg     : regularization of invalid correlation matrices
                  (NJOY2016-IAEA/NDS)
       ndop     : MF32, Doppler broadened sensitivities (NJOY2016-IAEA/NDS)
       npg      : MF32, points per group for ndop (NJOY2016-IAEA/NDS)
       plots    : run COVR and VIEWR (PostScript plots)
       groupr_nubar : MF31, nu-bar from a GENDF tape of GROUPR (True, as
                  LANL NJOY2016 needs) or from MF1 and the PENDF tape
                  (False: NJOY2016-IAEA/NDS only)
       gendf    : also write a GENDF tape (GROUPR) of the reactions
                  gendf_reactions (default ["3/", "6/"]: all MF3 and MF6)
                  with Legendre order lord and the sig0 values
       njoy_path: path to the NJOY executable
       wrk_dir  : path to the working directory

       see defaults in the function definition
    """

    # MF1/MT451 of the ENDF file
    d451 = dendf[1][451]

    # Create the NJOY input option dictionary
    njoy_input_options = {}

    # Material data
    njoy_input_options['LIB'] = library_name(
        d451['NLIB'], d451['NVER'], d451['LREL']
    )
    njoy_input_options['NSUB'] = d451['NSUB']
    njoy_input_options['IPART'] = get_part(d451['NSUB'])
    njoy_input_options['MAT'] = d451['MAT']
    njoy_input_options['ZA'] = int(d451['ZA'])
    njoy_input_options['AWR'] = d451['AWR']
    njoy_input_options['SYM'] = d451['ZSYMAM']
    njoy_input_options['TEMP0'] = d451['TEMP']
    njoy_input_options['EMAX'] = d451['EMAX']

    # Processing options
    njoy_input_options['TOL'] = tol
    # the temperature cannot be lower than that of the evaluation
    if temp < d451['TEMP']:
        temp = d451['TEMP']
    njoy_input_options['TEMP'] = temp
    # sigma zero values as a list
    if isinstance(sig0, (list, tuple)):
        njoy_input_options['SIG0'] = list(sig0)
    else:
        njoy_input_options['SIG0'] = [sig0]
    njoy_input_options['IGN'] = energy_group_structure(e_struct)
    njoy_input_options['IWT'] = averaging_flux(ave_flux)
    njoy_input_options['IREL'] = 1 if rel_cov else 0

    # Covariance file to be processed (0: not in the ENDF file)
    mfcov = cov_MF_file(mf_cov)
    # MF31 and MF33 (with MF32) are processed from MF33 of ERRORR
    has_data = mfcov in dendf
    if mfcov == 33 and 32 in dendf:
        has_data = True
    if has_data:
        njoy_input_options['MFCOV'] = mfcov
    else:
        njoy_input_options['MFCOV'] = 0

    # ERRORR card 7 options
    njoy_input_options['IRESPR'] = irespr
    njoy_input_options['LEGORD'] = legord
    njoy_input_options['MT34'] = mt34
    njoy_input_options['IL0'] = il0
    njoy_input_options['EFMEAN'] = efmean
    njoy_input_options['DAP'] = dap
    njoy_input_options['IREG'] = ireg

    # ERRORR card 3 options
    njoy_input_options['NDOP'] = ndop
    njoy_input_options['NPG'] = npg

    # COVR and VIEWR
    njoy_input_options['PLOTS'] = plots

    # GENDF tape
    njoy_input_options['GROUPR_NUBAR'] = groupr_nubar
    njoy_input_options['GENDF'] = gendf
    if gendf_reactions is None:
        gendf_reactions = ["3/", "6/"]
    njoy_input_options['GENDF_REACTIONS'] = list(gendf_reactions)
    njoy_input_options['LORD'] = lord

    # MF35 with the evaluator grid (IGN=-1): ERRORR reads the chi of the
    # GROUPR matrix MF6/MT18 by GENDF group and uses it by group of its
    # union grid (rdchi, fssigc); the union grid (user grid plus the
    # covariance energies) then differs from the GENDF groups and chi is
    # wrong (it summed 2.15). Refused until ERRORR maps chi to the union
    # grid.
    if njoy_input_options['MFCOV'] == 35 and \
            njoy_input_options['IGN'] == -1:
        raise ValueError(
            "mf_cov=out_energy: give a group structure (e_struct); with "
            "the evaluator grid ERRORR uses the chi of the GENDF tape on "
            "groups that differ from its union grid"
        )

    # User energy grid
    if abs(njoy_input_options['IGN']) == 1:
        if e_grid is not None:
            njoy_input_options['EG'] = list(e_grid)
        elif njoy_input_options['IGN'] == -1:
            # evaluator grid: ERRORR adds the covariance energies
            njoy_input_options['EG'] = [1.0e-5, d451['EMAX']]
        else:
            raise Exception("User energy grid required")

    # NJOY executable
    if njoy_path is None:
        njoy_path = build_path("/", "NJOY2016", "njoy2016.exe")
    if exists(njoy_path):
        njoy_input_options['NJOY'] = njoy_path

    # Working directory
    if wrk_dir is None:
        wrk_dir = Path.cwd()
    njoy_input_options['WRKDIR'] = wrk_dir

    return njoy_input_options


def groupr_group_structure(njoy_input_options: Dict) -> int:
    """
    IGN of GROUPR: the ERRORR IGN, or for the evaluator grid (IGN=-1)
    a fine structure that covers the maximum energy of the file.
    """

    ign = njoy_input_options['IGN']
    # ERRORR group structure, also used by GROUPR
    if ign != -1:
        return ign
    # fine group structure covering the energy range
    emax = njoy_input_options['EMAX']
    if emax <= 20000000.0:
        return 34
    if emax <= 30000000.0:
        return 30
    if emax <= 200000000.0:
        return 31
    return 32


def errorr_card7(njoy_input_options: Dict, mfcov: int, il0: int) -> str:
    """
    ERRORR card 7:
      iread mfcov irespr legord ifissp efmean dap ireg mt34 il0
    written up to the last entry that differs from its default
    (efmean always for MF35).
    """

    # card 7 entries and their defaults
    legord = njoy_input_options['LEGORD'] if mfcov == 34 else 1
    mt34 = njoy_input_options['MT34'] if mfcov in (33, 34) else 2
    ifissp = -1 if mfcov == 35 else 1
    entries = [
        (0, 0),                                   # iread
        (mfcov, None),                            # mfcov
        (njoy_input_options['IRESPR'], 1),        # irespr
        (legord, 1),                              # legord
        (ifissp, 1),                              # ifissp
        (njoy_input_options['EFMEAN'], 2.0E6),    # efmean
        (njoy_input_options['DAP'], 0.0),         # dap
        (njoy_input_options['IREG'], 0),          # ireg
        (mt34, 2),                                # mt34
        (il0, 0),                                 # il0
    ]

    # last entry to be written
    last = 1
    for i in range(len(entries)):
        value, default = entries[i]
        if default is not None and value != default:
            last = i
    # the incident energy of the spectrum is always written for MF35
    if mfcov == 35 and last < 5:
        last = 5

    # card 7 text
    words = []
    for i in range(last + 1):
        value = entries[i][0]
        words.append(f"{value}")
    return " ".join(words) + " /"


def write_group_bounds(f, egb: List[float]):
    """
    Write the number of groups and the group bounds (4 per line).
    """

    f.write(f"{len(egb)-1}\n")
    for i in range(0, len(egb), 4):
        line = " ".join(f"{x:17.9E}" for x in egb[i:i+4])
        f.write(f"{line} \n")


def write_errorr(
    f, njoy_input_options: Dict, npend: int, ngpr: int,
    nout: int, nin: int, mfcov: int, il0: int, irel: int, tempr: float
):
    """
    Write one ERRORR input.
    """

    mat = njoy_input_options['MAT']
    ign = njoy_input_options['IGN']
    iwt = njoy_input_options['IWT']

    f.write("errorr /\n")
    # card 1: nendf npend ngout nout nin
    f.write(f"{UNIT_ENDF_BIN} {npend} {ngpr} {nout} {nin} /\n")
    # card 2: matd ign iwt iprint irelco
    f.write(f"{mat} {ign} {iwt} 1 {irel} /\n")
    # card 3: mprint tempin (ndop npg)
    if njoy_input_options['NDOP'] != 0:
        ndop = njoy_input_options['NDOP']
        npg = njoy_input_options['NPG']
        f.write(f"1 {tempr} {ndop} {npg} /\n")
    else:
        f.write(f"1 {tempr} /\n")
    # card 7
    f.write(errorr_card7(njoy_input_options, mfcov, il0) + "\n")
    # card 12: user group bounds
    if abs(ign) == 1:
        write_group_bounds(f, njoy_input_options['EG'])


def covariance_reactions(njoy_input_options: Dict) -> List[str]:
    """
    GROUPR reaction cards (card 9) needed by ERRORR for MFCOV, plus the
    reactions of the GENDF tape asked by the user (gendf=True).
    """

    MFCOV = njoy_input_options['MFCOV']
    cards = []
    if MFCOV == 31:
        cards.append("3 452 'total nubar'/")
        cards.append("3 455 'delayed nubar'/")
        cards.append("3 456 'prompt nubar'/")
    elif MFCOV == 34:
        cards.append("3/")
        cards.append("3 251 'mubar'/")
        cards.append("6/")
    elif MFCOV == 35:
        cards.append("3/")
        cards.append("6/")
    elif MFCOV == 40:
        # only the productions of MF10: with MF3 also on the GENDF tape,
        # ERRORR gives zero productions
        cards.append("10/")
    # reactions of the GENDF tape of the user, if not already there
    if njoy_input_options['GENDF']:
        for card in njoy_input_options['GENDF_REACTIONS']:
            if card not in cards:
                cards.append(card)
    return cards


def write_groupr(f, njoy_input_options: Dict, npend: int, tempr: float,
                 reactions: List[str]):
    """
    Write a GROUPR input (one temperature, the sig0 values of the
    options) for the reaction cards given (card 9, e.g. "3/", "6/").
    """

    mat = njoy_input_options['MAT']
    sym = njoy_input_options['SYM']
    lib = njoy_input_options['LIB']
    MFCOV = njoy_input_options['MFCOV']
    igngr = groupr_group_structure(njoy_input_options)
    sig0 = njoy_input_options['SIG0']

    # Legendre order of the transfer matrices
    lord = 1
    if njoy_input_options['GENDF']:
        lord = njoy_input_options['LORD']
    if MFCOV == 34:
        lord = max(lord, njoy_input_options['LEGORD'])

    f.write("groupr /\n")
    # card 1: nendf npend ngout1 ngout2
    f.write(f"{UNIT_ENDF_BIN} {npend} 0 {UNIT_GENDF} /\n")
    # card 2: matb ign igg iwt lord ntemp nsigz iprint
    f.write(
        f"{mat} {igngr} 0 {njoy_input_options['IWT']} "
        f"{lord} 1 {len(sig0)} 1 /\n"
    )
    # card 3: title
    f.write(f"'GENDF : {sym} from {lib} MAT={mat}'/\n")
    # card 4: temperature
    f.write(f"{tempr} /\n")
    # card 5: sigma zero values
    f.write(" ".join(f"{x}" for x in sig0) + " /\n")
    # card 6: user group bounds
    if igngr == 1:
        write_group_bounds(f, njoy_input_options['EG'])
    # card 9: reactions
    for card in reactions:
        f.write(card + "\n")
    f.write("0/\n")
    f.write("0/\n")


def create_njoy_input_file(njoy_input_options: Dict) -> Path:
    """
    Create the NJOY input file njoy.inp in the working directory
    according to the specified input options
    """

    njoyinp = build_path(njoy_input_options['WRKDIR'], "njoy.inp")

    sym = njoy_input_options['SYM']
    lib = njoy_input_options['LIB']
    mat = njoy_input_options['MAT']
    tol = njoy_input_options['TOL']
    MFCOV = njoy_input_options['MFCOV']

    with open(njoyinp, "w", encoding="utf-8") as f:

        # moder input: ENDF tape to binary
        f.write("moder /\n")
        f.write(f"{UNIT_ENDF} {UNIT_ENDF_BIN} /\n")

        # reconr input
        f.write("reconr /\n")
        f.write(f"{UNIT_ENDF_BIN} {UNIT_PENDF} /\n")
        f.write(f"'PENDF : {sym} from {lib} MAT={mat}'/\n")
        f.write(f"{mat} 2 /\n")
        f.write(f"{tol} {njoy_input_options['TEMP0']} {tol} /\n")
        f.write(f"'{sym} from {lib} MAT={mat}'/\n")
        f.write("'processed by NJOY'/\n")
        f.write("0/\n")

        # broadr calculation if TEMP0 < TEMP
        is_broaden = njoy_input_options['TEMP0'] < njoy_input_options['TEMP']
        if is_broaden:
            npend = UNIT_BROADR
            tempr = njoy_input_options['TEMP']
            f.write("broadr /\n")
            f.write(f"{UNIT_ENDF_BIN} {UNIT_PENDF} {npend} /\n")
            f.write(f"{mat} 1 0 0 {njoy_input_options['TEMP0']} /\n")
            f.write(f"{tol} 0. {tol} /\n")
            f.write(f"{tempr} /\n")
            f.write("0/\n")
        else:
            npend = UNIT_PENDF
            tempr = njoy_input_options['TEMP0']

        ngpr = 0
        if MFCOV != 0:

            # groupr calculation for MF31 (optional), MF34, MF35, MF40;
            # not for MF34 with il0=2, whose two errorr runs take the
            # averages from the pendf tape (ERRORR needs ngout=0)
            needs_groupr = MFCOV in (34, 35, 40)
            if MFCOV == 31 and njoy_input_options['GROUPR_NUBAR']:
                needs_groupr = True
            if MFCOV == 34 and njoy_input_options['IL0'] == 2:
                needs_groupr = False
            if needs_groupr:
                ngpr = UNIT_GENDF
                write_groupr(f, njoy_input_options, npend, tempr,
                             covariance_reactions(njoy_input_options))

            # errorr input
            il0 = njoy_input_options['IL0'] if MFCOV == 34 else 0
            irel = njoy_input_options['IREL']
            if MFCOV == 34 and il0 == 2:
                # first run: MF33 on the union grid of MF33 and MF34
                write_errorr(
                    f, njoy_input_options, npend, 0, UNIT_COV_NIN, 0,
                    33, 2, irel, tempr
                )
                # second run: MF34 with the first tape on nin
                write_errorr(
                    f, njoy_input_options, npend, 0, UNIT_COV,
                    UNIT_COV_NIN, 34, 2, irel, tempr
                )
            else:
                write_errorr(
                    f, njoy_input_options, npend, ngpr, UNIT_COV, 0,
                    MFCOV, il0, irel, tempr
                )

            # covr and viewr: plots of the covariances
            if njoy_input_options['PLOTS']:
                f.write("covr /\n")
                f.write(f"{UNIT_COV} 0 {UNIT_COVR_PLOT} /\n")
                f.write("1 /\n")
                f.write("/\n")
                f.write("/\n")
                f.write(f"{mat} /\n")
                f.write("viewr /\n")
                f.write(f"{UNIT_COVR_PLOT} {UNIT_PS} /\n")

        # GENDF tape asked by the user (not written for the covariances)
        if njoy_input_options['GENDF'] and ngpr == 0:
            ngpr = UNIT_GENDF
            write_groupr(f, njoy_input_options, npend, tempr,
                         njoy_input_options['GENDF_REACTIONS'])

        # binary to ascii conversion using moder
        f.write("moder /\n")
        f.write(f"{UNIT_PENDF} {UNIT_PENDF_ASCII} /\n")
        if is_broaden:
            f.write("moder /\n")
            f.write(f"{UNIT_BROADR} {UNIT_BROADR_ASCII} /\n")
        if ngpr != 0:
            f.write("moder /\n")
            f.write(f"{ngpr} {UNIT_GENDF_ASCII} /\n")
        f.write("stop /\n")

    return njoyinp
