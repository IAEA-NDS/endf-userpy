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

"""Reading, writing and access to the sections of NJOY output tapes
with endf-parserpy (flavors pendf, errorr, gendf and gamendf).

A tape is read as a list of materials; a material is the list of its
sections, in the order of the tape (endf-parserpy, material_form="list"):

    materials = read_tape("u235.errorr", "errorr")
    mat = materials[0]
    section = get_section(mat, 33, 18)

The list form keeps sections that repeat the MT number: the products of
a radionuclide production tape of ERRORR (MF3 and MF40, told apart by
IZAM) and the nuclide productions of GROUPR (MF3, IZAM), and the order
of GROUPR, which does not write the sections in MF/MT order. A PENDF
or GENDF tape with several temperatures has one material per
temperature.
"""

from typing import Dict, List, Optional

from endf_parserpy import EndfParserFactory
from endf_parserpy import parse_tape_file
from endf_parserpy import write_tape_file


# flavors of the NJOY output tapes
FLAVORS = ("pendf", "errorr", "gendf", "gamendf")


def create_parser(flavor: str, select: str = "fastest"):
    """
    Create an endf-parserpy parser for an NJOY output tape.
      flavor : "pendf", "errorr", "gendf" or "gamendf"
      select : "fastest" (C++ if available), "python" or "cpp"
    """

    if flavor not in FLAVORS:
        raise ValueError(f"Unknown flavor of NJOY output tape: {flavor}")
    # NJOY output tapes may have no tape identification record
    parser = EndfParserFactory.create(
        select=select,
        endf_format=flavor,
        ignore_missing_tpid=True,
        material_form="list",
    )
    return parser


def read_tape(path, flavor: str, select: str = "fastest") -> List[List[Dict]]:
    """
    Read an NJOY output tape: list of materials, each one the list of
    its sections in the order of the tape.
    """

    parser = create_parser(flavor, select)
    materials = parse_tape_file(path, parser=parser)
    return materials


def read_material(
    path, flavor: str, index: int = 0, select: str = "fastest"
) -> List[Dict]:
    """
    Read one material of an NJOY output tape (the first by default;
    on a GENDF tape with several temperatures, one per temperature).
    """

    materials = read_tape(path, flavor, select)
    if index >= len(materials):
        raise IndexError(
            f"The tape has {len(materials)} materials, index {index} asked"
        )
    return materials[index]


def write_tape(
    materials: List[List[Dict]], path, flavor: str,
    overwrite: bool = False, select: str = "fastest"
):
    """
    Write a list of materials (each one a list of sections) as an NJOY
    output tape.
    """

    parser = create_parser(flavor, select)
    write_tape_file(materials, path, parser=parser, overwrite=overwrite)


def get_sections(mat: List[Dict], mf: int, mt: int) -> List[Dict]:
    """
    All the sections MF/MT of a material (several for the products of
    a reaction), in the order of the tape.
    """

    sections = []
    for section in mat:
        if section['MF'] == mf and section['MT'] == mt:
            sections.append(section)
    return sections


def get_product(section: Dict) -> float:
    """
    Product of a section (IZAM: ZA*10+LFS, ZZZAAA.SSS or -1 for
    fission products; 0.0 for a cross section without product).
    """

    return section.get('IZAM', 0.0)


def get_section(
    mat: List[Dict], mf: int, mt: int, product: Optional[float] = None
) -> Dict:
    """
    One section MF/MT of a material.
      product : IZAM of the product, needed if the MT repeats
                (radionuclide or nuclide production)
    """

    sections = get_sections(mat, mf, mt)
    if len(sections) == 0:
        raise KeyError(f"Section MF{mf}/MT{mt} not found")

    # only one section: the product is not needed
    if product is None:
        if len(sections) > 1:
            products = [get_product(s) for s in sections]
            raise KeyError(
                f"MF{mf}/MT{mt} has {len(sections)} sections, "
                f"give the product (IZAM): {products}"
            )
        return sections[0]

    # the section of the product
    for section in sections:
        if abs(get_product(section) - product) < 1.0e-6:
            return section
    raise KeyError(f"MF{mf}/MT{mt} has no product IZAM={product}")


def list_mf(mat: List[Dict]) -> List[int]:
    """
    MF numbers of a material, in ascending order (without MF0).
    """

    mfs = []
    for section in mat:
        mf = section['MF']
        if mf != 0 and mf not in mfs:
            mfs.append(mf)
    return sorted(mfs)


def list_mt(mat: List[Dict], mf: int) -> List[int]:
    """
    MT numbers of one MF of a material, in ascending order
    (an MT given for several products appears once).
    """

    mts = []
    for section in mat:
        if section['MF'] == mf and section['MT'] not in mts:
            mts.append(section['MT'])
    return sorted(mts)


def list_products(mat: List[Dict], mf: int, mt: int) -> List[float]:
    """
    Products (IZAM) of the sections MF/MT of a material,
    in the order of the tape.
    """

    products = []
    for section in get_sections(mat, mf, mt):
        products.append(get_product(section))
    return products


def has_section(mat: List[Dict], mf: int, mt: int) -> bool:
    """
    True if the material has a section MF/MT.
    """

    return len(get_sections(mat, mf, mt)) > 0


def get_material_number(mat: List[Dict]) -> int:
    """
    MAT number of a material.
    """

    for section in mat:
        if section['MF'] != 0:
            return section['MAT']
    raise KeyError("The material has no sections")
