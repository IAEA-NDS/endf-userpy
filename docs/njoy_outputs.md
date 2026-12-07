# endf_userpy.njoy_outputs — user manual

Access to the NJOY output tapes from Python: pointwise cross sections
(PENDF), group cross sections and transfer matrices (GENDF of GROUPR and
GAMINR) and covariances (ERRORR). The tapes are read and written with
the flavors `pendf`, `errorr`, `gendf` and `gamendf` of endf-parserpy;
the routines of this subpackage turn the dictionaries of the parser into
numpy arrays (vectors over the groups, full matrices) and give tables
and plots of them.

Author: Daniel Lopez Aldama, Consultant – IAEA/NDS.

Requirements: numpy, endf-parserpy with the errorr recipes of the
NJOY2016-IAEA/NDS tapes and the gendf and gamendf recipes (a recent
version); matplotlib only for the plots.

Conventions used in all the modules:

- A **tape** is read as a list of **materials**; a material is the list
  of its **sections** (dictionaries of endf-parserpy) in the order of
  the tape. A PENDF or GENDF tape with several temperatures has one
  material per temperature.
- Groups are numbered from 1 on the tapes (as in NJOY) and from 0 in the
  numpy arrays returned: element `g` of a vector is group `g+1`.
- The group bounds are ascending (NJOY order): `egb[g]` and `egb[g+1]`
  are the bounds of element `g`.
- A section is chosen by MF, MT and, when the MT repeats (products of a
  radionuclide production tape, nuclide productions of GROUPR), by the
  product IZAM.

## Contents

1. [Tapes and sections: `tapes`](#1-tapes-and-sections-tapes)
2. [Group structures: `groups`](#2-group-structures-groups)
3. [Covariance matrices: `linalg`](#3-covariance-matrices-linalg)
4. [Tables: `tables`](#4-tables-tables)
5. [PENDF: `pendf.pointwise` and `pendf.urr`](#5-pendf-pendfpointwise-and-pendfurr)

## 1. Tapes and sections: `tapes`

| Function | Returns |
|---|---|
| `read_tape(path, flavor)` | list of materials (each a list of sections) |
| `read_material(path, flavor, index=0)` | one material |
| `write_tape(materials, path, flavor, overwrite=False)` | writes a tape |
| `create_parser(flavor, select="fastest")` | the endf-parserpy parser |
| `get_section(mat, mf, mt, product=None)` | one section (dictionary) |
| `get_sections(mat, mf, mt)` | all the sections MF/MT |
| `list_mf(mat)`, `list_mt(mat, mf)` | MF and MT numbers |
| `list_products(mat, mf, mt)` | products (IZAM) of the sections MF/MT |
| `has_section(mat, mf, mt)` | True or False |
| `get_material_number(mat)` | MAT |

`flavor` is `"pendf"`, `"errorr"`, `"gendf"` or `"gamendf"`. `select`
chooses the parser of endf-parserpy: `"fastest"` (C++ if available),
`"python"` or `"cpp"`.

Example: the reactions of a covariance tape and of a GENDF tape at two
temperatures.

```python
from endf_userpy.njoy_outputs import tapes

mat = tapes.read_material("h1_e81_lanl30_mf33.errorr", "errorr")
print(tapes.list_mf(mat))          # [1, 3, 33]
print(tapes.list_mt(mat, 33))      # [1, 2, 102]
section = tapes.get_section(mat, 33, 102)
print(section["NK"])               # number of subsections

materials = tapes.read_tape("he4_two_temperatures.gendf", "gendf")
for mat in materials:
    print(tapes.get_section(mat, 1, 451)["TEMPIN"])
```

A section with several products must be chosen by its product:

```python
mat = tapes.read_material("zn_irdff2_mf40.errorr", "errorr")
print(tapes.list_products(mat, 40, 5))      # [290640.0, 290670.0]
cu64 = tapes.get_section(mat, 40, 5, product=290640.0)
```

A material can be changed and written back:

```python
section = tapes.get_section(mat, 3, 1)
section["SIG"][1] = 1.0
tapes.write_tape([mat], "changed.errorr", "errorr", overwrite=True)
```

## 2. Group structures: `groups`

| Function | Returns |
|---|---|
| `dict_to_array(values, size=None)` | numpy array from a parser dictionary `{1: v1, 2: v2, ...}` |
| `to_array(values)` | numpy array from a parser list or dictionary |
| `group_widths(egb)` | energy width of each group |
| `group_lethargy_widths(egb)` | ln(E_high/E_low) of each group |
| `group_midpoints(egb, log=True)` | geometric (or arithmetic) midpoints |
| `find_group(egb, energy)` | index of the group of an energy (-1 outside) |
| `per_unit_lethargy(values, egb)`, `per_unit_energy(values, egb)` | group values divided by the width |
| `count_initial_zeros(C)` | initial zero elements (1D) or rows and columns (2D) |
| `collapse(values, weights, egb_fine, egb_coarse)` | weighted collapse to a coarser structure |

```python
import numpy as np
from endf_userpy.njoy_outputs import groups

egb = np.array([1.0e-5, 0.1, 1.0e3, 2.0e7])
print(groups.group_lethargy_widths(egb))
print(groups.find_group(egb, 14.0e6))      # 2
```

## 3. Covariance matrices: `linalg`

| Function | Returns |
|---|---|
| `std_from_variance(var)` | standard deviations (sqrt of the absolute value) |
| `correlation_matrix(COV, STD, STD1)` | correlations of a block with the std of its rows and columns |
| `correlation_from_covariance(COV)` | correlations of a square covariance matrix |
| `relative_to_absolute(COV, x, x1)`, `absolute_to_relative(COV, x, x1)` | change of form with the mean values of rows and columns |
| `block_matrix(blocks, keys, sizes)` | symmetric matrix from blocks `{(a, b): matrix}` |
| `eigenvalues(C)`, `is_positive_semidefinite(C)` | eigenvalues of the symmetric part, check |
| `nonzero_submatrix(C)` | the rows and columns with a non-zero variance |
| `nearest_spd_matrix(C)` | nearest symmetric positive definite matrix (Higham, 1988) |
| `sandwich(S, COV, S1=None)` | `S COV S1^T`, uncertainty of linear responses |

Example: the relative uncertainty of a one-group response from a
relative covariance matrix and relative sensitivities.

```python
import numpy as np
from endf_userpy.njoy_outputs import linalg

S = np.array([0.2, 0.5, 0.3])
var = linalg.sandwich(S, COV)[0, 0]
print(np.sqrt(var))
```

## 4. Tables: `tables`

| Function | Does |
|---|---|
| `print_vector(v, nline=10, fmt="{:12.5e}")` | prints a vector |
| `print_matrix(a, nline=10, fmt="{:12.5e}")` | prints a matrix |
| `format_table(columns, fmt, width, title)` | text of a table `{name: values}` |
| `write_table(path, columns, ...)` | writes it as plain text |
| `write_csv(path, columns, fmt)` | writes it as CSV |
| `write_matrix(path, a, fmt, row_labels, col_labels)` | writes a matrix |

```python
from endf_userpy.njoy_outputs import tables

tables.write_table("u235_mf3.txt", {"group": g, "E_low": egb[:-1],
                                    "E_high": egb[1:], "sigma": xs})
```

## 5. PENDF: `pendf.pointwise` and `pendf.urr`

The cross sections of a PENDF tape are linearized by RECONR (lin-lin
interpolation between the points).

`pendf.pointwise`

| Function | Returns |
|---|---|
| `get_temperature(mat)`, `get_temperatures(materials)` | temperature(s) in K |
| `select_temperature(materials, temp, tol=0.1)` | the material at a temperature |
| `list_reactions(mat, mf=3)` | MT numbers of the cross sections |
| `get_pointwise_xs(mat, mt, mf=3)` | `(energies, xs)` numpy arrays (eV, barn) |
| `get_reaction_data(mat, mt)` | `{'QM', 'QI', 'LR', 'THRESHOLD'}` |
| `interpolate_xs(energies, xs, points)` | cross section at given energies (0 outside) |
| `union_grid(*grids)` | union of energy grids |
| `group_average(energies, xs, egb, weight="1/e")` | `(sigma_g, flux_g)` group averages and fluxes |
| `sum_reactions(mat, mts)` | `(grid, sum)` of several reactions |

`group_average` integrates on the union grid of the cross section, the
group bounds and the weight, where the cross section is linear: exact
for `weight="1/e"` (analytic), `"const"` and a tabulated weight
`(energies, values)` (Simpson rule, exact for the product of two linear
functions); a Python function `w(E)` is integrated with the Simpson rule
on `nsub` subpanels of each panel. With the 0 K PENDF of H-1 and the
LANL 30 groups, the averages with `"1/e"` agree with GROUPR (iwt=3)
within 1e-6.

```python
from endf_userpy.njoy_outputs import tapes, groups
from endf_userpy.njoy_outputs.pendf import pointwise

pendf = tapes.read_tape("u235.pendf", "pendf")
mat = pointwise.select_temperature(pendf, 293.6)
energies, xs = pointwise.get_pointwise_xs(mat, 18)
print(pointwise.interpolate_xs(energies, xs, 0.0253))

# group averages with a Maxwellian + 1/E weight given as a function
egb = groups.dict_to_array(tapes.get_section(gendf_mat, 1, 451)["EGN"])
sigma_g, flux_g = pointwise.group_average(energies, xs, egb,
                                          weight=my_weight, nsub=8)
```

`pendf.urr`: unresolved resonance range (UNRESR, PURR)

| Function | Returns |
|---|---|
| `has_bondarenko_table(mat)`, `get_bondarenko_table(mat)` | MF2/MT152: `{'TEMP', 'LSSF', 'SIGZ', 'E', 'total', 'elastic', 'fission', 'capture', 'transport'}`, arrays `[NUNR, NSIGZ]` |
| `self_shielding_factors(table, reaction)` | `sigma(E, sigz) / sigma(E, infinite)` |
| `has_probability_tables(mat)`, `get_probability_tables(mat)` | MF2/MT153: `{'TEMP', 'LSSF', 'IINEL', 'IABSO', 'E', 'probability', 'total', 'elastic', 'fission', 'capture', 'heating'}`, arrays `[NUNR, NBIN]` |
| `bondarenko_from_probability_tables(tables, reaction, sigz, bondarenko=None)` | Bondarenko cross sections from the tables (narrow resonance flux) |

With LSSF=1 the probability tables are factors; the cross sections of
the bins are then obtained with the infinite dilution values of MT152
(argument `bondarenko`).

```python
from endf_userpy.njoy_outputs.pendf import urr

table = urr.get_bondarenko_table(mat)
f = urr.self_shielding_factors(table, "capture")
pt = urr.get_probability_tables(mat)
check = urr.bondarenko_from_probability_tables(pt, "capture",
                                               table["SIGZ"], table)
```
