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

"""Access to the NJOY output tapes read with endf-parserpy: pointwise
cross sections (PENDF), group cross sections and transfer matrices
(GENDF of GROUPR and GAMINR) and covariances (ERRORR).

Modules:
  tapes       reading and writing of the tapes, access to the sections
  groups      group structures (bounds, widths, midpoints, lethargy)
  linalg      covariance matrices (std, correlation, relative/absolute,
              block matrices, eigenvalues, nearest SPD matrix)
  tables      printing and writing of vectors, matrices and tables
  njoy_codes  codes of the NJOY input (group structures, weights, ...)
  njoy_input  NJOY input for covariance processing
  files       directory and file operations

The tapes are read with the flavors pendf, errorr, gendf and gamendf of
endf-parserpy; the errorr recipes of the NJOY2016-IAEA/NDS tapes and the
gendf and gamendf recipes need a recent endf-parserpy.
"""
