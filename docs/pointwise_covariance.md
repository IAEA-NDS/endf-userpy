# Pointwise covariances in endf-userpy (design proposal)

Status: proposal for discussion (D. Lopez Aldama, G. Schnabel). Branch
`feature_pointwise_cov`.

## 1. Goal

A user without NJOY reads the covariance matrix of an evaluation **pointwise**,
on the energies of his choice, **without any averaging**, and gets it in a
curated (checked) form that he can use as it is or condense to any group
structure, through the usual `endf_userpy` API.

The covariance data of ENDF-6 are given on evaluator energy intervals with a
constant (relative or absolute) covariance in each interval (MF33), or as
parameter covariances (MF32). Processing codes average them over groups with a
weighting flux. Here the covariance of an interval is associated with the
pointwise values inside the interval; nothing is averaged unless the user asks
for a group structure.

The work follows the layering of the two packages:

- **endf-parserpy** reads MF32, MF33 (and MF30) literally with its recipes and
  writes ENDF-6 files; it does not interpret.
- **endf-userpy** takes the parsed `endf_dict`, interprets only what the
  ENDF-6 manual defines and offers, through its public API, the curated
  covariance data (factors, pointwise and condensed matrices, checks).
- **Higher-level functions** can later be built on these curated data (for
  example uncertainty propagation to responses, sampling, plots, comparisons
  between evaluations), without going back to the ENDF-6 records.

## 2. Principles

1. **No interpretation beyond the format document.** endf-parserpy reads the
   records literally. endf-userpy interprets them only where the ENDF-6 manual
   describes the meaning explicitly or implicitly (as for the rest of the
   package). Where the manual is silent (for example, how a lumped covariance
   is shared among its constituents) nothing is assumed: the data are kept as
   given and flagged.
2. **Reuse what exists.** Cross sections, including the MF2 resonance
   contribution, come from `get_reaction_xs`; MF2 reconstruction and its
   backends (numpy, numba, JAX) from `mfsec_interpretation`; matrix algebra
   from `njoy_outputs/linalg.py`.
3. **API rules of CONTRIBUTING.md.** Public functions take `endf_dict` first and
   the rest by keyword; dataclasses carry data only; pure functions elsewhere.
4. **Modular and layered.** Each layer is usable and testable alone. A file
   without MF32 simply has no MF32 part.

## 3. Representation

Every covariance of the file is written in the same form,

$$\mathrm{Cov}\left[x(E),\,y(E')\right]=\sum_{k}\sum_{l}A_x(E,k)\,C_{kl}\,A_y(E',l),
\qquad\text{i.e.}\qquad \mathbf{Cov}=\mathbf{A}\,\mathbf{C}\,\mathbf{A}^{T},$$

with

- $\mathbf{C}$: covariance of "basis variables", the evaluator information unchanged;
- $\mathbf{A}$: sparse matrix giving the effect of each basis variable on the quantity
  at each energy point.

| Source | Basis variables | A_x(E, k) | C |
|---|---|---|---|
| MF33 LB=1,2,5,6 (relative) | one multiplicative factor per evaluator interval | $\sigma_x(E)$ if $E$ in interval $k$, else 0 | relative covariance $F$ (joint, with the LB=6 cross blocks) |
| MF33 LB=0 (absolute) | one additive term per interval | 1 if $E$ in interval $k$, else 0 | absolute covariance |
| MF33 NC derived (LTY=0, e.g. MT1, MT4) | as the components | sum of the components' rows (as defined in the manual) | as the components |
| MF33 lumped (MT851-870) | intervals of the lumped reaction | $\sigma_L(E)$ in interval $k$, $\sigma_L=\sum_i\sigma_i$ pointwise | relative covariance of the lumped reaction; **not** shared among the constituents |
| MF32 | resonance parameters $p$ | $\partial\sigma_x(E)/\partial p$ (JAX autodiff, or finite differences) | $C_p$ |
| MF33 LB=8 | none (depends on the integration width by definition) | kept as a separate variance-density term, applied only when a grid is chosen | - |

ENDF-6 gives no MF32-MF33 correlations, so $\mathbf{C}$ is block diagonal between the two
parts:

$$\mathbf{A}=\left[\mathbf{A}_{33}\;\middle|\;\mathbf{A}_{32}\right],\qquad
\mathbf{C}=\begin{pmatrix}\mathbf{C}_{33}&0\\0&\mathbf{C}_{p}\end{pmatrix}.$$

Properties:

- The pointwise matrix on any energies is a row selection of $\mathbf{A}$; a group
  structure with weights $\mathbf{W}$ gives
  $$\mathbf{Cov}_G=(\mathbf{W}\mathbf{A})\,\mathbf{C}\,(\mathbf{W}\mathbf{A})^{T}.$$
  NJOY multigroup covariances are one case ($\mathbf{W}$ built with flux $\times\,\sigma$).
- Collapsing the pointwise matrix back to the evaluator grid recovers the
  evaluator covariance (ENDF-6 manual, chapter 29).
- Positive semi-definiteness of the pointwise matrix is decided by $\mathbf{C}$ restricted
  to the range of $\mathbf{A}$: with $\mathbf{A}=\mathbf{Q}\mathbf{R}$,
  $$\mathbf{A}\mathbf{C}\mathbf{A}^{T}=\mathbf{Q}\left(\mathbf{R}\mathbf{C}\mathbf{R}^{T}\right)\mathbf{Q}^{T},$$
  so the eigenvalues of the small matrix $\mathbf{R}\mathbf{C}\mathbf{R}^{T}$ decide. Two
  reports: eigenvalues of $\mathbf{C}$ (the evaluation as given) and effective eigenvalues
  (what the user sees; modes in intervals where $\sigma=0$ do not count).
  Eigenvalue analysis is the procedure recommended by the manual (30.3.3).

## 4. Relation to MF30

MF30 is the ENDF-6 form of $\mathbf{A}\mathbf{C}\mathbf{A}^{T}$: MT=2 holds the relative parameter
covariance, MT ≥ 11 the sensitivities
$$\sigma_i'=\frac{\partial\sigma}{\partial\ln\alpha_i}=\alpha_i\frac{\partial\sigma}{\partial\alpha_i}$$
in the format of the referenced section (for cross sections a TAB1 like MF3, on its own grid). The
MF33 intervals and the MF32 parameters map onto MF30 parameters (MF33 relative:
multiplicative factor per interval; MF33 absolute: additive term with unit
sensitivity). Lumped reactions do not map (MF30 references real MTs), and
parameters with value zero have no relative covariance; both are flagged.

endf-parserpy has the MF30 MT=1 and MT=2 recipes; MT>=11 (format depending on
the directory entries MFSEN/MTSEN) is still to be written. An MF30 export is
therefore the last layer.

## 5. Layers and modules

| Layer | Module (proposal) | Content |
|---|---|---|
| 1 | `mf33_interpretation.py` (in `mfsec_interpretation`) | MF33 -> blocks on the evaluator grids (LB types, NC derivations, lumped definitions), literal, no sigma |
| 2 | `mf32_interpretation.py` (in `mfsec_interpretation`) | MF32 -> parameter list and $C_p$, mapped onto the MF2 parameters; sensitivities through the existing MF2 reconstruction (JAX where available, finite differences otherwise) |
| 3 | `quantities_cov.py` (public) | assembly of A and C; pointwise and collapsed matrices |
| 4 | checks | symmetry, relative/absolute consistency, \|r\| > 1, eigenvalues of C and effective ones (reusing `linalg.py`) |
| 5 | MF30 export | after the parserpy recipes for MT>=11 |

## 6. Public API (proposal)

    get_covariance_factors(endf_dict, reactions, energies_in, *, options=None)
        -> CovarianceFactors (dataclass: energies, reactions, A (sparse), C,
           basis labels, lumped/LB=8 flags)

    get_pointwise_covariance(endf_dict, reactions, energies_in, *,
                             relative=False, options=None)
        -> dense blocks {(reaction1, reaction2): matrix}

    get_group_covariance(endf_dict, reactions, group_bounds, *,
                         weight=None, relative=True, options=None)
        -> condensed blocks (weight = user flux; default flat)

    get_covariance_eigenvalues(endf_dict, reactions, *, effective=True,
                               options=None)
        -> eigenvalues and report

`reactions` uses the reaction strings of the package (`"(n,g)"`, ...).
Options reuse `RunOptions` (backend, resonance handling) plus a derivative
method for MF32 (`'jax'` or `'finite_difference'`).

## 7. Curated output

The factors (A, C, labels, checks report) can be saved with numpy (`.npz`, no
new dependency) and, later, exported to MF30. "Curated" means: built only from
what the manual defines, with the checks of layer 4 attached.

## 8. Tests

- Synthetic dicts for each LB type, NC derivation and lumped definition.
- ENDF/B-VIII.0 U-238 MF33 excerpt (113 union points, known cross-block
  \|r\| > 1): pointwise values equal to the file F in each interval; collapse
  to the evaluator grid recovers F; joint eigenvalues report the negative modes.
- Comparison with NJOY ERRORR on the union grid with a flat flux (relative MF33
  must be identical).

## 9. Open points

1. Names of modules and functions.
2. Location of the generic matrix functions (`njoy_outputs/linalg.py` or
   `primitives`).
3. Serialization format (`.npz`, HDF5) besides MF30.
4. LB=8 treatment.
5. MF32 parameters with value zero; MF32 URR (LRU=2) sensitivities.
6. Default derivative method; the general R-matrix (KRM=4) with JAX.
7. MF30 MT>=11 recipes in endf-parserpy.
