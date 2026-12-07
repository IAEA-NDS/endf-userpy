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

"""Tests of endf_userpy.njoy_outputs with the tapes of
tests/data/njoy_outputs:

- reading and writing of the four flavors (pendf, errorr, gendf,
  gamendf), sections chosen by product, several temperatures;
- group structures and covariance algebra;
- PENDF: group averages against GROUPR, URR tables;
- ERRORR: full matrices, std, correlations, MF33, MF34 (il0=2), MF35
  zero sum, MF40 products;
- angular distributions: the two ways of propagating the covariances;
- GENDF: transfer matrices against MF3, spectra;
- NJOY input (written, not run);
- plots (without display).

The tests are skipped if the installed endf-parserpy has no errorr
recipes of the NJOY2016-IAEA/NDS tapes or no gendf and gamendf recipes
of the user flavors.
"""

from pathlib import Path

import numpy as np
import pytest


DATA = Path(__file__).parent / "data" / "njoy_outputs"
ENDF_H1 = Path(__file__).parent / "data" / "n-001_H_001.endf"


def _flavors_available():
    """
    True if endf-parserpy has the flavors and the tape functions used.
    """

    try:
        from endf_parserpy import EndfParserFactory
        from endf_parserpy import parse_tape_file  # noqa: F401
        for flavor in ("pendf", "errorr", "gendf", "gamendf"):
            EndfParserFactory.create(select="python", endf_format=flavor)
        from endf_parserpy.endf_recipes.errorr import endf_recipe_mf1_mt451
        return "ITAPE" in endf_recipe_mf1_mt451.ENDF_RECIPE_MF1_MT451
    except Exception:
        return False


pytestmark = [
    pytest.mark.skipif(not _flavors_available(),
                       reason="endf-parserpy without the NJOY output "
                              "flavors (errorr, gendf, gamendf)"),
    pytest.mark.filterwarnings("ignore::UserWarning"),
]


def _read(name, flavor):
    from endf_userpy.njoy_outputs import tapes
    return tapes.read_material(DATA / name, flavor, select="python")


###############################################################################
# tapes
###############################################################################

@pytest.mark.parametrize("name, flavor", [
    ("h1_e81.pendf", "pendf"),
    ("h1_e81_lanl30_mf33.errorr", "errorr"),
    ("zn_irdff2_mf40.errorr", "errorr"),
    ("h1_e81_lanl30.gendf", "gendf"),
    ("he4_two_temperatures.gendf", "gendf"),
    ("h1_gaminr.gam", "gamendf"),
])
def test_write_and_read_again(tmp_path, name, flavor):
    from endf_userpy.njoy_outputs import tapes
    materials = tapes.read_tape(DATA / name, flavor, select="python")
    path = tmp_path / name
    tapes.write_tape(materials, path, flavor, select="python")
    again = tapes.read_tape(path, flavor, select="python")
    assert len(again) == len(materials)
    for m1, m2 in zip(materials, again):
        assert [(s['MF'], s['MT']) for s in m1] == \
            [(s['MF'], s['MT']) for s in m2]


def test_sections_and_products():
    from endf_userpy.njoy_outputs import tapes
    mat = _read("zn_irdff2_mf40.errorr", "errorr")
    assert tapes.list_mf(mat) == [1, 3, 40]
    assert tapes.list_products(mat, 40, 5) == [290640.0, 290670.0]
    with pytest.raises(KeyError, match="give the product"):
        tapes.get_section(mat, 40, 5)
    section = tapes.get_section(mat, 40, 5, product=290670.0)
    assert section['IZAP'] == 29067
    assert tapes.get_material_number(mat) == section['MAT']


###############################################################################
# groups and linalg
###############################################################################

def test_groups():
    from endf_userpy.njoy_outputs import groups
    egb = np.array([1.0e-5, 1.0, 10.0, 100.0])
    assert np.allclose(groups.group_lethargy_widths(egb)[1:],
                       np.log(10.0))
    assert groups.find_group(egb, 10.0) == 2
    assert groups.find_group(egb, 100.0) == 2
    assert groups.find_group(egb, 1.0e3) == -1
    fine = np.array([1.0e-5, 1.0, 10.0, 100.0])
    coarse = np.array([1.0e-5, 10.0, 100.0])
    collapsed = groups.collapse(np.array([1.0, 3.0, 5.0]),
                                np.array([1.0, 1.0, 2.0]), fine, coarse)
    assert np.allclose(collapsed, [2.0, 5.0])
    assert groups.count_initial_zeros(np.array([0.0, 0.0, 1.0])) == 2


def test_linalg():
    from endf_userpy.njoy_outputs import linalg
    C = np.array([[4.0, 1.0], [1.0, 1.0]])
    R = linalg.correlation_from_covariance(C)
    assert np.allclose(R, [[1.0, 0.5], [0.5, 1.0]])
    x = np.array([2.0, 3.0])
    A = linalg.relative_to_absolute(C, x, x)
    assert np.allclose(linalg.absolute_to_relative(A, x, x), C)
    B = linalg.block_matrix({(1, 1): np.eye(2), (1, 2): np.ones((2, 1))},
                            [1, 2], [2, 1])
    assert np.allclose(B, B.T)
    bad = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert not linalg.is_positive_semidefinite(bad)
    assert linalg.is_positive_semidefinite(linalg.nearest_spd_matrix(bad))
    assert np.isclose(linalg.sandwich(np.array([1.0, 1.0]), C)[0, 0], 7.0)


###############################################################################
# PENDF
###############################################################################

@pytest.mark.parametrize("mt", [1, 2, 102])
def test_pendf_group_average_equals_groupr(mt):
    from endf_userpy.njoy_outputs.pendf import pointwise
    from endf_userpy.njoy_outputs.gendf import header, vectors
    pendf = _read("h1_e81.pendf", "pendf")
    gendf = _read("h1_e81_lanl30.gendf", "gendf")
    egb = header.get_neutron_groups(gendf)
    energies, xs = pointwise.get_pointwise_xs(pendf, mt)
    sigma, flux = pointwise.group_average(energies, xs, egb, "1/e")
    reference = vectors.get_cross_section(gendf, mt)
    assert np.allclose(sigma, reference, rtol=1.0e-5)
    # a weight given as a function gives the same
    sigma_f, flux_f = pointwise.group_average(energies, xs, egb,
                                              lambda e: 1.0 / e, nsub=8)
    assert np.allclose(sigma_f, sigma, rtol=1.0e-5)


def test_pendf_urr():
    from endf_userpy.njoy_outputs.pendf import urr
    mat = _read("zn64_urr.pendf", "pendf")
    table = urr.get_bondarenko_table(mat)
    assert table['total'].shape == (len(table['E']), len(table['SIGZ']))
    assert np.allclose(urr.self_shielding_factors(table, "total")[:, 0], 1)
    pt = urr.get_probability_tables(mat)
    assert np.allclose(np.sum(pt['probability'], axis=1), 1.0, atol=1e-5)
    check = urr.bondarenko_from_probability_tables(pt, "total",
                                                   table['SIGZ'], table)
    assert np.allclose(check, table['total'], rtol=2.0e-3)


###############################################################################
# ERRORR
###############################################################################

def test_errorr_mf33():
    from endf_userpy.njoy_outputs import linalg
    from endf_userpy.njoy_outputs.errorr import header, mf33, subsections
    mat = _read("h1_e81_lanl30_mf33.errorr", "errorr")
    assert header.get_tape_kind(mat) == -11
    assert header.is_relative_cov(mat)
    assert mf33.get_MF33_MT_reactions_list(mat) == [1, 2, 102]
    # the rows of a subsection and back
    sub = mf33.get_subsection_alias(mat, 2, (0, 2))
    cov = subsections.subsection_to_matrix(sub)
    rows = subsections.matrix_to_subsection_rows(cov)
    assert np.allclose(subsections.subsection_to_matrix(rows), cov)
    # correlations: 1 on the diagonal where the variance is not 0
    corr = mf33.get_correlations(mat, 102, 102)
    diag = np.diag(corr)
    assert np.allclose(diag[diag != 0.0], 1.0)
    assert np.allclose(corr, mf33.get_subsection_correlations(mat, 102, 102))
    # block matrix of all the reactions
    C = mf33.get_covariance_matrix(mat, [1, 2, 102])
    assert C.shape == (90, 90)
    assert np.allclose(C, C.T)
    assert linalg.is_positive_semidefinite(C)
    # absolute std = relative std times the cross section
    from endf_userpy.njoy_outputs.errorr import averages
    xs = averages.get_averaged_cross_section(mat, 2)
    assert np.allclose(mf33.get_std(mat, 2, absolute=True),
                       mf33.get_std(mat, 2) * xs)


def test_errorr_mf31():
    from endf_userpy.njoy_outputs.errorr import averages, mf33
    mat = _read("u235_e80_mf31.errorr", "errorr")
    assert mf33.get_MF33_MT_reactions_list(mat) == [452, 455, 456]
    nu = averages.get_nubar(mat, 452)
    assert np.all((nu > 2.0) & (nu < 6.0))


def test_errorr_mf34_il0_2():
    from endf_userpy.njoy_outputs.errorr import averages, mf34
    mat = _read("u235_e80_mf34_legord2_il0_2.errorr", "errorr")
    assert mf34.get_MF34_MT_list(mat) == [251, 291, 295]
    assert mf34.get_orders_list(mat, 291) == \
        [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    orders, moments = averages.get_legendre_moments(mat, 291)
    assert orders == [0, 1, 2]
    assert np.allclose(moments[0], 1.0)
    # MT251 is the (1,1) block of MT291
    assert np.allclose(mf34.get_block_cov(mat, 251, 1, 1),
                       mf34.get_block_cov(mat, 291, 1, 1))
    # a block (L1, L) is the transpose of (L, L1)
    assert np.allclose(mf34.get_block_cov(mat, 291, 2, 1),
                       mf34.get_block_cov(mat, 291, 1, 2).T)
    orders, C = mf34.get_full_matrix(mat, 295)
    assert C.shape == (90, 90)
    assert np.allclose(C, C.T)


def test_errorr_mf35():
    from endf_userpy.njoy_outputs.errorr import header, averages, mf35
    mat = _read("u235_e80_mf35.errorr", "errorr")
    assert header.get_tape_kind(mat) == -12
    assert np.isclose(np.sum(averages.get_fission_spectrum(mat)), 1.0,
                      atol=1.0e-6)
    assert averages.get_efmean(mat) == 2.0e6
    assert np.max(np.abs(mf35.zero_sum_check(mat))) < 1.0e-3


def test_errorr_mf40():
    from endf_userpy.njoy_outputs.errorr import header, averages, mf40
    mat = _read("zn_irdff2_mf40.errorr", "errorr")
    assert header.get_tape_kind(mat) == -14
    products = mf40.get_MF40_products(mat, 5)
    assert [mf40.get_product_name(p) for p in products] == \
        ["ZA=29064 LFS=0", "ZA=29067 LFS=0"]
    for p in products:
        xs = averages.get_averaged_cross_section(mat, 5, p)
        std = mf40.get_product_std(mat, 5, p, absolute=True)
        assert xs.shape == std.shape
        assert np.all(std >= 0.0)
    assert averages.get_product_data(mat, 5, 290670.0)['IZAP'] == 29067


###############################################################################
# angular distributions
###############################################################################

def test_angular_two_ways():
    from endf_userpy.njoy_outputs import angular
    from endf_userpy.njoy_outputs.errorr import averages, mf34
    mat = _read("u235_e80_mf34_legord2_il0_2.errorr", "errorr")
    # components sigma*a_l (MT295): exact
    orders, s = averages.get_legendre_moments(mat, 295)
    orders_c, Ms = mf34.get_full_matrix(mat, 295)
    C_s = angular.order_blocks_to_array(orders_c, Ms)
    mu = np.linspace(-1.0, 1.0, 21)
    sig_mu, C_mu = angular.angular_xs_from_components(mu, s.T, C_s)
    sigma = s[0]
    assert np.allclose(angular.integrate_over_cosine(mu, sig_mu), sigma)
    # sigma, a_l and their covariances (MT291, first order)
    orders_a, a = averages.get_legendre_moments(mat, 291)
    A = angular.moments_with_a0(orders_a, a)
    orders_c, Ma = mf34.get_full_matrix(mat, 291)
    CA = angular.order_blocks_to_array(orders_c, Ma)
    ng = len(sigma)
    C_sigma = np.outer(sigma, sigma) * CA[:, :, 0, 0]
    C_sa = np.zeros((ng, ng, 3))
    for l in (1, 2):
        C_sa[:, :, l] = sigma[:, np.newaxis] * CA[:, :, 0, l]
    C_a = CA.copy()
    C_a[:, :, 0, :] = 0.0
    C_a[:, :, :, 0] = 0.0
    sig_mu2, C_mu2 = angular.angular_xs_and_covariance(mu, sigma, A, C_sigma,
                                                      C_a, C_sa)
    assert np.allclose(sig_mu2, sig_mu, rtol=1.0e-6)
    assert np.allclose(C_mu2, C_mu2.transpose(2, 3, 0, 1))
    std1 = angular.angular_std(C_mu)
    std2 = angular.angular_std(C_mu2)
    large = std1 > 1.0e-3 * std1.max()
    assert np.median(np.abs(std2[large] / std1[large] - 1.0)) < 1.0e-3


###############################################################################
# GENDF
###############################################################################

def test_gendf_elastic_matrix():
    from endf_userpy.njoy_outputs.gendf import header, vectors, matrices
    mat = _read("h1_e81_lanl30.gendf", "gendf")
    assert header.get_number_of_groups(mat) == 30
    P0 = matrices.get_transfer_matrix(mat, 2, il=0)
    P1 = matrices.get_transfer_matrix(mat, 2, il=1)
    xs = vectors.get_cross_section(mat, 2)
    assert np.allclose(matrices.production_cross_section(P0), xs,
                       rtol=1.0e-5)
    assert np.allclose(matrices.mean_cosine(P0, P1),
                       vectors.get_ratio(mat, 251), atol=1.0e-5)
    assert np.allclose(vectors.check_sum(mat, 1, [2, 102]), 0.0,
                       atol=1.0e-5)


def test_gendf_spectra():
    from endf_userpy.njoy_outputs.gendf import matrices, spectra
    mat = _read("u233_mf5_spectra.gendf", "gendf")
    chi = spectra.get_chi(mat)
    assert np.isclose(np.sum(chi), 1.0, atol=1.0e-5)
    flux = matrices.get_matrix_flux(mat, 18, 6)
    assert np.allclose(spectra.chi_from_matrix(mat, flux), chi, atol=1e-5)
    lam, chid = spectra.get_delayed_spectra(mat)
    fractions, family = spectra.delayed_family_fractions(chid)
    assert np.isclose(np.sum(fractions), 1.0, atol=1.0e-5)
    assert np.allclose(np.sum(family, axis=1), 1.0)


def test_gendf_constant_spectrum_rows():
    from endf_userpy.njoy_outputs.gendf import matrices
    mat = _read("u238_special_records.gendf", "gendf")
    M = matrices.get_transfer_matrix(mat, 18, 16)
    # MF16/MT18 has only production records times the spectrum
    assert M.shape[1] == matrices.number_of_secondary_groups(mat, 16)
    assert np.any(M > 0.0)


def test_gendf_temperatures_and_products():
    from endf_userpy.njoy_outputs import tapes
    from endf_userpy.njoy_outputs.gendf import header, vectors
    materials = tapes.read_tape(DATA / "he4_two_temperatures.gendf",
                                "gendf", select="python")
    assert header.get_temperatures(materials) == [293.6, 600.0]
    mat = header.select_temperature(materials, 600.0)
    assert header.get_temperature(mat) == 600.0
    am = _read("am241_nuclide_production.gendf", "gendf")
    products = vectors.get_products(am, 102)
    assert len(products) == 3
    xs = vectors.get_cross_section(am, 102, product=products[1])
    assert np.any(xs > 0.0)


def test_gamendf():
    from endf_userpy.njoy_outputs.gendf import header, photoatomic
    mat = _read("h1_gaminr.gam", "gamendf")
    ng = header.get_number_of_groups(mat)
    assert photoatomic.get_MT_list(mat, 23) == [501, 504, 525]
    assert photoatomic.get_cross_section(mat, 501).shape == (ng,)
    assert photoatomic.get_transfer_matrix(mat, 504).shape == (ng, ng)


###############################################################################
# NJOY input
###############################################################################

def _options(tmp_path, **kwargs):
    from endf_parserpy import EndfParserFactory
    from endf_userpy.njoy_outputs import njoy_input
    d_endf = EndfParserFactory.create(select="python").parsefile(ENDF_H1)
    # H-1 has only MF33: the other kinds are taken as present
    d_endf[31] = {}
    d_endf[34] = {}
    d_endf[35] = {}
    d_endf[40] = {}
    return njoy_input.setting_njoy_input_options(
        d_endf, wrk_dir=tmp_path, njoy_path=tmp_path / "njoy", **kwargs)


def _input_text(tmp_path, **kwargs):
    from endf_userpy.njoy_outputs import njoy_input
    options = _options(tmp_path, **kwargs)
    return njoy_input.create_njoy_input_file(options).read_text()


def test_njoy_input_default_is_lanl(tmp_path):
    text = _input_text(tmp_path, e_struct="lanl_30")
    assert "errorr /" in text
    assert "0 33 /" in text
    assert "groupr" not in text


def test_njoy_input_il0_2(tmp_path):
    text = _input_text(tmp_path, mf_cov="out_angle", e_struct="lanl_30",
                       legord=2, il0=2)
    # two errorr runs, both with ngout=0, and no groupr
    assert text.count("errorr /") == 2
    assert "-21 -22 0 39 0 /" in text
    assert "-21 -22 0 40 39 /" in text
    assert "0 33 1 1 1 2000000.0 0.0 0 2 2 /" in text
    assert "0 34 1 2 1 2000000.0 0.0 0 2 2 /" in text
    assert "groupr" not in text


def test_njoy_input_mf40_and_mf35(tmp_path):
    text = _input_text(tmp_path, mf_cov="production", e_struct="lanl_30")
    assert "10/" in text
    assert "3/\n" not in text
    text = _input_text(tmp_path, mf_cov="out_energy", e_struct="lanl_30")
    assert "0 35 1 1 -1 2000000.0 /" in text
    with pytest.raises(ValueError, match="group structure"):
        _options(tmp_path, mf_cov="out_energy")


def test_njoy_input_nubar_without_groupr(tmp_path):
    text = _input_text(tmp_path, mf_cov="nubar", e_struct="lanl_30",
                       groupr_nubar=False)
    assert "groupr" not in text
    assert "0 31 /" in text


###############################################################################
# plots
###############################################################################

def test_plots(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from endf_userpy.njoy_outputs import plotting, linalg
    from endf_userpy.njoy_outputs.errorr import header, averages, mf33, mf34
    mat = _read("h1_e81_lanl30_mf33.errorr", "errorr")
    egb = header.get_cov_energy_grid(mat)
    xs = averages.get_averaged_cross_section(mat, 2)
    figures = []
    for style in plotting.ENERGY_FORMATS:
        figures.append(plotting.plot_with_relative_uncertainty(
            egb, xs, mf33.get_std(mat, 2), std_is_relative=True,
            energy_format=style))
        figures.append(plotting.plot_matrix(
            egb, mf33.get_correlations(mat, 2, 2), energy_format=style))
    C = mf33.get_covariance_matrix(mat, [2, 102])
    figures.append(plotting.plot_block_matrix(
        linalg.correlation_from_covariance(C), ["MT2", "MT102"], [30, 30]))
    figures.append(plotting.plot_eigenvalues(C))
    m34 = _read("u235_e80_mf34_legord2_il0_2.errorr", "errorr")
    orders, moments = averages.get_legendre_moments(m34, 291)
    figures.append(plotting.plot_moments_3d(egb, orders, moments))
    figures.append(plotting.plot_matrix_surface(
        egb, mf34.get_block_correlations(m34, 291, 1, 1)))
    plotting.save_pdf(figures, tmp_path / "plots.pdf")
    assert (tmp_path / "plots.pdf").stat().st_size > 0
    with pytest.raises(ValueError):
        plotting.set_energy_format("other")
    assert plotting.get_energy_format() == "power"


def test_regularization():
    from endf_userpy.njoy_outputs import linalg
    # correlation matrix with a negative eigenvalue (three variables)
    R = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    std = np.array([1.0, 2.0, 3.0])
    C = R * np.outer(std, std)
    assert not linalg.is_positive_semidefinite(C)
    C_reg, report = linalg.regularize_correlations(C)
    assert report['delta'] > 0.0
    assert report['correlations_above_1'] == 0
    assert np.allclose(np.diag(C_reg), np.diag(C))
    assert linalg.is_positive_semidefinite(C_reg)
    # a correlation above 1 is counted, and clipped only on request
    bad = C.copy()
    bad[0, 1] = bad[1, 0] = 3.0
    C2, report2 = linalg.regularize_correlations(bad)
    assert report2['correlations_above_1'] == 1
    C3, report3 = linalg.regularize_correlations(bad, clip=True)
    assert report3['delta'] < report2['delta']
    # blocks and back
    blocks = linalg.split_block_matrix(C_reg, [1, 2], [2, 1])
    assert np.allclose(linalg.block_matrix(blocks, [1, 2], [2, 1]), C_reg)
    assert np.allclose(np.diag(linalg.add_to_diagonal(C, 0.1)),
                       1.1 * np.diag(C))
