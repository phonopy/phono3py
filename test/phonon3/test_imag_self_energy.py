"""Test for imag_free_energy.py."""

from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import pytest
from phonopy.phonon.degeneracy import degenerate_sets

from phono3py import Phono3py
from phono3py._lang import have_c_ext
from phono3py.phonon3.imag_self_energy import (
    ImagSelfEnergy,
    average_by_degeneracy,
)
from phono3py.phonon3.interaction import Interaction
from phono3py.phonon3.triplets import IntegrationWeights, compute_integration_weights


def test_imag_self_energy_at_bands(si_pbesol: Phono3py):
    """Imaginary part of self energy spectrum of Si.

    * at frequencies of band indices.

    """
    si_pbesol.mesh_numbers = [9, 9, 9]
    si_pbesol.init_phph_interaction()
    gammas_ref = [
        [0.00021545, 0.00021545, 0.00084089, 0.04680453, 0.04391903, 0.04391903],
        [0.00382068, 0.00496605, 0.02735089, 0.01380481, 0.04135883, 0.029786],
    ]
    for i, grgp in enumerate((1, 103)):
        ise_params = si_pbesol.run_imag_self_energy(
            [
                si_pbesol.grid.grg2bzg[grgp],
            ],
            [
                300,
            ],
            frequency_points_at_bands=True,
        )
        # print(gammas.ravel())
        np.testing.assert_allclose(
            ise_params.gammas.ravel(), gammas_ref[i], rtol=0, atol=1e-2
        )


def test_imag_self_energy_at_bands_detailed(si_pbesol: Phono3py):
    """Imaginary part of self energy spectrum of Si.

    * at frequencies of band indices.
    * contribution from each triplet is returned.

    """
    si_pbesol.mesh_numbers = [9, 9, 9]
    si_pbesol.init_phph_interaction()
    ise_params = si_pbesol.run_imag_self_energy(
        si_pbesol.grid.grg2bzg[[1, 103]],
        [
            300,
        ],
        frequency_points_at_bands=True,
        keep_gamma_detail=True,
    )

    weights_1 = [
        2,
        2,
        2,
        2,
        1,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        6,
        12,
        12,
        12,
        12,
        6,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        6,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        6,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        12,
        6,
    ]
    weights_103 = [2] * 364 + [1]

    gammas_1_ref = ise_params.gammas[:, :, 0].ravel()
    gammas_103_ref = ise_params.gammas[:, :, 1].ravel()
    gammas_1 = np.dot(
        weights_1, ise_params.detailed_gammas[0][0, 0].sum(axis=-1).sum(axis=-1)
    )
    gammas_103 = np.dot(
        weights_103, ise_params.detailed_gammas[1][0, 0].sum(axis=-1).sum(axis=-1)
    )
    np.testing.assert_allclose(
        gammas_1[:2].sum(), gammas_1_ref[:2].sum(), rtol=0, atol=1e-2
    )
    np.testing.assert_allclose(
        gammas_1[-2:].sum(), gammas_1_ref[-2:].sum(), rtol=0, atol=1e-2
    )
    np.testing.assert_allclose(gammas_1[2:4], gammas_1_ref[2:4], rtol=0, atol=1e-2)
    np.testing.assert_allclose(gammas_103, gammas_103_ref, rtol=0, atol=1e-2)


@pytest.mark.parametrize("with_given_freq_points", [False, True])
def test_imag_self_energy_npoints(si_pbesol: Phono3py, with_given_freq_points: bool):
    """Imaginary part of self energy spectrum of Si.

    * at 10 frequency points sampled uniformly.

    """
    ref_gammas = [
        [
            0.00000000,
            0.00051598,
            0.00194418,
            0.00614691,
            0.00162083,
            0.00970749,
            0.00353066,
            0.00731984,
            0.00162686,
            0.00000000,
        ],
        [
            0.00000000,
            0.00051598,
            0.00194418,
            0.00614691,
            0.00162083,
            0.00970749,
            0.00353066,
            0.00731984,
            0.00162686,
            0.00000000,
        ],
        [
            0.00000000,
            0.00088565,
            0.00656764,
            0.00867634,
            0.00170325,
            0.01690743,
            0.01349900,
            0.02901140,
            0.01273512,
            0.00000000,
        ],
        [
            0.00000000,
            0.01918681,
            0.05297584,
            0.04305304,
            0.02805370,
            0.04377473,
            0.06225918,
            0.50035489,
            0.27502450,
            0.00000000,
        ],
        [
            0.00000000,
            0.02066231,
            0.04931179,
            0.04213945,
            0.02907118,
            0.05228489,
            0.03443653,
            0.50724519,
            0.28034918,
            0.00000000,
        ],
        [
            0.00000000,
            0.02066231,
            0.04931179,
            0.04213945,
            0.02907118,
            0.05228489,
            0.03443653,
            0.50724519,
            0.28034918,
            0.00000000,
        ],
        [
            -0.00000000,
            0.00231716,
            0.00355335,
            0.03489072,
            0.00709568,
            0.02008815,
            0.01662680,
            0.02924063,
            0.01043312,
            0.00000000,
        ],
        [
            0.00000000,
            0.00262906,
            0.00381874,
            0.02768903,
            0.00826331,
            0.01980611,
            0.01719952,
            0.03277970,
            0.01787071,
            0.00000000,
        ],
        [
            0.00000000,
            0.00525958,
            0.00888770,
            0.04924217,
            0.01406585,
            0.03184290,
            0.05631297,
            0.06688341,
            0.08304821,
            0.00000000,
        ],
        [
            0.00000000,
            0.02085635,
            0.02799420,
            0.05086482,
            0.02056579,
            0.04031371,
            0.09202142,
            0.25428652,
            0.26568153,
            0.00000000,
        ],
        [
            0.00000000,
            0.02212879,
            0.03162412,
            0.04661931,
            0.03069041,
            0.04365270,
            0.05690000,
            0.46061428,
            0.32499384,
            0.00000000,
        ],
        [
            -0.00000000,
            0.02358234,
            0.02866248,
            0.04372230,
            0.02373747,
            0.04001464,
            0.06215455,
            0.42344655,
            0.31899128,
            0.00000000,
        ],
    ]

    ref_freq_points = [
        0.00000000,
        3.41024688,
        6.82049376,
        10.23074063,
        13.64098751,
        17.05123439,
        20.46148127,
        23.87172814,
        27.28197502,
        30.69222190,
    ]

    si_pbesol.mesh_numbers = [9, 9, 9]
    si_pbesol.init_phph_interaction()
    if with_given_freq_points:
        ise_params = si_pbesol.run_imag_self_energy(
            si_pbesol.grid.grg2bzg[[1, 103]],
            [
                300,
            ],
            frequency_points=ref_freq_points,
        )
    else:
        ise_params = si_pbesol.run_imag_self_energy(
            si_pbesol.grid.grg2bzg[[1, 103]],
            [
                300,
            ],
            num_frequency_points=10,
        )

    # print(",".join([f"{val:.8f}" for val in fpoints]))
    # for line in gammas.reshape(-1, 10):
    #     print("[", ",".join([f"{val:.8f}" for val in line]), "],")

    np.testing.assert_allclose(
        ref_gammas, ise_params.gammas.reshape(-1, 10), rtol=0, atol=1e-2
    )
    np.testing.assert_allclose(
        ref_freq_points, ise_params.frequency_points.ravel(), rtol=0, atol=1e-5
    )


def test_imag_self_energy_npoints_with_sigma(si_pbesol: Phono3py):
    """Imaginary part of self energy spectrum of Si.

    * at 10 frequency points sampled uniformly.
    * with smearing method

    """
    ref_freq_points = [
        0.00000000,
        3.45491354,
        6.90982709,
        10.36474063,
        13.81965418,
        17.27456772,
        20.72948127,
        24.18439481,
        27.63930835,
        31.09422190,
    ]
    ref_gammas = [
        [
            0.00000000,
            0.00041506,
            0.00143965,
            0.00825963,
            0.00202149,
            0.00732327,
            0.00389552,
            0.00641912,
            0.00297687,
            0.00000000,
        ],
        [
            0.00000000,
            0.00041506,
            0.00143965,
            0.00825963,
            0.00202149,
            0.00732327,
            0.00389552,
            0.00641912,
            0.00297687,
            0.00000000,
        ],
        [
            0.00000000,
            0.00072570,
            0.00711098,
            0.00931416,
            0.00202686,
            0.01269001,
            0.01155621,
            0.02333201,
            0.11729894,
            0.00000000,
        ],
        [
            0.00000000,
            0.02248240,
            0.05500631,
            0.04347097,
            0.02239399,
            0.02385814,
            0.05584392,
            0.43672628,
            0.84641772,
            0.00000000,
        ],
        [
            0.00000000,
            0.01984028,
            0.04361189,
            0.04446874,
            0.03551081,
            0.03076592,
            0.04043030,
            0.48284919,
            0.80928445,
            0.00000000,
        ],
        [
            0.00000000,
            0.01984028,
            0.04361189,
            0.04446874,
            0.03551081,
            0.03076592,
            0.04043030,
            0.48284919,
            0.80928445,
            0.00000000,
        ],
        [
            0.00000000,
            0.00224317,
            0.00332166,
            0.03220828,
            0.00890233,
            0.02594953,
            0.01011824,
            0.02358940,
            0.01242541,
            0.00000000,
        ],
        [
            0.00000000,
            0.00288804,
            0.00431127,
            0.02580087,
            0.00947799,
            0.02570167,
            0.01128341,
            0.03736793,
            0.02378157,
            0.00000000,
        ],
        [
            0.00000000,
            0.00557189,
            0.00977275,
            0.04893809,
            0.01551857,
            0.04776112,
            0.05419744,
            0.06642549,
            0.20193208,
            0.00000000,
        ],
        [
            0.00000000,
            0.02259670,
            0.02942983,
            0.04584053,
            0.02090207,
            0.04959725,
            0.10131908,
            0.22198722,
            0.49220668,
            0.00000000,
        ],
        [
            0.00000000,
            0.02347494,
            0.03243416,
            0.04077649,
            0.03005826,
            0.04951265,
            0.06012485,
            0.41587615,
            0.52890177,
            0.00000000,
        ],
        [
            0.00000000,
            0.02646648,
            0.03039681,
            0.04291884,
            0.02722076,
            0.03705847,
            0.08995939,
            0.32617655,
            0.50774483,
            0.00000000,
        ],
    ]

    si_pbesol.sigmas = [
        0.1,
    ]
    si_pbesol.mesh_numbers = [9, 9, 9]
    si_pbesol.init_phph_interaction()
    ise_params = si_pbesol.run_imag_self_energy(
        si_pbesol.grid.grg2bzg[[1, 103]],
        [
            300,
        ],
        num_frequency_points=10,
    )

    # print(",".join([f"{val:.8f}" for val in fpoints]))
    # for line in gammas.reshape(-1, 10):
    #     print("[", ",".join([f"{val:.8f}" for val in line]), "],")

    np.testing.assert_allclose(
        ref_gammas, ise_params.gammas.reshape(-1, 10), rtol=0, atol=1e-2
    )
    np.testing.assert_allclose(
        ref_freq_points, ise_params.frequency_points.ravel(), rtol=0, atol=1e-5
    )
    si_pbesol.sigmas = None


def test_imag_self_energy_detailed(si_pbesol: Phono3py):
    """Imaginary part of self energy spectrum of Si.

    * specified frequency points
    * contribution from each triplet is returned.

    """
    ref_detailed_gamma = [
        0.00000000,
        0.00653802,
        0.02363130,
        0.01692507,
        0.01004761,
        0.02173881,
        0.01858746,
        0.16194774,
        0.09666959,
        0.00000000,
    ]
    ref_freq_points = [
        0.00000000,
        3.41024688,
        6.82049376,
        10.23074063,
        13.64098751,
        17.05123439,
        20.46148127,
        23.87172814,
        27.28197502,
        30.69222190,
    ]
    si_pbesol.mesh_numbers = [9, 9, 9]
    si_pbesol.init_phph_interaction()
    ise_params = si_pbesol.run_imag_self_energy(
        si_pbesol.grid.grg2bzg[
            [
                1,
            ]
        ],
        [
            300,
        ],
        frequency_points=ref_freq_points,
        keep_gamma_detail=True,
    )
    print(
        ",".join(
            [
                f"{val:.8f}"
                for val in ise_params.detailed_gammas[0][0, 0].sum(axis=(1, 2, 3, 4))
            ]
        )
    )

    np.testing.assert_allclose(
        ref_detailed_gamma,
        ise_params.detailed_gammas[0][0, 0].sum(axis=(1, 2, 3, 4)),
        rtol=0,
        atol=1e-2,
    )


@pytest.mark.parametrize("sigma", [None, 0.1])
@pytest.mark.parametrize("temperature", [0, 300])
@pytest.mark.parametrize(
    "lang",
    [
        pytest.param(  # REMOVE-AT-V5
            "C",
            marks=pytest.mark.skipif(
                not have_c_ext(), reason="C extension is not available"
            ),
        ),
        "Rust",
    ],
)
def test_ImagSelfEnergy_detailed_frequency_points(
    si_pbesol: Phono3py,
    lang: Literal["C", "Rust"],
    sigma: float | None,
    temperature: float,
):
    """The sum of the detailed values over triplets and bands is the total.

    The total is averaged over degenerate bands, and the detailed values are
    not. The sum is averaged in the same way before the comparison.

    """
    si_pbesol.mesh_numbers = [5, 5, 5]
    si_pbesol.init_phph_interaction()
    interaction = si_pbesol.phph_interaction
    assert interaction is not None
    results = []
    frequency_points = np.linspace(0, 30, 7)
    for with_detail in (False, True):
        ise = ImagSelfEnergy(interaction, with_detail=with_detail, lang=lang)
        ise.set_grid_point(1)
        ise.temperature = temperature
        interaction.run()
        ise.interaction_strength = interaction.interaction_strength
        ise.integration_weights = _compute_weights(interaction, frequency_points, sigma)
        results.append(_run_at_frequency_points(ise, len(frequency_points)))
    total = results[0]["total"]
    assert abs(total).max() > 1e-3
    np.testing.assert_allclose(results[1]["total"], total, rtol=1e-10)
    weights = interaction.triplets_at_q.weights
    detailed_sum = np.einsum("t,ftbij->fb", weights, results[1]["detailed"])
    assert interaction.phonons is not None
    averaged_sum = average_by_degeneracy(
        detailed_sum, interaction.band_indices, interaction.phonons.degenerate_ids[1]
    )
    np.testing.assert_allclose(averaged_sum, total, rtol=1e-10, atol=1e-14)
    ise_N, ise_U = results[1]["N"], results[1]["U"]
    np.testing.assert_allclose(ise_N + ise_U, total, rtol=1e-10, atol=1e-14)


def test_imag_self_energy_at_bands_detailed_sigmas(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """The detailed values of each sigma and temperature sum up to gamma."""
    monkeypatch.setattr(si_pbesol, "sigmas", [None, 0.5])
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    values = si_pbesol.run_imag_self_energy(
        [1], [100, 300, 500], frequency_points_at_bands=True, keep_gamma_detail=True
    )
    pp = si_pbesol.phph_interaction
    detailed_sum = np.einsum(
        "t,sktbij->skb", pp.triplets_at_q.weights, values.detailed_gammas[0]
    )
    for i in range(2):
        averaged_sum = average_by_degeneracy(
            detailed_sum[i], pp.band_indices, pp.phonons.degenerate_ids[1]
        )
        assert averaged_sum.max() > 1e-3
        np.testing.assert_allclose(averaged_sum, values.gammas[i, :, 0], rtol=1e-10)


def _compute_weights(
    itr: Interaction, frequency_points: np.ndarray, sigma: float | None
) -> IntegrationWeights:
    """Return integration weights at the grid point set in Interaction."""
    return compute_integration_weights(
        itr.triplets_at_q,
        itr.phonons,
        itr.bz_grid,
        frequency_points,
        sigma,
        average_degenerate_weights=itr.average_degenerate_weights,
    )


def _run_at_frequency_points(
    ise: ImagSelfEnergy, num_frequency_points: int
) -> dict[str, np.ndarray]:
    """Run at each frequency point and return the stacked results."""
    results: dict[str, list] = {"total": [], "detailed": [], "N": [], "U": []}
    for i in range(num_frequency_points):
        ise.run(frequency_point_index=i)
        results["total"].append(ise.imag_self_energy)
        if ise.detailed_imag_self_energy is not None:
            results["detailed"].append(ise.detailed_imag_self_energy)
            ise_N, ise_U = ise.get_imag_self_energy_N_and_U()
            results["N"].append(ise_N)
            results["U"].append(ise_U)
    return {key: np.array(values) for key, values in results.items()}


# REMOVE-AT-V5
def test_frequency_points_deprecated(si_pbesol: Phono3py):
    """run() with frequency_points gives the results at all the points."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    itr = si_pbesol.phph_interaction
    ise = ImagSelfEnergy(itr, with_detail=True)
    ise.set_grid_point(1)
    ise.temperature = 300
    frequency_points = np.linspace(0, 20, 5)
    ise.integration_weights = _compute_weights(itr, frequency_points, None)
    itr.run()
    ise.interaction_strength = itr.interaction_strength
    ref = _run_at_frequency_points(ise, len(frequency_points))
    assert ref["total"].max() > 1e-3

    with pytest.warns(DeprecationWarning, match="Give frequency_point_index"):
        ise.frequency_points = frequency_points
    with pytest.warns(DeprecationWarning, match="Give frequency_point_index"):
        np.testing.assert_array_equal(ise.frequency_points, frequency_points)
    ise.run()
    np.testing.assert_array_equal(ise.imag_self_energy, ref["total"])
    np.testing.assert_array_equal(ise.detailed_imag_self_energy, ref["detailed"])
    ise_N, ise_U = ise.get_imag_self_energy_N_and_U()
    np.testing.assert_array_equal(ise_N, ref["N"])
    np.testing.assert_array_equal(ise_U, ref["U"])


# REMOVE-AT-V5
def test_get_integration_weights_deprecated(si_pbesol: Phono3py):
    """get_integration_weights returns the arrays of integration_weights."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    ise = ImagSelfEnergy(si_pbesol.phph_interaction)
    ise.set_grid_point(1)
    assert ise.integration_weights is None
    frequencies = si_pbesol.phph_interaction.phonons.frequencies[1]
    ise.integration_weights = _compute_weights(
        si_pbesol.phph_interaction, frequencies, None
    )
    with pytest.warns(DeprecationWarning, match="Use the integration_weights"):
        g, g_zero = ise.get_integration_weights()
    assert g is ise.integration_weights.g
    assert g_zero is ise.integration_weights.g_zero


# REMOVE-AT-V5
@pytest.mark.parametrize("sigma", [None, 0.5])
def test_deprecated_methods_driving_interaction(
    si_pbesol: Phono3py, sigma: float | None
):
    """The deprecated methods give the same result as the attributes."""
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    itr = si_pbesol.phph_interaction
    ise = ImagSelfEnergy(itr)
    ise.set_grid_point(1)
    ise.temperature = 300
    weights = _compute_weights(itr, itr.phonons.frequencies[1], sigma)
    itr.run(g_zero=weights.g_zero)
    ise.integration_weights = weights
    ise.interaction_strength = itr.interaction_strength
    ise.run()
    gamma = ise.imag_self_energy.copy()
    strength = itr.interaction_strength.copy()
    assert gamma.max() > 1e-3

    with pytest.warns(DeprecationWarning, match="set_sigma"):
        ise.set_sigma(sigma)
    assert ise.integration_weights is None
    assert ise.interaction_strength is None
    with pytest.warns(DeprecationWarning, match="run_integration_weights"):
        ise.run_integration_weights()
    with pytest.warns(DeprecationWarning, match="run_interaction"):
        ise.run_interaction(is_full_pp=False)
    ise.run()
    np.testing.assert_array_equal(ise.imag_self_energy, gamma)
    with pytest.warns(DeprecationWarning, match="set_interaction_strength"):
        ise.set_interaction_strength(2 * strength)
    ise.run()
    np.testing.assert_allclose(ise.imag_self_energy, 2 * gamma, rtol=1e-12)
    with pytest.warns(DeprecationWarning, match="delete_integration_weights"):
        ise.delete_integration_weights()
    assert ise.integration_weights is None


@pytest.mark.parametrize("sigmas", [[None], [None, 0.5]])
def test_imag_self_energy_runs_interaction_once(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch, sigmas: list
):
    """The interaction strengths are computed once at each grid point."""
    num_runs = []
    run = Interaction.run
    monkeypatch.setattr(
        Interaction, "run", lambda self, **kw: num_runs.append(1) or run(self, **kw)
    )
    monkeypatch.setattr(si_pbesol, "sigmas", sigmas)
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    si_pbesol.run_imag_self_energy([0, 1], [300], num_frequency_points=5)
    assert len(num_runs) == 2


def test_imag_self_energy_gamma_detail_band_index(
    si_pbesol: Phono3py, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """band_index in the hdf5 file is in the order of the band axis."""
    monkeypatch.chdir(tmp_path)
    si_pbesol.mesh_numbers = [4, 4, 4]
    results = {}
    for name, band_indices in (("all", None), ("sets", [[3], [0, 1]])):
        with monkeypatch.context() as context:
            context.setattr(si_pbesol, "band_indices", band_indices)
            si_pbesol.init_phph_interaction()
            si_pbesol.run_imag_self_energy(
                [1],
                [300],
                frequency_points=[2, 5, 10],
                write_gamma_detail=True,
                output_filename=name,
            )
        (filename,) = tmp_path.glob(f"gamma_detail*{name}*.hdf5")
        with h5py.File(filename) as f:
            results[name] = (f["band_index"][:], f["gamma_detail"][:])
    np.testing.assert_array_equal(results["all"][0], np.arange(6))
    band_index, gamma_detail = results["sets"]
    np.testing.assert_array_equal(band_index, [3, 0, 1])
    np.testing.assert_allclose(
        gamma_detail, results["all"][1][:, :, :, band_index], rtol=1e-6, atol=1e-12
    )


@pytest.mark.parametrize("scattering_class", [1, 2])
def test_imag_self_energy_scat_classes(si_pbesol: Phono3py, scattering_class: int):
    """Imaginary part of self energy spectrum of Si.

    * specified frequency points
    * scattering event class 1

    """
    gammas_classes = [
        [
            0.00000000,
            0.00050914,
            0.00157211,
            0.00563846,
            0.00015305,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00050914,
            0.00157211,
            0.00563846,
            0.00015305,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00085927,
            0.00259949,
            0.00534777,
            0.00032918,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.01895563,
            0.01821133,
            0.01325340,
            0.00019835,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.02035501,
            0.01816242,
            0.01117072,
            0.00020856,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.02035501,
            0.01816242,
            0.01117072,
            0.00020856,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            -0.00000000,
            0.00231716,
            0.00298696,
            0.03268244,
            0.00004072,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00262906,
            0.00348700,
            0.02574137,
            0.00005105,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00525958,
            0.00633951,
            0.03649681,
            0.00007564,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.02085635,
            0.01763752,
            0.03894488,
            0.00003533,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.02212879,
            0.02748914,
            0.01944958,
            0.00004234,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            -0.00000000,
            0.02358234,
            0.02205344,
            0.02055215,
            0.00003810,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
        ],
        [
            0.00000000,
            0.00000683,
            0.00037207,
            0.00050845,
            0.00146778,
            0.00970749,
            0.00353066,
            0.00731984,
            0.00162686,
            0.00000000,
            0.00000000,
            0.00000683,
            0.00037207,
            0.00050845,
            0.00146778,
            0.00970749,
            0.00353066,
            0.00731984,
            0.00162686,
            0.00000000,
            0.00000000,
            0.00002638,
            0.00396814,
            0.00332857,
            0.00137407,
            0.01690743,
            0.01349900,
            0.02901140,
            0.01273512,
            0.00000000,
            0.00000000,
            0.00023118,
            0.03476451,
            0.02979964,
            0.02785536,
            0.04377473,
            0.06225918,
            0.50035489,
            0.27502450,
            0.00000000,
            0.00000000,
            0.00030731,
            0.03114938,
            0.03096873,
            0.02886262,
            0.05228489,
            0.03443653,
            0.50724519,
            0.28034918,
            0.00000000,
            0.00000000,
            0.00030731,
            0.03114938,
            0.03096873,
            0.02886262,
            0.05228489,
            0.03443653,
            0.50724519,
            0.28034918,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00056639,
            0.00220827,
            0.00705496,
            0.02008815,
            0.01662680,
            0.02924063,
            0.01043312,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00033174,
            0.00194766,
            0.00821226,
            0.01980611,
            0.01719952,
            0.03277970,
            0.01787071,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00254819,
            0.01274535,
            0.01399022,
            0.03184290,
            0.05631297,
            0.06688341,
            0.08304821,
            0.00000000,
            0.00000000,
            0.00000000,
            0.01035668,
            0.01191994,
            0.02053046,
            0.04031371,
            0.09202142,
            0.25428652,
            0.26568153,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00413498,
            0.02716973,
            0.03064807,
            0.04365270,
            0.05690000,
            0.46061428,
            0.32499384,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00660905,
            0.02317015,
            0.02369937,
            0.04001464,
            0.06215455,
            0.42344655,
            0.31899128,
            0.00000000,
        ],
    ]

    freq_points = [
        0.00000000,
        3.41024688,
        6.82049376,
        10.23074063,
        13.64098751,
        17.05123439,
        20.46148127,
        23.87172814,
        27.28197502,
        30.69222190,
    ]

    si_pbesol.mesh_numbers = [9, 9, 9]
    si_pbesol.init_phph_interaction()
    ise_params = si_pbesol.run_imag_self_energy(
        si_pbesol.grid.grg2bzg[[1, 103]],
        [
            300,
        ],
        frequency_points=freq_points,
        scattering_event_class=scattering_class,
    )

    # print(",".join([f"{val:.8f}" for val in gammas.ravel()]))

    np.testing.assert_allclose(
        gammas_classes[scattering_class - 1],
        ise_params.gammas.ravel(),
        rtol=0,
        atol=1e-2,
    )


def test_imag_self_energy_nacl_npoints(nacl_pbe: Phono3py):
    """Imaginary part of self energy spectrum of NaCl.

    * at 10 frequency points sampled uniformly.

    """
    ref_freq_points_nacl = [
        0.0,
        1.63223063,
        3.26446125,
        4.89669188,
        6.5289225,
        8.16115313,
        9.79338375,
        11.42561438,
        13.057845,
        14.69007563,
    ]
    ref_gammas_nacl = [
        -0.00000000,
        0.03444344,
        0.00296190,
        0.00995132,
        0.04048613,
        0.12896394,
        0.30069255,
        0.03939077,
        0.00239450,
        0.00000000,
        -0.00000000,
        0.03444344,
        0.00296190,
        0.00995132,
        0.04048613,
        0.12896394,
        0.30069255,
        0.03939077,
        0.00239450,
        0.00000000,
        -0.00000000,
        0.00657903,
        0.00226484,
        0.00981263,
        0.03409971,
        0.09241457,
        0.14150024,
        0.01741770,
        0.00662391,
        0.00000000,
        0.00000000,
        0.21066682,
        0.10639954,
        0.03332928,
        0.58912853,
        0.88915724,
        0.22361111,
        0.00218072,
        0.00007959,
        0.00000000,
        0.00000000,
        0.21066682,
        0.10639954,
        0.03332928,
        0.58912853,
        0.88915724,
        0.22361111,
        0.00218072,
        0.00007959,
        0.00000000,
        0.00000000,
        0.12276466,
        0.06860480,
        0.02233716,
        0.39686549,
        0.59869124,
        0.09705438,
        0.00638271,
        0.00004106,
        0.00000000,
        0.00000000,
        0.02849354,
        0.00857747,
        0.00732109,
        0.03185655,
        0.10739965,
        0.19867896,
        0.03666808,
        0.00156201,
        0.00000000,
        -0.00000000,
        0.08982201,
        0.02720259,
        0.01733289,
        0.08427259,
        0.47096454,
        0.44401037,
        0.13185056,
        0.01080419,
        0.00000000,
        -0.00000000,
        0.19565691,
        0.04806971,
        0.03224006,
        0.19087573,
        1.03600654,
        0.25216106,
        0.12383447,
        0.00063831,
        0.00000000,
        -0.00000000,
        0.13720381,
        0.04404631,
        0.04538619,
        0.11331213,
        0.65756232,
        0.35607291,
        0.06603592,
        0.00422206,
        0.00000000,
        -0.00000000,
        0.19857224,
        0.11162084,
        0.02398068,
        0.45400316,
        0.84250476,
        0.30483417,
        0.02484116,
        0.00060345,
        0.00000000,
        -0.00000000,
        0.14296266,
        0.04254436,
        0.03358157,
        0.18849049,
        0.62321643,
        0.22408437,
        0.04408339,
        0.00022909,
        0.00000000,
    ]

    nacl_pbe.mesh_numbers = [9, 9, 9]
    nacl_pbe.init_phph_interaction()
    ise_params = nacl_pbe.run_imag_self_energy(
        nacl_pbe.grid.grg2bzg[[1, 103]],
        [
            300,
        ],
        num_frequency_points=10,
    )

    # print(",".join([f"{val:.8f}" for val in gammas.ravel()]))

    np.testing.assert_allclose(
        ref_gammas_nacl, ise_params.gammas.ravel(), rtol=0, atol=2e-2
    )
    np.testing.assert_allclose(
        ref_freq_points_nacl, ise_params.frequency_points.ravel(), rtol=0, atol=1e-5
    )


def test_imag_self_energy_nacl_nac_npoints(nacl_pbe: Phono3py):
    """Imaginary part of self energy spectrum of NaCl.

    * at 10 frequency points sampled uniformly.
    * at q->0

    """
    ref_freq_points_nacl_nac = [
        0.0,
        1.63223063,
        3.26446125,
        4.89669188,
        6.5289225,
        8.16115313,
        9.79338375,
        11.42561438,
        13.057845,
        14.69007563,
    ]
    ref_gammas_nacl_nac = [
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        0.00000000,
        -0.00000000,
        0.20515277,
        0.10909453,
        0.03621036,
        0.69387687,
        1.04033956,
        0.24559392,
        0.00013794,
        0.00000000,
        0.00000000,
        -0.00000000,
        0.20515277,
        0.10909453,
        0.03621036,
        0.69387687,
        1.04033956,
        0.24559392,
        0.00013794,
        0.00000000,
        0.00000000,
        0.00000000,
        0.12702162,
        0.06721975,
        0.02254801,
        0.43358877,
        0.65296584,
        0.15225307,
        0.00008361,
        0.00000000,
        0.00000000,
    ]

    nacl_pbe.mesh_numbers = [9, 9, 9]
    nacl_pbe.init_phph_interaction(nac_q_direction=[1, 0, 0])
    ise_params = nacl_pbe.run_imag_self_energy(
        [nacl_pbe.grid.gp_Gamma], [300], num_frequency_points=10
    )

    # print(",".join([f"{val:.8f}" for val in gammas.ravel()]))

    np.testing.assert_allclose(
        ref_freq_points_nacl_nac, ise_params.frequency_points.ravel(), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        ref_gammas_nacl_nac, ise_params.gammas.ravel(), rtol=0, atol=2e-2
    )


@pytest.mark.parametrize("average_degenerate_weights", [False, True])
def test_imag_self_energy_average_degenerate_weights(
    si_pbesol: Phono3py, average_degenerate_weights: bool
):
    """Gamma with the tetrahedron method under a change of eigenvector basis.

    The eigenvectors at all grid points except grid point 1 are rotated by
    random unitary matrices inside the degenerate subspaces. With the
    averaged weights Gamma at grid point 1 is unchanged. Without the average
    it changes by several percent on this coarse mesh.

    """
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction(
        average_degenerate_weights=average_degenerate_weights
    )
    itr = si_pbesol.phph_interaction
    assert itr is not None
    assert si_pbesol.grid is not None
    itr.run_phonon_solver()
    frequencies = itr.phonons.frequencies
    eigenvectors = itr.phonons.eigenvectors
    assert frequencies is not None
    assert eigenvectors is not None
    grid_point = int(si_pbesol.grid.grg2bzg[1])

    def run_gammas() -> np.ndarray:
        ise = ImagSelfEnergy(itr)
        ise.set_grid_point(grid_point)
        ise.temperature = 300.0
        weights = _compute_weights(itr, frequencies[grid_point], None)
        itr.run(g_zero=weights.g_zero)
        ise.integration_weights = weights
        ise.interaction_strength = itr.interaction_strength
        ise.run()
        assert ise.imag_self_energy is not None
        return ise.imag_self_energy.copy()

    eigenvectors_orig = eigenvectors.copy()
    gammas = run_gammas()
    rng = np.random.default_rng(0)
    for gp, freqs in enumerate(frequencies):
        if gp == grid_point:
            continue
        for deg_set in degenerate_sets(freqs):
            n = len(deg_set)
            if n > 1:
                a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
                eigenvectors[gp][:, deg_set] = (
                    eigenvectors[gp][:, deg_set] @ np.linalg.qr(a)[0]
                )
    gammas_rotated = run_gammas()
    eigenvectors[:] = eigenvectors_orig

    diff = abs(gammas_rotated - gammas).max() / abs(gammas).max()
    if average_degenerate_weights:
        assert diff < 1e-12
    else:
        assert diff > 1e-2


def test_average_by_degeneracy_partial_sets():
    """Average only the degenerate sets fully included in band_indices.

    Bands 1-2 and 4-5 are degenerate. Values of a partially included set are
    returned as they are.

    """
    ids = np.array([0, 1, 1, 3, 4, 4], dtype="int64")
    values = np.array([1.0, 2.0, 4.0, 5.0, 6.0, 10.0])

    # All bands.
    np.testing.assert_allclose(
        average_by_degeneracy(values, np.arange(6), ids),
        [1.0, 3.0, 3.0, 5.0, 8.0, 8.0],
    )
    # Set (1, 2) is complete, set (4, 5) is partial.
    np.testing.assert_allclose(
        average_by_degeneracy(values[:5], np.arange(5), ids),
        [1.0, 3.0, 3.0, 5.0, 6.0],
    )
    # Both sets are partial.
    np.testing.assert_allclose(
        average_by_degeneracy(values[[0, 2, 3, 5]], np.array([0, 2, 3, 5]), ids),
        values[[0, 2, 3, 5]],
    )
    # band_indices not in ascending order.
    np.testing.assert_allclose(
        average_by_degeneracy(values[[4, 5, 1, 2]], np.array([4, 5, 1, 2]), ids),
        [8.0, 8.0, 3.0, 3.0],
    )
    np.testing.assert_allclose(
        average_by_degeneracy(values[[2, 1]], np.array([2, 1]), ids), [3.0, 3.0]
    )
    np.testing.assert_allclose(
        average_by_degeneracy(values[[1, 3, 2]], np.array([1, 3, 2]), ids),
        [3.0, 5.0, 3.0],
    )
    # band_indices with duplicates. The same band has the same value.
    np.testing.assert_allclose(
        average_by_degeneracy(
            values[[0, 1, 2, 3, 4, 5, 1, 2]], np.array([0, 1, 2, 3, 4, 5, 1, 2]), ids
        ),
        [1.0, 3.0, 3.0, 5.0, 8.0, 8.0, 3.0, 3.0],
    )
    np.testing.assert_allclose(
        average_by_degeneracy(values[[1, 2, 1]], np.array([1, 2, 1]), ids),
        [3.0, 3.0, 3.0],
    )
    # The band axis of a 2D array is axis=1.
    values_2d = np.array([values, 2 * values])
    np.testing.assert_allclose(
        average_by_degeneracy(values_2d, np.arange(6), ids),
        [[1.0, 3.0, 3.0, 5.0, 8.0, 8.0], [2.0, 6.0, 6.0, 10.0, 16.0, 16.0]],
    )
