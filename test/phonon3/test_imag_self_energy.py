"""Test for imag_self_energy.py."""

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

V5_SETTINGS = {
    "exclude_gamma_acoustic": True,
    "is_symmetry_adapted": True,
    "average_degenerate_weights": True,
}


def test_imag_self_energy_at_bands(si_pbesol: Phono3py):
    """Gamma of Si at the phonon frequencies."""
    ref_gammas = [
        [0.00094486, 0.00094486, 0.00366589, 0.03035789, 0.05083723, 0.05083723],
        [0.00366710, 0.00519398, 0.02894514, 0.01546850, 0.04403265, 0.03339815],
    ]
    gammas = _get_gammas(si_pbesol, [1, 7], frequency_points_at_bands=True)
    np.testing.assert_allclose(gammas, ref_gammas, rtol=0, atol=1e-6)


def test_imag_self_energy_si(si_pbesol: Phono3py):
    """Gamma of Si at frequency points with the tetrahedron method."""
    ref_gammas = [
        [
            [0.00196151, 0.01418610, 0.00337805, 0.01082856, 0.00162637],
            [0.00196151, 0.01418610, 0.00337805, 0.01082856, 0.00162637],
            [0.00370037, 0.02177994, 0.00753567, 0.02838037, 0.04152181],
            [0.03474328, 0.05210521, 0.04489962, 0.10977606, 0.13452509],
            [0.04147374, 0.05184052, 0.05502220, 0.04292679, 0.15534692],
            [0.04147374, 0.05184052, 0.05502220, 0.04292679, 0.15534692],
        ],
        [
            [0.00504770, 0.03618900, 0.01526421, 0.03993620, 0.00956498],
            [0.00497981, 0.02794474, 0.01086599, 0.02746955, 0.01440409],
            [0.00554919, 0.04497712, 0.01920990, 0.07791090, 0.06076699],
            [0.02556821, 0.04640190, 0.01669155, 0.11072043, 0.10279422],
            [0.04707009, 0.04062609, 0.03747602, 0.05570664, 0.32021366],
            [0.04091923, 0.04322022, 0.03890677, 0.07595786, 0.18095830],
        ],
    ]
    gammas = _get_gammas(si_pbesol, [1, 7], frequency_points=[5, 10, 15, 20, 25])
    np.testing.assert_allclose(gammas, ref_gammas, rtol=0, atol=1e-6)


def test_imag_self_energy_si_sigma(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch
):
    """Gamma of Si at frequency points with the smearing method."""
    ref_gammas = [
        [
            [0.00106894, 0.01388319, 0.00284183, 0.01212335, 0.00551745],
            [0.00106894, 0.01388319, 0.00284183, 0.01212335, 0.00551745],
            [0.00120692, 0.02219543, 0.00904360, 0.02585160, 0.15837293],
            [0.01453507, 0.04061902, 0.05946300, 0.08332315, 0.75980923],
            [0.01729473, 0.02621102, 0.06837850, 0.10578269, 0.39782835],
            [0.01729473, 0.02621102, 0.06837850, 0.10578269, 0.39782835],
        ],
        [
            [0.00240633, 0.02142477, 0.00836786, 0.04995985, 0.01688936],
            [0.00391081, 0.02110833, 0.01038737, 0.02956545, 0.02642630],
            [0.00677967, 0.03878653, 0.02527529, 0.07456542, 0.14756309],
            [0.01617728, 0.02998108, 0.01943829, 0.11415742, 0.16769504],
            [0.02734385, 0.01783899, 0.04586382, 0.07277084, 0.48673308],
            [0.02861336, 0.01793521, 0.03939038, 0.13767427, 0.33999816],
        ],
    ]
    monkeypatch.setattr(si_pbesol, "sigmas", [0.1])
    gammas = _get_gammas(si_pbesol, [1, 7], frequency_points=[5, 10, 15, 20, 25])
    np.testing.assert_allclose(gammas, ref_gammas, rtol=0, atol=1e-6)


@pytest.mark.parametrize("sigma", [None, 0.1])
def test_imag_self_energy_num_frequency_points(
    si_pbesol: Phono3py, monkeypatch: pytest.MonkeyPatch, sigma: float | None
):
    """Frequency points cover twice the maximum phonon frequency.

    The range is extended by 4 sigma with the smearing method, and by 0.5%.

    """
    monkeypatch.setattr(si_pbesol, "sigmas", [sigma])
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    values = si_pbesol.run_imag_self_energy([1], [300], num_frequency_points=5)
    max_frequency = si_pbesol.phph_interaction.phonons.frequencies.max()
    f_max = (2 * max_frequency + 4 * (sigma or 0)) * 1.005
    np.testing.assert_allclose(values.frequency_points, np.linspace(0, f_max, 5))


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


@pytest.mark.parametrize("frequency_points", [None, [5, 10, 15]])
def test_imag_self_energy_detailed_sigmas(
    si_pbesol: Phono3py,
    monkeypatch: pytest.MonkeyPatch,
    frequency_points: list[float] | None,
):
    """The detailed values of each sigma and temperature sum up to gamma.

    Without frequency_points, they are calculated at the phonon frequencies.

    """
    monkeypatch.setattr(si_pbesol, "sigmas", [None, 0.5])
    si_pbesol.mesh_numbers = [4, 4, 4]
    si_pbesol.init_phph_interaction()
    values = si_pbesol.run_imag_self_energy(
        [1],
        [100, 300, 500],
        frequency_points=frequency_points,
        frequency_points_at_bands=frequency_points is None,
        keep_gamma_detail=True,
    )
    pp = si_pbesol.phph_interaction
    detailed = values.detailed_gammas[0]
    if frequency_points is None:
        detailed_sum = np.einsum("t,sktbij->skb", pp.triplets_at_q.weights, detailed)
    else:
        detailed_sum = np.einsum("t,skftbij->skbf", pp.triplets_at_q.weights, detailed)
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


def test_imag_self_energy_scat_classes(si_pbesol: Phono3py):
    """Gamma is the sum of the contributions of scattering event classes 1 and 2.

    Only class 2, where omega is the sum of two phonon frequencies, contributes
    above the maximum phonon frequency.

    """
    total, class_1, class_2 = (
        _get_gammas(
            si_pbesol,
            [1, 7],
            frequency_points=[5, 10, 20],
            scattering_event_class=scattering_event_class,
        )
        for scattering_event_class in (None, 1, 2)
    )
    np.testing.assert_allclose(class_1 + class_2, total, rtol=0, atol=1e-12)
    assert si_pbesol.phph_interaction.phonons.frequencies.max() < 20
    np.testing.assert_array_equal(class_1[:, :, 2], 0)
    assert (class_2[:, :, 2] > 1e-3).all()
    assert class_1[:, :, :2].max() > 1e-3


def test_imag_self_energy_nacl(nacl_pbe: Phono3py):
    """Gamma of NaCl at frequency points with the tetrahedron method."""
    ref_gammas = [
        [
            [0.06486345, 0.00560833, 0.04692287, 0.26132848, 0.32691478],
            [0.06486345, 0.00560833, 0.04692287, 0.26132848, 0.32691478],
            [0.01607048, 0.00573825, 0.04009769, 0.12350867, 0.14030869],
            [0.24706958, 0.04612157, 0.21095848, 1.33526686, 0.23995636],
            [0.24706958, 0.04612157, 0.21095848, 1.33526686, 0.23995636],
            [0.14771891, 0.02147397, 0.18958069, 0.97194350, 0.04649663],
        ],
        [
            [0.03554497, 0.00428600, 0.03113809, 0.15531522, 0.26553480],
            [0.04790170, 0.00589243, 0.04397234, 0.29307879, 0.23064738],
            [0.14058758, 0.02050076, 0.12330572, 0.83289773, 0.20738244],
            [0.15890185, 0.02865335, 0.09700294, 0.86600557, 0.29907608],
            [0.22856394, 0.03227085, 0.21141215, 1.01101608, 0.24343847],
            [0.11914729, 0.01738498, 0.15676721, 0.63373653, 0.14582152],
        ],
    ]
    gammas = _get_gammas(nacl_pbe, [1, 7], frequency_points=[2, 4, 6, 8, 10])
    np.testing.assert_allclose(gammas, ref_gammas, rtol=0, atol=1e-6)


def test_imag_self_energy_nacl_nac(nacl_pbe: Phono3py):
    """Gamma of NaCl at q->0 with the direction for non-analytical term correction."""
    ref_gammas = [
        [0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000],
        [0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000],
        [0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000],
        [0.21501258, 0.04323989, 0.23492916, 0.81864898, 0.35733391],
        [0.21501258, 0.04323989, 0.23492916, 0.81864898, 0.35733391],
        [0.13329453, 0.02680606, 0.14564158, 0.50751185, 0.22152497],
    ]
    gammas = _get_gammas(
        nacl_pbe, [0], nac_q_direction=[1, 0, 0], frequency_points=[2, 4, 6, 8, 10]
    )
    np.testing.assert_allclose(gammas[0], ref_gammas, rtol=0, atol=1e-6)


def _get_gammas(
    ph3: Phono3py,
    grid_points: list[int],
    nac_q_direction: list[float] | None = None,
    **kwargs,
) -> np.ndarray:
    """Return gammas at 300 K on the 5x5x5 mesh.

    grid_points are indices of generalized regular grid. kwargs are passed to
    run_imag_self_energy. shape=(grid_points, bands[, frequency_points])

    """
    ph3.mesh_numbers = [5, 5, 5]
    ph3.init_phph_interaction(nac_q_direction=nac_q_direction, **V5_SETTINGS)
    values = ph3.run_imag_self_energy(ph3.grid.grg2bzg[grid_points], [300], **kwargs)
    return values.gammas[0, 0]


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
