import collections
import numpy as np
import scipy.special
import astropy.units as u
import named_arrays as na
import aastex
import ccd_diffusion

__all__ = [
    "variables",
]

_chips = ["FUV1", "FUV2", "NUV", "SJI"]

_names = dict(FUV1="FuvOne", FUV2="FuvTwo", NUV="Nuv", SJI="Sji")
"""The suffix of the name of a macro for each CCD."""

_depth_critical = (0.3, 0.4)
"""The depths of the bins of the model-free profile just past the critical depth."""

_fraction_mixture = 0.9
"""
The fraction of the way across the field-free layer out to which the
accuracy of the slab model's mixture of Gaussians is quoted.
"""

_numbers = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight")
"""The words for the small numbers the prose spells out."""


def _mixture() -> tuple[int, float]:
    """
    The number of Gaussians of the slab model's mixture, and the largest
    difference, as a fraction of the charge, between the cumulative profile
    of the mixture along one axis and the closed form of the slab model at
    any depth out to :data:`_fraction_mixture` of the way across the
    field-free layer.
    """
    tracks = ccd_diffusion.tracks
    x = na.linspace(0, _fraction_mixture, axis="x", num=19)
    y = na.linspace(-4, 4, axis="y", num=1601)
    variance, weight = tracks.transit(x)
    mixture = weight * scipy.special.ndtr(y / np.sqrt(variance))
    mixture = mixture.sum(tracks.axis_mixture)
    exact = 1 / 2 + np.arctan(np.sinh(np.pi * y / 2) / np.cos(np.pi * x / 2)) / np.pi
    error = np.abs(mixture - exact).max().ndarray
    return weight.shape[tracks.axis_mixture], float(error)


def _ultraviolet() -> dict[str, float]:
    """
    Over the ultraviolet of Figure 9, the largest absorption length of
    silicon in microns, the least and greatest width over the CCDs of the
    cloud of charge created at the back surface in microns, and the largest
    fraction by which the cloud of a photon falls short of that width.
    """
    figure = ccd_diffusion.figures._wavelength
    wavelength = figure._wavelength.ndarray.to_value(u.nm)
    low, high = figure._ultraviolet.to_value(u.nm)
    inside = (low <= wavelength) & (wavelength <= high)
    back, shortfall = [], []
    for chip in _chips:
        b = np.sqrt(figure._variance(chip, np.zeros(1))[0])
        back.append(b)
        shortfall.append(1 - figure._width(chip)[inside].min() / b)
    return dict(
        length=figure._length().ndarray.to_value(u.um)[inside].max(),
        back_low=min(back),
        back_high=max(back),
        shortfall=max(shortfall),
    )


def _depleted() -> dict[str, float]:
    """
    How sharply the pooled misfit of each CCD picks its :math:`\\sigma_d`, and
    how the mean fit moves from :math:`\\sigma_d = 0` to it.
    """
    tracks = ccd_diffusion.tracks
    neighbor, gain, gain_track, shift_tc, shift_sm = [], [], [], [], []
    for chip in _chips:
        d = tracks.depleted(chip)
        misfit = d.misfit.ndarray
        i = int(np.argmin(misfit))
        neighbor += [misfit[j] for j in (i - 1, i + 1) if 0 <= j < misfit.size]
        gain.append(misfit[0])
        gain_track.append(misfit[0] / d.num)
        tc = d.critical_depth_mean.ndarray
        sm = d.width_max_mean.ndarray.to_value(u.um)
        shift_tc.append(tc[0] - tc[i])
        shift_sm.append(100 * (sm[i] / sm[0] - 1))
    return dict(
        neighbor_low=min(neighbor),
        neighbor_high=max(neighbor),
        gain_low=min(gain),
        gain_high=max(gain),
        gain_track_low=min(gain_track),
        gain_track_high=max(gain_track),
        shift_tc_low=min(shift_tc),
        shift_tc_high=max(shift_tc),
        shift_sm_high=max(shift_sm),
    )


def _width_depleted(chip: str, model: str = "slab") -> str:
    """
    The :math:`\\sigma_d` a model picks for a CCD, in microns to the tenth
    of a micron that separates the points of its grid.

    Parameters
    ----------
    chip
        The CCD.
    model
        The model of the charge cloud.
    """
    return f"{ccd_diffusion.tracks.depleted(chip, model).best.to_value(u.um):.1f}"


def _width_depleted_chips() -> str:
    """
    The :math:`\\sigma_d` of the slab model on each CCD as the prose states
    it: once, if every CCD has the same, and otherwise CCD by CCD.
    """
    values = [_width_depleted(chip) for chip in _chips]
    if len(set(values)) == 1:
        return rf"$\sigma_d = {values[0]}$ $\mu$m on all four \CCD{{}}s"
    return (
        rf"$\sigma_d = {values[0]}$, {values[1]}, {values[2]}, and {values[3]}"
        r" $\mu$m on \FUV{}1, \FUV{}2, \NUV, and \SJI"
    )


def _spread_groups() -> float:
    """
    The largest difference in the mean :math:`t_c` of the core tracks between
    the two particle populations, the spacecraft rolls, or the 8 and 15 s
    exposures.
    """
    core = ccd_diffusion.figures._parameters.core()
    datasets = ccd_diffusion.tracks.datasets
    result = 0.0
    groupings = (("particles", None), ("roll", None), ("exposure", (8, 15)))
    for key, values in groupings:
        groups = collections.defaultdict(list)
        for f in core:
            groups[datasets[f.track.dataset][key]].append(f.critical_depth)
        means = [np.mean(v) for k, v in groups.items() if values is None or k in values]
        result = max(result, max(means) - min(means))
    return result


def _campaigns() -> tuple[float, float]:
    """The least and greatest mean :math:`t_c` of the campaigns with more than twenty core tracks."""
    groups = collections.defaultdict(list)
    for f in ccd_diffusion.figures._parameters.core():
        groups[f.track.dataset].append(f.critical_depth)
    means = [np.mean(v) for v in groups.values() if len(v) > 20]
    return min(means), max(means)


def _residual() -> tuple[float, float]:
    """
    The largest difference between the model-free width and that of the
    fits of the slab model, at any depth but just past the critical depth,
    and the largest just past it.
    """
    tracks = ccd_diffusion.tracks
    away, near = [], []
    for chip in _chips:
        c = tracks.comparison(chip)
        r = c.residual["slab"].ndarray.to_value(u.um)
        t = c.depth.ndarray
        critical = (t > _depth_critical[0]) & (t < _depth_critical[1])
        away.append(np.abs(r[~critical]).max())
        near.append(r[critical].max())
    return max(away), max(near)


def variables() -> list[aastex.Variable]:
    """
    The numeric values quoted in the prose, computed from the tracks so that
    the text cannot drift from the measurement.
    """
    tracks = ccd_diffusion.tracks
    frames = tracks.frames()
    fits = tracks.fits()
    sji = tracks.summary("SJI")
    summaries = {chip: tracks.summary(chip) for chip in _chips}
    comparisons = [tracks.comparison(chip) for chip in _chips]
    num_compared = sum(c.num for c in comparisons)
    misfit = {
        model: sum(c.misfit[model] for c in comparisons) for model in tracks.models
    }
    misfit_gain = -misfit["slab"]
    back = {
        model: [c.residual[model].ndarray[0].to_value(u.um) for c in comparisons]
        for model in ("slab", "gaussian")
    }
    depleted = _depleted()
    campaign_low, campaign_high = _campaigns()
    core_means = [
        np.mean(
            [
                f.critical_depth
                for f in ccd_diffusion.figures._parameters.core()
                if f.track.chip == chip
            ]
        )
        for chip in _chips
    ]
    tc_flat = [f.critical_depth for f in fits if f.flat]
    residual_away, residual_near = _residual()
    num_mixture, mixture_error = _mixture()
    ultraviolet = _ultraviolet()

    result = [
        aastex.Variable("numFrames", len(frames)),
        aastex.Variable("numFramesSaa", sum(f["saa"] == "1" for f in frames)),
        aastex.Variable("numTracks", len(fits)),
        aastex.Variable("numFlatTracks", sum(f.flat for f in fits)),
        aastex.Variable("numFlatTracksSji", sji.num_flat),
        aastex.Variable(
            "numFlatTracksGaussian",
            sum(f.flat for f in tracks.fits("gaussian")),
        ),
        aastex.Variable("sjiSamePixel", f"{sji.same_pixel:.3f}"),
        aastex.Variable("sjiSamePixelError", f"{sji.same_pixel_error:.3f}"),
        aastex.Variable("sjiCriticalDepth", f"{sji.critical_depth[1]:.2f}"),
        aastex.Variable("sjiWidthMax", f"{sji.width_max[1].to_value(u.um):.1f}"),
        aastex.Variable("sjiCriticalDepthError", f"{sji.critical_depth_error:.3f}"),
        aastex.Variable("numComparedTracks", num_compared),
        aastex.Variable("misfitGainSlab", f"{misfit_gain:,.0f}"),
        aastex.Variable("misfitGainPerTrack", f"{misfit_gain / num_compared:.1f}"),
        aastex.Variable(
            "percentBetterSlab",
            f"{100 * sum(c.better for c in comparisons) / num_compared:.0f}",
        ),
        aastex.Variable(
            "percentWorseSlab",
            f"{100 * sum(c.worse for c in comparisons) / num_compared:.0f}",
        ),
        aastex.Variable("misfitQuadraticLoss", f"{misfit['gaussian_quadratic']:,.0f}"),
        aastex.Variable(
            "misfitTiedLoss", f"{misfit['slab_tied'] - misfit['slab']:,.0f}"
        ),
        aastex.Variable("residualBackGaussian", f"{-min(back['gaussian']):.2f}"),
        aastex.Variable("residualBackSlab", f"{max(abs(r) for r in back['slab']):.2f}"),
        aastex.Variable(
            "separabilityLow",
            f"{100 * (min(s.same_pixel_ratio for s in summaries.values()) - 1):.1f}",
        ),
        aastex.Variable(
            "separabilityHigh",
            f"{100 * (max(s.same_pixel_ratio for s in summaries.values()) - 1):.1f}",
        ),
        aastex.Variable("widthResidualMax", f"{residual_away:.2f}"),
        aastex.Variable("widthResidualPeak", f"{residual_near:.2f}"),
        aastex.Variable(
            "thicknessError",
            f"{max(s.thickness_error for s in summaries.values()).to_value(u.um):.1f}",
        ),
        aastex.Variable("widthDepletedChips", _width_depleted_chips()),
        aastex.Variable("depletedNeighborLow", f"{depleted['neighbor_low']:,.0f}"),
        aastex.Variable("depletedNeighborHigh", f"{depleted['neighbor_high']:,.0f}"),
        aastex.Variable("depletedGainLow", f"{depleted['gain_low']:,.0f}"),
        aastex.Variable("depletedGainHigh", f"{depleted['gain_high']:,.0f}"),
        aastex.Variable("depletedGainTrackLow", f"{depleted['gain_track_low']:.1f}"),
        aastex.Variable("depletedGainTrackHigh", f"{depleted['gain_track_high']:.1f}"),
        aastex.Variable("criticalShiftLow", f"{depleted['shift_tc_low']:.2f}"),
        aastex.Variable("criticalShiftHigh", f"{depleted['shift_tc_high']:.2f}"),
        aastex.Variable("widthMaxShiftHigh", f"{depleted['shift_sm_high']:.1f}"),
        aastex.Variable("criticalQuartileLow", f"{np.percentile(tc_flat, 25):.2f}"),
        aastex.Variable("criticalQuartileHigh", f"{np.percentile(tc_flat, 75):.2f}"),
        aastex.Variable("criticalSpreadGroups", f"{_spread_groups():.2f}"),
        aastex.Variable("criticalCampaignLow", f"{campaign_low:.2f}"),
        aastex.Variable("criticalCampaignHigh", f"{campaign_high:.2f}"),
        aastex.Variable(
            "criticalSpreadChips", f"{max(core_means) - min(core_means):.2f}"
        ),
        aastex.Variable("imageVmax", ccd_diffusion.figures._image._vmax),
        aastex.Variable(
            "acceptedIsotropic",
            f"{100 * ccd_diffusion.figures._azimuth._accepted_isotropic():.0f}",
        ),
        aastex.Variable(
            "acceptedRollZero",
            f"{100 * ccd_diffusion.figures._azimuth._accepted(0):.0f}",
        ),
        aastex.Variable("numMixture", _numbers[num_mixture]),
        aastex.Variable("mixtureError", f"{100 * mixture_error:.2f}"),
        aastex.Variable("mixtureDepth", f"{_fraction_mixture:g}"),
        aastex.Variable(
            "ultravioletLow",
            f"{ccd_diffusion.figures._wavelength._ultraviolet[0].to_value(u.nm):.0f}",
        ),
        aastex.Variable(
            "ultravioletHigh",
            f"{ccd_diffusion.figures._wavelength._ultraviolet[1].to_value(u.nm):.0f}",
        ),
        aastex.Variable("ultravioletLength", f"{ultraviolet['length']:.1f}"),
        aastex.Variable("ultravioletWidthLow", f"{ultraviolet['back_low']:.1f}"),
        aastex.Variable("ultravioletWidthHigh", f"{ultraviolet['back_high']:.1f}"),
        aastex.Variable(
            "ultravioletShortfall", f"{100 * ultraviolet['shortfall']:.0f}"
        ),
        aastex.Variable("thickness", f"{tracks.thickness.to_value(u.um):.0f}"),
        aastex.Variable("pixelPitch", f"{tracks.width_pixel.to_value(u.um):.0f}"),
    ]
    for chip, s in summaries.items():
        name = _names[chip]
        result += [
            aastex.Variable(f"widthDepleted{name}", _width_depleted(chip)),
            aastex.Variable(
                f"widthDepleted{name}Gaussian", _width_depleted(chip, "gaussian")
            ),
            aastex.Variable(f"widthMax{name}", f"{s.width_max[1].to_value(u.um):.1f}"),
            aastex.Variable(f"thickness{name}", f"{s.thickness.to_value(u.um):.1f}"),
        ]
    return result
