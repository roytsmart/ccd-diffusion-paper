import numpy as np
import scipy.integrate
import matplotlib.pyplot as plt
import astropy.units as u
import named_arrays as na
import optika
import aastex
import ccd_diffusion

__all__ = [
    "wavelength",
]

_chips = {
    "FUV1": "tab:orange",
    "FUV2": "tab:blue",
    "NUV": "tab:green",
    "SJI": "black",
}

_bands = {
    "IRIS FUV": (133, 141) * u.nm,
    "IRIS NUV": (278, 284) * u.nm,
}
"""The passbands of IRIS, shaded for reference."""

_wavelength = na.geomspace(0.15, 1000, axis="wavelength", num=1001) * u.nm
"""The wavelengths plotted, the grid of the companion noise article."""

_ultraviolet = (10, 400) * u.nm
"""The ultraviolet, over which the article quotes the width of the cloud."""


def _length() -> na.AbstractScalarArray:
    """The absorption length of silicon at each of :data:`_wavelength`."""
    length = 1 / optika.chemicals.Chemical("Si").absorption(_wavelength)
    return length.to(u.um)


def _variance(chip: str, z: np.ndarray) -> np.ndarray:
    """
    The variance of the cloud of charge created at each depth, in square
    microns, averaged over the per-track fits of the slab model.

    Parameters
    ----------
    chip
        The CCD, ``FUV1``, ``FUV2``, ``NUV``, or ``SJI``.
    z
        The depth below the back surface in microns.
    """
    tracks = ccd_diffusion.tracks
    flat = tracks.flat(chip)
    D = tracks.thickness.to_value(u.um)
    depth = na.ScalarArray(z / D, axes="depth")
    tc = na.ScalarArray(np.array([f.critical_depth for f in flat]), axes="track")
    sm = na.ScalarArray(u.Quantity([f.width_max for f in flat]), axes="track")
    sigma = tracks.width(depth, tc, sm, tracks.depleted(chip).best)
    variance = np.square(sigma * tracks.width_pixel).mean("track")
    return variance.ndarray.to_value(u.um**2)


def _width(chip: str) -> np.ndarray:
    """
    The standard deviation of the cloud of a photon, in microns, at each of
    :data:`_wavelength`.

    Parameters
    ----------
    chip
        The CCD, ``FUV1``, ``FUV2``, ``NUV``, or ``SJI``.
    """
    D = ccd_diffusion.tracks.thickness.to_value(u.um)
    # the depth at which a photon is absorbed, on a grid fine enough for the
    # nanometer absorption lengths of the ultraviolet
    z = np.concatenate([[0], np.geomspace(1e-4, D, 3000)])
    alpha = 1 / _length().ndarray.value[:, np.newaxis]
    # the distribution of absorption depth among the photons absorbed within
    # the sensor; the rest pass through and are not counted
    pdf = alpha * np.exp(-alpha * z) / (1 - np.exp(-alpha * D))
    variance = scipy.integrate.trapezoid(pdf * _variance(chip, z), z, axis=1)
    return np.sqrt(variance)


def wavelength() -> aastex.Figure:
    """
    The diffusion width of a photon against its wavelength, from the fitted
    width profile of each CCD and the absorption length of silicon.
    """
    tracks = ccd_diffusion.tracks
    length = _length()
    nm = _wavelength.ndarray.value
    energy = _wavelength.to(u.eV, equivalencies=u.spectral()).ndarray.value

    fig, ax = plt.subplots(
        figsize=(6.5, 3.2),
        constrained_layout=True,
    )
    for chip, color in _chips.items():
        if not tracks.flat(chip):
            continue
        ax.plot(nm, _width(chip), color=color, label=chip)

    ax_length = ax.twinx()
    ax_length.plot(nm, length.ndarray.value, color="gray", linestyle=":", linewidth=0.8)
    ax_length.set_yscale("log")
    ax_length.set_ylim(1e-3, 1e3)
    ax_length.set_ylabel(r"absorption length ($\mu$m), dotted", color="gray")
    ax_length.tick_params(axis="y", colors="gray")
    # the photon energy along the top, as in the companion article
    ax_energy = ax.twiny()
    ax_energy.plot(energy, np.full_like(energy, np.nan))
    ax_energy.set_xscale("log")
    ax_energy.set_xlim(energy[0], energy[-1])
    ax_energy.set_xlabel("energy (eV)")
    for name, (lo, hi) in _bands.items():
        ax.axvspan(lo.value, hi.value, color="0.9", zorder=0)
        ax.text(
            np.sqrt(lo.value * hi.value),
            0.15,
            name,
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=6,
            color="0.4",
        )
    ax.set_xscale("log")
    ax.set_xlim(nm[0], nm[-1])
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylim(0, 6)
    ax.set_ylabel(r"diffusion width $\sigma$ ($\mu$m)")
    ax.legend(fontsize=6, loc="lower left", ncol=2)

    result = aastex.Figure("wavelength", position="htb!")
    result.add_fig(fig, width=None)
    result.add_caption(aastex.NoEscape(r"""
The width of the charge cloud a photon leaves in each \CCD, against the
wavelength of the photon.
The width is the standard deviation of the cloud along one axis.
A photon is absorbed at a random depth, exponentially distributed with the
absorption length of silicon (gray dotted, from the tabulated optical constants
\cite{Palik1985,Henke1993}), and the charge it liberates spreads with the
variance of Equation~\ref{eq:width} at that depth, averaged over the
per-track fits of the slab model on each \CCD.
The curve is the square root of that variance averaged over depth,
weighted by the fraction of photons absorbed at each depth; photons that
pass through the \thickness\ $\mu$m of silicon are not counted.
The fits rather than the model-free widths of Figure~\ref{fig:stacked}b
give it, since the width a single Gaussian finds in each depth bin falls
short of the standard deviation of a cloud with exponential tails.
Across the ultraviolet, from \ultravioletLow\ to \ultravioletHigh\ nm, the
absorption length is at most \ultravioletLength\ $\mu$m, a small part of the
field-free layer, so the width is within \ultravioletShortfall\% of that of
the charge created at the back surface, the square root of
$\sigma_\text{max}^2 + \sigma_d^2$ averaged over the fits.
In the visible and in the soft X-rays the photons penetrate to the
depletion region and the cloud narrows.
Near the band gap silicon is nearly transparent, and the few photons
absorbed are spread through its thickness."""))
    return result
