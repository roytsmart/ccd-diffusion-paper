import aastex
import ccd_diffusion

__all__ = [
    "discussion",
]


def discussion() -> aastex.Section:
    result = aastex.Section("Discussion", label="sec:discussion")
    result.escape = False
    result.append(r"""
At the back surface, where \UV\ photons are absorbed, the tracks give the
kernel directly: on \SJI\ the field-free layer is \sjiCriticalDepth\ of
the thickness, the cloud is \sjiWidthMax\ $\mu$m wide, and the same-pixel
probability is $\sjiSamePixel \pm \sjiSamePixelError$, the quantity that
enters the variance of a \UV\ image.
Deeper in the sensor the tracks see a spread of under a micron,
$\sigma_d$, that a purely field-free kernel would neglect.
It is about what the drift-time diffusion across the depleted thickness
plus the micron-scale ionization column of the track itself should give,
and it is small compared with the back-surface spread, so it has little
effect on \UV\ imaging.
It cannot be left out of the fit, though: without it the wedge stretches
to absorb the floor and $t_c$ comes out too large, which is why
Equation~\ref{eq:width} carries it from the start.

The \FUV{}1 \CCD\ is narrower than the other three, at the back surface
and in the fitted $\sigma_\text{max}$ alike, and \NUV\ sits between it and
the \FUV{}2 and \SJI\ pair.
We have no explanation beyond chip-to-chip variation of the field-free
thickness, which depends on the resistivity of the wafer and the applied
bias; the same measurement on \AIA\ \CCD{}s, which are of the same
design, would show whether such variation is common.

The slab model ties the width of the cloud at the back surface to the
thickness of the field-free layer, so the tracks measure the thickness of
the sensor, and they find it thinner than designed:
\thicknessFuvOne\ to \thicknessFuvTwo\ $\mu$m against \thickness, with
\FUV{}1 thinnest.
Fixing it at \thickness\ $\mu$m costs the fits more than the shape of the
cloud gains them, so the tracks do not allow both the thickness of the
design and a back surface that reflects all the charge reaching it.
Either the sensors were thinned further than designed, or the back
surface recombines part of the charge that reaches it
\cite{Pavlov1999}, which removes the electrons that would have spread the
farthest and narrows the cloud most where it is widest.
The two could be told apart by a sensor of known thickness, or by the
shape of the cloud near the back surface, which recombination changes and
a thinner sensor does not.

Figure~\ref{fig:wavelength} turns the kernel into the quantity an
instrument designer needs, the width of the charge cloud of a photon, by
averaging it over the depth at which a photon of each wavelength is
absorbed in silicon.
Across the whole ultraviolet the absorption length is at most
\ultravioletLength\ $\mu$m, a small part of the field-free layer, so every
photon leaves nearly the cloud of charge created at the back surface,
\ultravioletWidthLow\ to \ultravioletWidthHigh\ $\mu$m wide depending on
the \CCD.
Only in the visible and the soft X-rays, where photons reach the
depletion region, does the cloud narrow, and near the band gap the sensor
is nearly transparent.
The spread between the four \CCD{}s is the spread a designer should
expect between sensors of one design.

Three systematics deserve comment.
First, the tracks are left by protons that deposit thousands of electrons
per row, whereas a \UV\ photon liberates one to three.
In thick, fully depleted sensors, slow protons leave tracks visibly
widened by the mutual repulsion of that charge \cite{Grosson2023}, and if
the same occurred in the field-free layer here the tracks would
overestimate the single-photon kernel.
The tracks themselves can test this, by comparing the kernels of faint and
bright tracks, and that comparison is the first thing to add.
Second, the depth assignment assumes every flat track crosses the full
thickness of the sensor; a track that entered or left through the edge of
the field-free layer, or that was clipped by the Bragg cut at one end,
would have its depths compressed.
The agreement between the model-free and parametric profiles, and between
campaigns, suggests such tracks are rare, but a validation on synthetic
tracks injected into real frames is the way to bound it.
Third, the stray charge of Section~\ref{sec:results}, from hits that
touch a track and are cut out with it, is kept out of the same-pixel
profile by the median but not out of the widths of Figure~\ref{fig:stacked}
nor the $\sigma_d$ scan, both of which sum the misfit of every slice.
It is one-sided and it grows with the exposure of the frame, so the floor
of a few tenths of a micron beyond $t_c$ and the $\sigma_d$ of
Equation~\ref{eq:width} are upper bounds on the true spread, and the
campaigns exposed for 15 s, a tenth of the flat tracks, carry twice their
share of it.""")
    result.append(ccd_diffusion.figures.wavelength())
    return result
