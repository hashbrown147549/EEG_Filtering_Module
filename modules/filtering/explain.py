"""Content of the 'Explain' panel: questions and answers and live diagnostics.

Pure data/logic (no Streamlit import) so it can be unit-tested.
"""

QA = [
    (
        "Can a filter remove eye blinks?",
        "Only partly. A blink is a slow, large wave (roughly 1-8 Hz), which overlaps the frequencies of real "
        "EEG, so a band-pass cannot tell them apart. Open the Scalp map tab and pick 'Peak amplitude': drift "
        "disappears after filtering but the front electrodes keep most of their blink. Proper removal uses "
        "ICA, regression against an eye channel, or rejecting the contaminated trials.",
    ),
    (
        "Why does a BCI need filtering at all?",
        "EEG is tiny (microvolts) and buried in things that are not brain activity: slow electrode "
        "drift, eye blinks, muscle noise and mains hum. Filters keep the frequency range that carries "
        "the signal you decode (for example 8-30 Hz mu/beta for motor imagery) and suppress the rest, "
        "which makes features cleaner and classifiers more reliable.",
    ),
    (
        "How do I choose the band-pass edges?",
        "Match them to the paradigm. Motor imagery: about 8-30 Hz. SSVEP: around the stimulus "
        "frequencies and harmonics. P300 / ERPs: roughly 0.1-30 Hz, since these are slow waves. "
        "A high-pass above ~1 Hz distorts slow components; a low-pass below ~30 Hz removes beta.",
    ),
    (
        "What does the notch filter do, and what does Q mean?",
        "A notch removes one narrow frequency, usually mains hum (50 Hz in India and Europe, 60 Hz in "
        "the Americas). Q = centre frequency / bandwidth. High Q = narrow notch (little collateral damage, "
        "but sensitive to hum drifting from exactly 50 Hz). Low Q = wide notch that also eats nearby EEG.",
    ),
    (
        "Butterworth, Chebyshev, Bessel or FIR?",
        "Butterworth: maximally flat passband, a good default. Chebyshev I: steeper roll-off for the same "
        "order but ripples in the passband. Bessel: gentle roll-off but the most constant delay (least "
        "waveform distortion when causal). FIR (Hamming): always stable and can be exactly linear-phase, "
        "but needs many taps for sharp low-frequency edges.",
    ),
    (
        "What is the difference between zero-phase and causal filtering?",
        "Causal filters only use past samples, so they work in real time but delay and distort the "
        "waveform (phase lag). Zero-phase filtering runs the filter forward and backward (filtfilt): "
        "no lag, but it needs future samples, so it is for offline analysis only. It also squares the "
        "magnitude response, so a -3 dB edge becomes -6 dB.",
    ),
    (
        "What does the filter order change?",
        "Higher order means a steeper roll-off at each band edge (roughly 20 dB per decade per order) "
        "but longer ringing and transients. Compare orders 2 and 8 on the dashed gain curve and in "
        "the time plot around the blinks.",
    ),
    (
        "Why is the whole recording filtered, not only the window I see?",
        "Filters start with a transient at the beginning of the data. Filtering the full record and "
        "then cropping the window avoids showing those edge artifacts, which is what you would do "
        "with continuous EEG in practice.",
    ),
    (
        "How do I read the PSD plot?",
        "Grey = raw spectrum, green = after filtering, dashed orange (right axis) = the filter's "
        "gain in dB. The green shaded area is the passband. Peaks that the dashed line pushes down "
        "(50 Hz hum, low-frequency drift) should disappear from the green curve.",
    ),
]

def diagnostics(p, fs):
    """Live feedback on the current settings. Returns a list of (level, message)."""
    nyq = fs / 2
    has_low = p.low_cut > 0
    has_high = 0 < p.high_cut < nyq
    out = []

    if p.zero_phase:
        out.append(("info", "Zero-phase is on: perfect for offline analysis, but it uses future samples, "
                            "so it cannot be used in a real-time BCI."))
    else:
        out.append(("info", "Causal filtering is on: usable online, but the output is delayed and the "
                            "waveform is distorted. Bessel distorts least."))
        if int(p.order) >= 8 and p.family != "FIR (Hamming)":
            out.append(("warning", "High-order causal IIR filters ring strongly after sharp events such as blinks."))

    if p.low_cut > 1.0:
        out.append(("warning", f"A {p.low_cut:g} Hz high-pass removes slow cortical potentials (e.g. P300)."))
    if has_high and p.high_cut < 30:
        out.append(("warning", f"A {p.high_cut:g} Hz low-pass cuts part of the beta band (13-30 Hz)."))
    if not has_low:
        out.append(("warning", "No high-pass: slow drift stays in the signal and can dominate the amplitude."))

    in_band = (not has_low or p.notch_freq > p.low_cut) and (not has_high or p.notch_freq < p.high_cut)
    if not p.notch_on and in_band:
        out.append(("warning", f"{p.notch_freq:g} Hz lies inside the passband and the notch is off. "
                               "Mains hum will pass through."))
    if p.notch_on and p.notch_q < 10:
        out.append(("warning", f"Notch Q={p.notch_q:g} gives a {p.notch_freq / p.notch_q:.1f} Hz wide notch "
                               "that also removes nearby EEG."))

    if p.family == "FIR (Hamming)" and has_low:
        transition = 3.3 * fs / (int(p.fir_taps) | 1)
        if transition > p.low_cut:
            out.append(("warning", f"The FIR transition band is about {transition:.1f} Hz, wider than the "
                                   f"{p.low_cut:g} Hz high-pass edge. Use more taps."))
    if p.family == "Chebyshev I" and p.ripple_db > 3:
        out.append(("warning", "More than 3 dB of passband ripple visibly distorts amplitudes."))
    return out
