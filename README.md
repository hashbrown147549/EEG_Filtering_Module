# BCI Teaching Modules: Filtering

An interactive Streamlit module that teaches **temporal filtering of EEG** (band-pass, notch,
causal vs zero-phase) for a brain-computer interface course.

## Run it (one line)

```bash
pip install -r requirements.txt && streamlit run app.py
```

Optional: `cp .env.example .env` to set `MNE_DATA` and the port.

---

## User guide

The sidebar is split into four groups, one tab each, so every option is visible without scrolling:
**Data**, **Filter**, **View** and **Colours**. Choices with a few options (source, mains frequency, channel
setup, filter family, notch on/off, zero-phase or causal) are buttons.

1. **Pick data (sidebar, Data tab).**
   - *Synthetic demo*: EEG with 1 to 32 channels of the 10-20 extended layout (choose the **Number of channels** slider; 4 channels = Fz/Cz/Pz/Oz, and smaller setups keep a spread over the back, front and temples), with
     alpha/beta rhythms plus known artifacts: slow drift, 50/60 Hz hum, eye blinks and muscle noise.
     Alpha is strongest at the back (O1/Oz/O2), blinks at the front (Fp1/Fp2) and muscle noise at the temples (T7/T8). Because you know what was added, you can check what
     the filter removed.
   - *Upload your own*: `.csv` (one column per channel, optional `time` column in seconds),
     `.npy` (channels x samples), `.edf` or `.fif`. Enter the sampling rate if the file has none. A slider lets you use only the first N channels of the file.
     A demo CSV can be downloaded from the sidebar to see the expected format.
   - *PhysioNet EEGBCI (MNE)*: a real recording (1 to 32 electrodes, same slider), downloaded once (~3 MB, needs internet). Recorded in
     the US, so the hum is at 60 Hz: move the notch to 60 Hz.
2. **Design the filter (Filter tab).** Optionally start from a **paradigm preset** (resting EEG, motor imagery,
   P300, SSVEP, online causal BCI); each explains why its settings suit that paradigm. Then adjust the parameters:

   | Parameter | What it teaches |
   |---|---|
   | Filter family | Butterworth / Chebyshev I / Bessel / FIR trade-offs |
   | High-pass cutoff | Removing drift vs. destroying slow ERPs |
   | Low-pass cutoff | Removing muscle noise vs. losing beta/gamma |
   | Order | Roll-off steepness vs. ringing |
   | Passband ripple (Chebyshev) | Steeper edges bought with ripple |
   | FIR taps | Transition width vs. length |
   | Notch on/frequency/Q | Removing mains hum without collateral damage |
   | Zero-phase | Offline-only trick vs. real-time causal filtering |

3. **Choose what to look at (View tab).** Channel (any of the 32 electrodes), window length/start and PSD frequency range.
   **Colours tab.** Pick a palette for all line graphs (time, spectrum and all-channels view): Default, Ocean, Sunset,
   Violet, Contrast or Colour-blind safe (Okabe-Ito). Choose **Custom** to set the raw, filtered and filter-gain colours
   yourself with colour pickers; Custom starts from the palette that was active.
4. **Read the two linked plots.** Time-domain (raw vs filtered) and frequency-domain (PSD before/after,
   the filter's gain as a dashed line, the passband shaded). Both always use the same channel, window and
   filter. The four numbers on top summarise the effect.
5. **Scalp map tab.** Two topographic maps (raw vs filtered, one shared colour scale) over the 32-electrode
   layout: alpha power, mains hum, peak amplitude (blinks + drift) or RMS. It shows *where* on the head the
   filter acts: alpha stays at the back, hum drops everywhere, blinks at the front only partly shrink.
6. **All channels tab.** An EEG-browser view of every channel for the chosen window (raw grey, filtered green),
   with region filter (frontal / central / posterior), raw/filtered toggle and row-spacing control.
7. **Challenge tab.** A scored clean-up game on the selected channel. *Offline analysis* rewards removing hum,
   drift and muscle noise while keeping the 4-30 Hz rhythms. *Online BCI* also requires a causal filter with
   little delay. The score updates live, hints say what to try next, and a reference solution can be applied.
8. **Explain tab.** Live warnings about your current settings, nine common questions.
9. **Export tab.** Download the **filtered recording as an EDF file** (all channels, microvolts, filter settings stored
   in the file header; opens in MNE, EDFbrowser, EEGLAB), the parameters (JSON), and a standalone Python script
   (numpy + scipy only) that applies exactly the same filter to your own `.npy` recording.

---

## Developer guide

```
app.py                         shared entry point (module selector)
modules/__init__.py            MODULES registry: add one line per module
modules/filtering/
    processing.py              filter design, application, PSD, metrics (numpy/scipy only)
    data.py                    synthetic data, CSV/NPY/EDF/FIF loaders, MNE EEGBCI loader
    plots.py                   the Plotly figures (time, PSD, scalp map, all-channel viewer) and the line colour palettes
    analysis.py                scalp-map metrics, hum detection, region lookup, challenge scoring
    presets.py                 paradigm presets (pure data)
    explain.py                 Q&A and live diagnostics (pure data/logic)
    export.py                  JSON + standalone script export
    edf.py                     numpy-only EDF writer for the filtered recording
    ui.py                      Streamlit page, render() is the entry point
tests/test_filtering.py        core filtering tests
tests/test_extras.py           scalp map, presets, challenge, figure and palette tests
tests/test_ui.py               headless Streamlit tests: sidebar tabs, preset buttons, palette recolouring
```

**Design notes**

- `processing.py` has no Streamlit or MNE import. The exported script embeds this very file, so the
  exported filter is identical to what the app shows (verified by a test).
- IIR filters use second-order sections (`sos`) for numerical stability. Zero-phase uses
  `sosfiltfilt`/`filtfilt`, which doubles the effective attenuation; `frequency_response` accounts for that.
- The whole recording is filtered and then cropped to the window, to avoid filter start-up transients.
- Line colours live in `PALETTES` in `plots.py`; each figure function takes an optional `colors` dict (`raw`, `filt`, `resp`). To add a palette, add one entry there.
- Widget keys are prefixed `flt_` so modules merged into the shared repo do not collide.

**Adding your module to the shared app:** create `modules/<name>/ui.py` with a `render()` function and
add `"My module": "modules.<name>.ui:render"` to `MODULES`.

**Tests**

```bash
python -m pytest -q
```

Covered: pass/stop-band behaviour for all four families, notch depth, zero-phase vs causal lag,
frequency response vs theory and measurement, parameter validation, short-signal errors, synthetic data
and upload round-trips, exact reproduction by the exported script, hum detection, scalp-map metrics,
preset validity, EDF round-trip (including reading it back with MNE), challenge scoring (including the causal-only rule), figure construction, line palettes, and the page itself (sidebar tabs, preset buttons, palette recolouring).

**Limitations**

- Uploads are truncated to 32 channels and 120 s (and the scalp map needs at least 4 standard electrode names) to keep the UI responsive.
- The CSV `time` column is assumed to be in seconds.
- The PhysioNet loader needs internet on first use.
- EDF export is 16-bit with a per-channel range (quantisation error below 0.003 % of each channel's peak). A final partial
  second is padded with the last value, so the file can be up to 1 s longer than the source.
- The scalp map needs standard 10-20 electrode names; other channel names are left off the map.
- Challenge scores use the full recording of the selected channel, and are meant for teaching, not grading real pipelines.
