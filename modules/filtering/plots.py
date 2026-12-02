"""Plotly figures for the two linked plots."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------- colour palettes for the line graphs
# Each palette colours the three kinds of line: the raw signal, the filtered signal and the filter gain curve.
PALETTES = {
    "Default": dict(raw="#8a97a6", filt="#0b6e4f", resp="#c2410c"),
    "Ocean": dict(raw="#94a3b8", filt="#0369a1", resp="#0d9488"),
    "Sunset": dict(raw="#a8a29e", filt="#be123c", resp="#d97706"),
    "Violet": dict(raw="#9ca3af", filt="#6d28d9", resp="#db2777"),
    "Contrast": dict(raw="#9ca3af", filt="#111827", resp="#dc2626"),
    "Colour-blind safe": dict(raw="#8c8c8c", filt="#0072b2", resp="#d55e00"),  # Okabe-Ito blue and vermillion
}
DEFAULT_PALETTE = "Default"
CUSTOM_PALETTE = "Custom"
LINE_ROLES = (("raw", "Raw"), ("filt", "Filtered"), ("resp", "Filter gain"))

RAW_COLOR = PALETTES[DEFAULT_PALETTE]["raw"]
FILT_COLOR = PALETTES[DEFAULT_PALETTE]["filt"]
RESP_COLOR = PALETTES[DEFAULT_PALETTE]["resp"]


def resolve_colors(colors=None):
    """Complete palette dict (raw, filt, resp, band). Missing or invalid entries fall back to the default palette."""
    base = PALETTES[DEFAULT_PALETTE]
    colors = colors or {}
    out = {}
    for role in base:
        value = colors.get(role)
        out[role] = value if _is_hex(value) else base[role]
    out["band"] = hex_to_rgba(out["filt"], 0.10)
    return out


def _is_hex(value):
    return isinstance(value, str) and len(value) == 7 and value[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in value[1:])


def hex_to_rgba(color, alpha):
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def time_figure(t, raw, filt, ch_name, colors=None):
    """Plot 1: raw vs filtered signal in the selected window."""
    c = resolve_colors(colors)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=raw, name="Raw", line=dict(color=c["raw"], width=1)))
    fig.add_trace(go.Scatter(x=t, y=filt, name="Filtered", line=dict(color=c["filt"], width=1.6)))
    fig.update_layout(
        title=f"Time domain, channel {ch_name}",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (µV)",
        template="plotly_white",
        height=400,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.12, x=0),
        hovermode="x unified",
    )
    return fig


def psd_figure(f, p_raw, p_filt, f_resp, resp_db, params, fs, f_max, colors=None):
    """Plot 2: PSD before/after, the filter's response and the passband."""
    c = resolve_colors(colors)
    nyq = fs / 2
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    lo = params.low_cut if params.low_cut > 0 else 0.0
    hi = params.high_cut if 0 < params.high_cut < nyq else nyq
    fig.add_vrect(x0=lo, x1=min(hi, f_max), fillcolor=c["band"], line_width=0, layer="below")
    if params.notch_on:
        fig.add_vline(x=params.notch_freq, line=dict(color=c["resp"], width=1, dash="dot"))

    fig.add_trace(
        go.Scatter(x=f, y=np.maximum(p_raw, 1e-12), name="Raw PSD", line=dict(color=c["raw"], width=1.5)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=f, y=np.maximum(p_filt, 1e-12), name="Filtered PSD", line=dict(color=c["filt"], width=2)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=f_resp, y=resp_db, name="Filter gain (dB)",
            line=dict(color=c["resp"], width=1.5, dash="dash"),
        ),
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, f_max])
    fig.update_yaxes(title_text="PSD (µV²/Hz)", type="log", secondary_y=False)
    fig.update_yaxes(title_text="Gain (dB)", range=[-80, 6], showgrid=False, secondary_y=True)
    fig.update_layout(
        title="Frequency domain (same window)",
        template="plotly_white",
        height=400,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.12, x=0),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------- scalp map and all-channel viewer
HEAD_R = 1.15


def _rgb(color):
    return [int(v) for v in color[color.index("(") + 1:color.index(")")].split(",")[:3]]


def _interpolate(coords, vals, n=70):
    """Smooth map of one value per electrode on a grid, NaN outside the head."""
    from scipy.interpolate import RBFInterpolator

    gx = np.linspace(-1.25, 1.25, n)
    gy = np.linspace(-1.25, 1.25, n)
    xx, yy = np.meshgrid(gx, gy)
    if np.ptp(vals) < 1e-9:
        z = np.full(xx.shape, float(vals[0]))
    else:
        rbf = RBFInterpolator(coords, vals, kernel="thin_plate_spline", smoothing=1e-3)
        z = rbf(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        z = np.clip(z, vals.min(), vals.max())
    z[np.hypot(xx, yy) > HEAD_R] = np.nan
    return gx, gy, z


def topomap_figure(coords, names, raw_vals, filt_vals, unit, selected=None, colorscale="Viridis"):
    """Two scalp maps (raw, filtered) on one shared colour scale. `selected` = index into coords."""
    from plotly.colors import sample_colorscale

    coords = np.asarray(coords, dtype=float)
    raw_vals, filt_vals = np.asarray(raw_vals, float), np.asarray(filt_vals, float)
    both = np.concatenate([raw_vals, filt_vals])
    vmin, vmax = float(np.nanmin(both)), float(np.nanmax(both))
    if vmax - vmin < 1e-9:
        vmin, vmax = vmin - 0.5, vmax + 0.5

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Raw", "Filtered"), horizontal_spacing=0.03)
    interpolate = len(names) >= 6
    for col, vals in ((1, raw_vals), (2, filt_vals)):
        if interpolate:
            gx, gy, z = _interpolate(coords, vals)
            fig.add_trace(
                go.Heatmap(x=gx, y=gy, z=z, zmin=vmin, zmax=vmax, colorscale=colorscale, hoverinfo="skip",
                           showscale=(col == 2), colorbar=dict(title=unit, len=0.85)),
                row=1, col=col,
            )
        cols = sample_colorscale(colorscale, list((vals - vmin) / (vmax - vmin)))
        text_cols = ["#ffffff" if (0.299 * r + 0.587 * g + 0.114 * b) < 150 else "#111827" for r, g, b in map(_rgb, cols)]
        line_cols = ["#ffffff"] * len(names)
        line_w = [1.5] * len(names)
        if selected is not None:
            line_cols[selected], line_w[selected] = "#000000", 4
        fig.add_trace(
            go.Scatter(
                x=coords[:, 0], y=coords[:, 1], mode="markers+text", text=list(names), textposition="middle center",
                textfont=dict(size=8, color=text_cols),
                marker=dict(size=27, color=cols, line=dict(color=line_cols, width=line_w)),
                customdata=vals, hovertemplate="%{text}: %{customdata:.1f} " + unit + "<extra></extra>",
                showlegend=False,
            ),
            row=1, col=col,
        )
        # head outline: circle, nose, ears
        fig.add_shape(type="circle", x0=-HEAD_R, y0=-HEAD_R, x1=HEAD_R, y1=HEAD_R, line=dict(color="#374151", width=2), row=1, col=col)
        fig.add_shape(type="path", path=f"M -0.14,{HEAD_R - 0.01} L 0,{HEAD_R + 0.18} L 0.14,{HEAD_R - 0.01}",
                      line=dict(color="#374151", width=2), row=1, col=col)
        for sx in (-1, 1):
            fig.add_shape(type="circle", x0=min(sx * HEAD_R, sx * (HEAD_R + 0.1)), x1=max(sx * HEAD_R, sx * (HEAD_R + 0.1)),
                          y0=-0.16, y1=0.16, line=dict(color="#374151", width=2), row=1, col=col)
    fig.update_xaxes(visible=False, range=[-1.45, 1.45])
    fig.update_yaxes(visible=False, range=[-1.3, 1.45])
    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_yaxes(scaleanchor="x2", scaleratio=1, row=1, col=2)
    fig.update_layout(template="plotly_white", height=470, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def stacked_figure(t, raw, filt, names, spacing, show="Raw + filtered", selected=None, colors=None):
    """EEG-browser view: one row per channel, each trace centred on its own median."""
    c = resolve_colors(colors)
    n = len(names)
    fig = go.Figure()
    offsets = [-i * spacing for i in range(n)]
    for i, name in enumerate(names):
        for sig, label, color, width, on in (
            (raw[i], "Raw", c["raw"], 0.8, show in ("Raw + filtered", "Raw")),
            (filt[i], "Filtered", c["filt"], 1.2, show in ("Raw + filtered", "Filtered")),
        ):
            if not on:
                continue
            sig = np.asarray(sig, float)
            fig.add_trace(
                go.Scatter(
                    x=t, y=sig - np.median(sig) + offsets[i], mode="lines", name=label, legendgroup=label,
                    showlegend=(i == 0), line=dict(color=color, width=width),
                    customdata=sig - np.median(sig), hovertemplate=name + ": %{customdata:.1f} µV<extra>" + label + "</extra>",
                )
            )
    ticktext = [f"<b>{nm}</b>" if nm == selected else nm for nm in names]
    fig.update_yaxes(tickmode="array", tickvals=offsets, ticktext=ticktext, range=[-(n - 1) * spacing - spacing, spacing],
                     showgrid=True, gridcolor="#eef0f3", zeroline=False)
    fig.update_xaxes(title_text="Time (s)")
    fig.update_layout(
        template="plotly_white", height=int(min(900, max(360, 70 + 24 * n))), margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.05, x=0), hovermode="closest",
        title=f"All channels (row spacing {spacing:g} µV)",
    )
    return fig
