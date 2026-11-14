"""Export of the current configuration as JSON and as a standalone Python script."""

import inspect
import json
import pprint

from . import processing


def params_json(params, fs, source, channel):
    return json.dumps(
        {"module": "filtering", "source": source, "channel": channel, "fs_hz": fs, "filter": params.to_dict()},
        indent=2,
    )


def config_snippet(params, fs):
    return (
        "# ---------------------------------------------------------------------------\n"
        "# Configuration exported from the BCI filtering teaching module\n"
        "# ---------------------------------------------------------------------------\n"
        f"FS = {float(fs)!r}  # sampling rate in Hz\n"
        f"PARAMS = FilterParams(**{pprint.pformat(params.to_dict(), sort_dicts=False)})\n"
    )


_MAIN = '''

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("usage: python exported_filter.py recording.npy   # array: channels x samples")
    x = np.load(sys.argv[1])
    y = apply_filter(x, PARAMS, FS)
    np.save("filtered.npy", y)
    print(f"Filtered {x.shape} at {FS:g} Hz -> filtered.npy")
'''


def standalone_script(params, fs):
    """A script that needs only numpy + scipy and reproduces the filter exactly.

    It embeds the app's own processing module, so results are identical by construction.
    """
    return inspect.getsource(processing) + "\n\n" + config_snippet(params, fs) + _MAIN
