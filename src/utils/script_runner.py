"""Helper utilities to execute existing standalone model scripts cleanly from pipelines."""

from __future__ import annotations

import contextlib
import io
import runpy
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_model_script(script_path: str | Path) -> tuple[dict[str, Any], str]:
    """Execute a team model script via runpy with non-blocking matplotlib and captured stdout."""
    path = Path(script_path).resolve()
    orig_show = plt.show
    plt.show = lambda *args, **kwargs: None

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ns = runpy.run_path(str(path), run_name="__main__")
    finally:
        plt.close("all")
        plt.show = orig_show

    output_text = buf.getvalue()
    if output_text:
        print(output_text, end="")
    return ns, output_text
