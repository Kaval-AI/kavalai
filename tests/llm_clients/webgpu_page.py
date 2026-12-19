"""A real browser with WebGPU, serving the docs chatbot demo, for live tests.

The in-browser stack has three layers: ``BrowserLLMClient`` in Python, the
``window.kavalBrowserLLM`` bridge in ``webwidget/kaval-playground.js``, and
WebLLM running the model on the GPU. Unit tests replace the bridge; these
helpers run all three in headless Chromium, so a test can drive the demo the
way a reader does.

The page is built from the sources, not from the built docs: a wheel of the
current checkout, the ``webwidget/`` scripts, and the demo partial
``docs/_includes/chatbot-demo.html`` verbatim. Pyodide, WebLLM and the model
weights come from their CDNs. The browser profile is kept in
``~/.cache/kavalai-tests/webgpu-chromium``, so the model (about 1.9 GB) is
downloaded on the first run only.
"""

import functools
import http.server
import json
import platform
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROFILE = Path.home() / ".cache" / "kavalai-tests" / "webgpu-chromium"
WIDGET_FILES = (
    "kaval-playground.js",
    "kaval-playground.css",
    "kaval-chat.js",
    "kaval-chat.css",
)


def chromium_arguments() -> list[str]:
    """Headless Chromium hides WebGPU unless asked, and on macOS falls back to
    a software adapter without FP16 unless pointed at Metal."""
    arguments = ["--enable-unsafe-webgpu"]
    if platform.system() == "Darwin":
        arguments.append("--use-angle=metal")
    else:
        arguments += ["--use-angle=vulkan", "--enable-features=Vulkan"]
    return arguments


def build_site(site: Path) -> None:
    """The demo page, the widget scripts and a wheel of the checkout."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is needed to build the kavalai wheel")
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(site), str(REPO)],
        check=True,
        capture_output=True,
    )
    (wheel,) = site.glob("kavalai-*.whl")
    for name in WIDGET_FILES:
        shutil.copy2(REPO / "webwidget" / name, site / name)
    config = {"wheelName": wheel.name}
    (site / "playground-config.js").write_text(
        f"window.KAVAL_PLAYGROUND_CONFIG = {json.dumps(config)};\n"
    )
    demo = (REPO / "docs" / "_includes" / "chatbot-demo.html").read_text()
    (site / "index.html").write_text(
        "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>\n"
        "<link rel='stylesheet' href='kaval-playground.css'>\n"
        "<link rel='stylesheet' href='kaval-chat.css'>\n"
        "<script src='playground-config.js'></script>\n"
        "<script src='kaval-playground.js'></script>\n"
        "<script src='kaval-chat.js'></script>\n"
        f"</head><body>\n{demo}\n<div id='probe'></div>\n</body></html>\n"
    )


@contextmanager
def serve(directory: Path) -> Iterator[str]:
    """Serve a folder over HTTP: the playground refuses ``file://`` pages."""

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    handler = functools.partial(QuietHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()


GPU_ADAPTER = """async () => {
    if (!navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;
    return {
        vendor: adapter.info ? adapter.info.vendor : "",
        f16: adapter.features.has("shader-f16"),
    };
}"""

REPLIES = (
    "#chatbot-chat .kaval-chat-msg--assistant "
    ".kaval-chat-bubble:not(.kaval-chat-typing)"
)
ERRORS = "#chatbot-chat .kaval-chat-msg--error .kaval-chat-bubble"
