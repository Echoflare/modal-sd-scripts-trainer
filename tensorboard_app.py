import json
from pathlib import Path

import modal


def load_app_config():
    for path in (Path("config/app.json"), Path("/root/config/app.json")):
        if not path.exists():
            continue
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


app_cfg = load_app_config()
OUTPUT_VOLUME_NAME = str(app_cfg.get("output_volume_name", "sd-scripts-outputs"))
PYTHON_VERSION = str(app_cfg.get("python_version", "3.12"))
if PYTHON_VERSION.lower() == "auto":
    PYTHON_VERSION = "3.12"

output_volume = modal.Volume.from_name(
    OUTPUT_VOLUME_NAME,
    create_if_missing=True,
)

image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .pip_install("tensorboard", "tensorflow-cpu")
    .add_local_file("config/app.json", remote_path="/root/config/app.json", copy=True)
)

app = modal.App("sd-scripts-tensorboard", image=image)
_wsgi_app = None


def build_wsgi_app():
    from tensorboard import program
    from tensorboard.backend.application import TensorBoardWSGIApp

    board = program.TensorBoard()
    board.configure(logdir="/outputs")
    data_provider, deprecated_multiplexer = board._make_data_provider()
    return TensorBoardWSGIApp(
        board.flags,
        board.plugin_loaders,
        data_provider,
        board.assets_zip_provider,
        deprecated_multiplexer,
    )


def reload_volume(environ, start_response):
    try:
        output_volume.reload()
    except Exception as e:
        print(f"volume reload skipped: {e}")
    return _wsgi_app(environ, start_response)


@app.function(
    volumes={"/outputs": output_volume},
    timeout=86400,
    max_containers=1,
    scaledown_window=600,
)
@modal.concurrent(max_inputs=100)
@modal.wsgi_app()
def tensorboard():
    global _wsgi_app
    if _wsgi_app is None:
        print("building TensorBoard WSGI app", flush=True)
        _wsgi_app = build_wsgi_app()
    return lambda environ, start_response: reload_volume(environ, start_response)
