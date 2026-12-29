"""Qwen-Image 2.1 server: the ``/v1/images/generations`` contract over stable-diffusion.cpp.

Runs a quantized Qwen-Image 2.1 through ``sd-cli``, the command-line program
of `stable-diffusion.cpp <https://github.com/leejet/stable-diffusion.cpp>`_,
with a Turbo LoRA that renders in 4 or 8 steps. Each render is its own
``sd-cli`` run, so every render loads the weights and an idle server holds no
model in memory.

**The weights are licensed for research or evaluation only.** Commercial use
needs a separate license from Qwen. See
https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE.

Run it with ``imagewright serve --backend qwen``. It needs the ``serve``
extra, an ``sd-cli`` program and the files in :data:`WEIGHTS`, which it reads
from the Hugging Face cache and never downloads.

Environment variables
---------------------
``QwenServer.from_env`` reads these.

QWEN_SD_CLI       Path to sd-cli (default: ``sd-cli`` on the PATH)
QWEN_MODEL        Path to another Qwen-Image 2.1 GGUF file (default: the one in WEIGHTS)
HF_HUB_CACHE      Hugging Face cache (default: ``$HF_HOME/hub``, else
                  ``~/.cache/huggingface/hub``)
IMAGE_OUTPUT_DIR  Where response_format=filepath images go
                  (default: imagewright_images in the system temp directory)
"""

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.Image import Image as PILImage

from imagewright._serving import SERVE_MODULES, env_output_dir, image_reply, require_modules
from imagewright.client import MissingExtraError
from imagewright.sdxl_server import parse_size

#: Not probed by discovery: these weights are research-only, so a client has to name the server.
DEFAULT_PORT = 8093

#: The id ``/health`` and ``/v1/models`` report.
SERVED_MODEL_ID = "qwen-image-2.1"

_OMNI = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"

#: Each file a render needs, as ``(Hugging Face repo, path in the repo)``.
WEIGHTS: dict[str, tuple[str, str]] = {
    "model": (_OMNI, "omni_v0.2/qwen-image-2.1-omni-v0.2-Q8_0.gguf"),
    "turbo4": (_OMNI, "omni_v0.2/chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors"),
    "turbo8": (_OMNI, "omni_v0.2/chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors"),
    "llm": ("Qwen/Qwen3-VL-8B-Instruct-GGUF", "Qwen3VL-8B-Instruct-Q8_0.gguf"),
    "vae": ("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors"),
}

#: sd-cli needs both sides of the image to be a multiple of this.
SIZE_STEP = 32

_LORA_OPEN = re.compile(r"<+(?=lora:)", re.IGNORECASE)


def hub_cache() -> Path:
    """The Hugging Face cache folder.

    :returns: ``HF_HUB_CACHE``, else ``$HF_HOME/hub``, else ``~/.cache/huggingface/hub``.
    """
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"


def find_sd_cli() -> str | None:
    """Locate the ``sd-cli`` program.

    :returns: The path ``QWEN_SD_CLI`` names, else ``sd-cli`` on the PATH; None if there is none.
    """
    return shutil.which(os.path.expanduser(os.environ.get("QWEN_SD_CLI") or "sd-cli"))


def find_weights() -> tuple[dict[str, Path], list[str]]:
    """Look for every file in :data:`WEIGHTS`.

    ``QWEN_MODEL`` replaces the ``model`` file.

    :returns: The files found, by key, and a fix for each one missing.
    """
    found: dict[str, Path] = {}
    fixes: list[str] = []
    for key, (repo, name) in WEIGHTS.items():
        if key == "model" and os.environ.get("QWEN_MODEL"):
            path = Path(os.environ["QWEN_MODEL"]).expanduser()
            if path.is_file():
                found[key] = path
            else:
                fixes.append(f"QWEN_MODEL names {path}, which is not a file")
            continue
        snapshots = hub_cache() / f"models--{repo.replace('/', '--')}" / "snapshots"
        path = next((p for p in snapshots.glob(f"*/{name}") if p.is_file()), None)
        if path is not None:
            found[key] = path
        else:
            fixes.append(f"hf download {repo} {name}")
    return found, fixes


def require_extras() -> None:
    """Check that the Qwen server can run here.

    :raises MissingExtraError: Naming ``pip install "imagewright[serve]"``, the
        missing ``sd-cli``, or the ``hf download`` command for each missing file.
    """
    require_modules(SERVE_MODULES, "serve", "the Qwen server")
    if find_sd_cli() is None:
        raise MissingExtraError(
            "sd-cli not found; the Qwen server runs it. Get stable-diffusion.cpp from "
            "https://github.com/leejet/stable-diffusion.cpp/releases, then put sd-cli on "
            "the PATH or set QWEN_SD_CLI to its path"
        )
    _, fixes = find_weights()
    if fixes:
        raise MissingExtraError(
            "the Qwen server is missing model files (licensed for research or evaluation "
            "only). To fix it:\n  " + "\n  ".join(fixes)
        )


def steps_for(requested: int | None) -> int:
    """Resolve the step count to one the Turbo LoRAs were trained for.

    :param requested: Per-request step count, or None.
    :returns: 8 when more than 4 steps are asked for, else 4.
    """
    return 8 if requested and requested > 4 else 4


def image_dims(size: str | None) -> tuple[int, int]:
    """Parse a size and round each side to a multiple of :data:`SIZE_STEP`.

    :param size: ``"WIDTHxHEIGHT"``; one that does not parse gives 1024x1024.
    :returns: The ``(width, height)`` to render.
    """
    width, height = parse_size(size)
    return (
        max(1, round(width / SIZE_STEP)) * SIZE_STEP,
        max(1, round(height / SIZE_STEP)) * SIZE_STEP,
    )


class QwenServer:
    """The ``sd-cli`` program, the weight files and the render lock behind the Qwen app.

    One render runs at a time under :attr:`lock`.

    :param sd_cli: Path to ``sd-cli``.
    :param weights: A file for every key of :data:`WEIGHTS`.
    :param output_dir: Where ``response_format=filepath`` images go.
    """

    def __init__(
        self, *, sd_cli: str, weights: dict[str, Path], output_dir: Path | None = None
    ) -> None:
        self.sd_cli = sd_cli
        self.weights = weights
        self.output_dir = output_dir or env_output_dir()
        self.lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "QwenServer":
        """Build a server from the environment variables in the module docstring.

        :returns: The configured server.
        :raises MissingExtraError: When ``sd-cli`` or a weight file is missing.
        """
        require_extras()
        return cls(sd_cli=find_sd_cli() or "", weights=find_weights()[0])

    def command(
        self, prompt: str, size: str | None, seed: int | None, steps: int | None, out: Path
    ) -> list[str]:
        """Build the ``sd-cli`` command for one render.

        ``sd-cli`` reads LoRA tags out of the prompt, so a tag in a
        request loses its ``<`` and becomes plain text: it would load a file of
        the caller's choosing.

        :param prompt: Text description of the image.
        :param size: ``"WIDTHxHEIGHT"``; see :func:`image_dims`.
        :param seed: Random seed, or None for a random one.
        :param steps: Requested step count; see :func:`steps_for`.
        :param out: PNG file to write.
        :returns: The argument list.
        """
        n = steps_for(steps)
        width, height = image_dims(size)
        turbo = self.weights[f"turbo{n}"]
        return [
            self.sd_cli,
            *("--diffusion-model", str(self.weights["model"])),
            *("--llm", str(self.weights["llm"])),
            *("--vae", str(self.weights["vae"])),
            *("--lora-model-dir", str(turbo.parent)),
            *("-p", f"{_LORA_OPEN.sub('', prompt)}<lora:{turbo.stem}:1.0>"),
            *("--steps", str(n)),
            # The sampler settings the Turbo LoRAs are published with.
            *("--cfg-scale", "1.0", "--sampling-method", "er_sde", "--scheduler", "simple"),
            *("-W", str(width), "-H", str(height)),
            *("--seed", str(-1 if seed is None else seed)),
            "--diffusion-fa",
            *("-o", str(out)),
        ]

    def render(
        self, prompt: str, size: str | None, seed: int | None, steps: int | None
    ) -> PILImage:
        """Render one image under the lock.

        :param prompt: Text description of the image.
        :param size: ``"WIDTHxHEIGHT"``; one that does not parse gives 1024x1024.
        :param seed: Random seed, or None for a random one.
        :param steps: More than 4 runs 8 steps; anything else runs 4.
        :returns: The rendered image.
        :raises RuntimeError: When ``sd-cli`` fails, with the end of its output.
        """
        with self.lock, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "image.png"
            done = subprocess.run(
                self.command(prompt, size, seed, steps, out),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                check=False,
            )
            if done.returncode != 0 or not out.exists():
                raise RuntimeError(f"sd-cli exited with {done.returncode}: {done.stdout[-2000:]}")
            with Image.open(out) as image:
                return image.convert("RGB")


def create_app(server: QwenServer | None = None) -> Any:
    """Build the FastAPI app.

    ``app.state.server`` is *server*.

    :param server: The program and its files. Default: :meth:`QwenServer.from_env`.
    :returns: A ``fastapi.FastAPI`` app.
    """
    from fastapi import FastAPI  # noqa: PLC0415 - the `serve` extra
    from pydantic import BaseModel  # noqa: PLC0415 - the `serve` extra

    srv = server or QwenServer.from_env()

    app = FastAPI(title="imagewright Qwen-Image server")
    app.state.server = srv

    class ImageGenRequest(BaseModel):
        model: str = SERVED_MODEL_ID
        prompt: str
        n: int = 1
        size: str = "1024x1024"
        quality: str | None = None
        num_inference_steps: int | None = None
        seed: int | None = None
        response_format: str = "b64_json"

    @app.get("/health")
    def health():
        """Liveness probe. Does no model work, so it answers during a render."""
        return {"status": "ok", "backend": "qwen", "model": SERVED_MODEL_ID}

    @app.get("/v1/models")
    def list_models():
        """OpenAI-compatible single-model listing."""
        return {
            "object": "list",
            "data": [
                {"id": SERVED_MODEL_ID, "object": "model", "owned_by": "stable-diffusion.cpp"}
            ],
        }

    @app.post("/v1/images/generations")
    async def generate_image(req: ImageGenRequest):
        """Render in a worker thread and return the image as base64 or a file path."""
        image = await asyncio.to_thread(
            srv.render, req.prompt, req.size, req.seed, req.num_inference_steps
        )
        return image_reply(image, req.response_format, srv.output_dir)

    return app
