"""Qwen-Image 2.1 server: the ``/v1/images/generations`` contract over stable-diffusion.cpp.

Runs a quantized Qwen-Image 2.1 through ``sd-cli``, the command-line program
of `stable-diffusion.cpp <https://github.com/leejet/stable-diffusion.cpp>`_,
with a Turbo LoRA that renders in 8 steps. Each render is its own
``sd-cli`` run, so every render loads the weights and an idle server holds no
model in memory.

**The weights are licensed for research or evaluation only.** Commercial use
needs a separate license from Qwen. See
https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE.

Run it with ``imagewright serve --backend qwen``. It needs the ``serve``
extra, an ``sd-cli`` program and the weight files :data:`VARIANTS` names, which
it reads from the Hugging Face cache and never downloads.

Environment variables
---------------------
``QwenServer.from_env`` reads these.

QWEN_SD_CLI       Path to sd-cli (default: ``sd-cli`` on the PATH)
QWEN_MODEL        base (default): Qwen-Image 2.1, 8 steps | uncensored: a
                  third-party version, 4 or 8 steps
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.Image import Image as PILImage

from imagewright._serving import SERVE_MODULES, env_output_dir, image_reply, require_modules
from imagewright.client import MissingExtraError
from imagewright.sdxl_server import parse_size

#: Not probed by discovery: these weights are research-only, so a client has to name the server.
DEFAULT_PORT = 8093


@dataclass(frozen=True)
class Variant:
    """One Qwen-Image 2.1 model the server can run, with its Turbo LoRAs.

    Files are ``(Hugging Face repo, path in the repo)``.

    :param served_id: The id ``/health`` and ``/v1/models`` report.
    :param model: The GGUF model file.
    :param turbo: Turbo LoRA for each step count one was trained for.
    :param sampling: The ``sd-cli`` sampling options those LoRAs are published with.
    """

    served_id: str
    model: tuple[str, str]
    turbo: dict[int, tuple[str, str]]
    sampling: tuple[str, ...]

    def files(self) -> dict[str, tuple[str, str]]:
        """Every file a render with this model needs.

        :returns: Files by key: ``model``, ``turbo<steps>``, ``llm`` and ``vae``.
        """
        turbo = {f"turbo{steps}": file for steps, file in self.turbo.items()}
        return {"model": self.model, **turbo, "llm": LLM, "vae": VAE}


_COMFY = "Comfy-Org/Qwen-Image-2.1"
_OMNI = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"

LLM = ("Qwen/Qwen3-VL-8B-Instruct-GGUF", "Qwen3VL-8B-Instruct-Q8_0.gguf")
VAE = (_COMFY, "vae/qwen_image_2.1_vae_bf16.safetensors")

DEFAULT_VARIANT = "base"

#: The models ``QWEN_MODEL`` chooses from.
VARIANTS: dict[str, Variant] = {
    "base": Variant(
        served_id="qwen-image-2.1",
        model=("leejet/Qwen-Image-2.1-GGUF", "qwen_image_2.1-Q8_0.gguf"),
        turbo={8: (_COMFY, "loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors")},
        sampling=("--sampling-method", "euler", "--sigmas", "qwen-image-2.1-turbo"),
    ),
    "uncensored": Variant(
        served_id="qwen-image-2.1-uncensored",
        model=(_OMNI, "omni_v0.2/qwen-image-2.1-omni-v0.2-Q8_0.gguf"),
        turbo={
            4: (_OMNI, "omni_v0.2/chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors"),
            8: (_OMNI, "omni_v0.2/chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors"),
        },
        sampling=("--sampling-method", "er_sde", "--scheduler", "simple"),
    ),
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


def variant_from_env() -> str:
    """The model ``QWEN_MODEL`` names.

    :returns: A key of :data:`VARIANTS`.
    :raises MissingExtraError: When the name is not one of them.
    """
    name = os.environ.get("QWEN_MODEL") or DEFAULT_VARIANT
    if name not in VARIANTS:
        raise MissingExtraError(
            f"unknown QWEN_MODEL {name!r}; choose one of: {', '.join(VARIANTS)}"
        )
    return name


def find_weights(variant: str) -> tuple[dict[str, Path], list[str]]:
    """Look for every file a model needs in the Hugging Face cache.

    :param variant: A key of :data:`VARIANTS`.
    :returns: The files found, by key, and an ``hf download`` command for each one missing.
    """
    found: dict[str, Path] = {}
    fixes: list[str] = []
    for key, (repo, name) in VARIANTS[variant].files().items():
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
        valid ``QWEN_MODEL`` names, the missing ``sd-cli``, or the ``hf download`` command for each missing file.
    """
    require_modules(SERVE_MODULES, "serve", "the Qwen server")
    if find_sd_cli() is None:
        raise MissingExtraError(
            "sd-cli not found; the Qwen server runs it. Get stable-diffusion.cpp from "
            "https://github.com/leejet/stable-diffusion.cpp/releases, then put sd-cli on "
            "the PATH or set QWEN_SD_CLI to its path"
        )
    _, fixes = find_weights(variant_from_env())
    if fixes:
        raise MissingExtraError(
            "the Qwen server is missing model files (licensed for research or evaluation "
            "only). To fix it:\n  " + "\n  ".join(fixes)
        )


def steps_for(variant: str, requested: int | None) -> int:
    """Resolve the step count to one the model has a Turbo LoRA for.

    :param variant: A key of :data:`VARIANTS`.
    :param requested: Per-request step count, or None.
    :returns: The smallest trained count that covers the request, else the largest one.
    """
    trained = sorted(VARIANTS[variant].turbo)
    return next((n for n in trained if n >= (requested or 0)), trained[-1])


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
    :param weights: A file for every key of the variant's :meth:`Variant.files`.
    :param variant: A key of :data:`VARIANTS`.
    :param output_dir: Where ``response_format=filepath`` images go.
    """

    def __init__(
        self,
        *,
        sd_cli: str,
        weights: dict[str, Path],
        variant: str = DEFAULT_VARIANT,
        output_dir: Path | None = None,
    ) -> None:
        self.sd_cli = sd_cli
        self.weights = weights
        self.variant = variant
        self.output_dir = output_dir or env_output_dir()
        self.lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "QwenServer":
        """Build a server from the environment variables in the module docstring.

        :returns: The configured server.
        :raises MissingExtraError: When ``sd-cli`` or a weight file is missing.
        """
        require_extras()
        variant = variant_from_env()
        return cls(sd_cli=find_sd_cli() or "", weights=find_weights(variant)[0], variant=variant)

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
        n = steps_for(self.variant, steps)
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
            *("--cfg-scale", "1.0", *VARIANTS[self.variant].sampling),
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
        :param steps: Requested step count; see :func:`steps_for`.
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
    served_id = VARIANTS[srv.variant].served_id

    app = FastAPI(title="imagewright Qwen-Image server")
    app.state.server = srv

    class ImageGenRequest(BaseModel):
        model: str = served_id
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
        return {"status": "ok", "backend": "qwen", "model": served_id}

    @app.get("/v1/models")
    def list_models():
        """OpenAI-compatible single-model listing."""
        return {
            "object": "list",
            "data": [{"id": served_id, "object": "model", "owned_by": "stable-diffusion.cpp"}],
        }

    @app.post("/v1/images/generations")
    async def generate_image(req: ImageGenRequest):
        """Render in a worker thread and return the image as base64 or a file path."""
        image = await asyncio.to_thread(
            srv.render, req.prompt, req.size, req.seed, req.num_inference_steps
        )
        return image_reply(image, req.response_format, srv.output_dir)

    return app
