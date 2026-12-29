"""The Qwen server: the real FastAPI app and client over a stand-in ``sd-cli`` program.

Only the external program and its weight files are faked. The stand-in is a
real executable that records its arguments and writes a PNG of the size asked.
"""

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from imagewright import ImageBackend, ImageConfig, ImageSynthesizer
from imagewright.cli import cli
from imagewright.discovery import DEFAULT_IMAGE_ENDPOINTS
from imagewright.qwen_server import (
    DEFAULT_PORT,
    VARIANTS,
    QwenServer,
    create_app,
    hub_cache,
    image_dims,
    require_extras,
    steps_for,
)
from tests.conftest import live_server

SD_CLI = """#!{python}
import json, sys
from PIL import Image

args = sys.argv[1:]
with open({log!r}, "a") as f:
    f.write(json.dumps(args) + "\\n")
if "fail" in args[args.index("-p") + 1]:
    print("error: out of memory")
    sys.exit(3)
size = (int(args[args.index("-W") + 1]), int(args[args.index("-H") + 1]))
Image.new("RGBA", size, "red").save(args[args.index("-o") + 1])
"""


class Installed:
    """An installed ``sd-cli`` stand-in and a Hugging Face cache holding one model's files.

    :param root: Folder to install into.
    :param variant: The model whose files are cached.
    """

    def __init__(self, root: Path, variant: str) -> None:
        self.files = VARIANTS[variant].files()
        self.log = root / "calls.jsonl"
        self.sd_cli = root / "bin" / "sd-cli"
        self.sd_cli.parent.mkdir()
        self.sd_cli.write_text(SD_CLI.format(python=sys.executable, log=str(self.log)))
        self.sd_cli.chmod(0o755)
        self.hf_home = root / "hf"
        for key in self.files:
            self.weight(key).parent.mkdir(parents=True, exist_ok=True)
            self.weight(key).touch()

    def weight(self, key: str) -> Path:
        """Where the cache holds one of the model's files."""
        repo, name = self.files[key]
        return self.hf_home / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots/abc" / name

    def option(self, flag: str, call: int = -1) -> str:
        """The value one ``sd-cli`` run was given for *flag*."""
        args = json.loads(self.log.read_text().splitlines()[call])
        return args[args.index(flag) + 1]


def _install(root: Path, monkeypatch: pytest.MonkeyPatch, variant: str) -> Installed:
    fake = Installed(root, variant)
    monkeypatch.setenv("QWEN_SD_CLI", str(fake.sd_cli))
    monkeypatch.setenv("HF_HOME", str(fake.hf_home))
    return fake


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Installed:
    """The default model, with nothing set in ``QWEN_MODEL``."""
    return _install(tmp_path, monkeypatch, "base")


@pytest.fixture
def uncensored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Installed:
    monkeypatch.setenv("QWEN_MODEL", "uncensored")
    return _install(tmp_path, monkeypatch, "uncensored")


@pytest.mark.parametrize("requested", [None, 0, 4, 8, 35])
def test_the_base_model_always_runs_its_8_trained_steps(requested):
    assert steps_for("base", requested) == 8


@pytest.mark.parametrize(
    ("requested", "expected"), [(None, 4), (0, 4), (1, 4), (4, 4), (5, 8), (8, 8), (35, 8)]
)
def test_uncensored_steps_snap_to_a_trained_count(requested, expected):
    assert steps_for("uncensored", requested) == expected


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("1536x1024", (1536, 1024)),
        ("1000x700", (992, 704)),
        ("5x5", (32, 32)),
        ("junk", (1024, 1024)),
    ],
)
def test_sizes_round_to_a_multiple_of_32(size, expected):
    assert image_dims(size) == expected


def test_hub_cache_follows_the_hugging_face_variables(monkeypatch: pytest.MonkeyPatch):
    assert hub_cache() == Path.home() / ".cache/huggingface/hub"
    monkeypatch.setenv("HF_HOME", "/data/hf")
    assert hub_cache() == Path("/data/hf/hub")
    monkeypatch.setenv("HF_HUB_CACHE", "/data/hub")
    assert hub_cache() == Path("/data/hub")


def test_the_real_client_renders_with_its_seed_steps_and_size(installed: Installed):
    with live_server(create_app()) as url:
        client = ImageSynthesizer(ImageConfig(backend=ImageBackend.MFLUX_SERVE, server_url=url))
        image = client.generate("a red barn", seed=7, steps=8, size="768x512")
        client.generate("a red barn")
    assert image.size == (768, 512)
    assert installed.option("--seed", 0) == "7"
    assert installed.option("--steps", 0) == "8"
    assert installed.option("-p", 0).startswith("a red barn<lora:")
    # With no options the client sends 4 steps, 1536x1024 and no seed.
    assert installed.option("--steps") == "8"
    assert (installed.option("-W"), installed.option("-H")) == ("1536", "1024")
    assert installed.option("--seed") == "-1"


def test_sd_cli_gets_the_cached_weights(installed: Installed):
    TestClient(create_app()).post("/v1/images/generations", json={"prompt": "x"})
    assert installed.option("--diffusion-model") == str(installed.weight("model"))
    assert installed.option("--llm") == str(installed.weight("llm"))
    assert installed.option("--vae") == str(installed.weight("vae"))
    assert installed.option("--lora-model-dir") == str(installed.weight("turbo8").parent)
    assert installed.option("--sigmas") == "qwen-image-2.1-turbo"


def test_qwen_model_chooses_the_uncensored_version(uncensored: Installed):
    client = TestClient(create_app())
    assert client.get("/health").json()["model"] == "qwen-image-2.1-uncensored"
    client.post("/v1/images/generations", json={"prompt": "x"})
    assert uncensored.option("--diffusion-model") == str(uncensored.weight("model"))
    assert uncensored.option("--sampling-method") == "er_sde"
    assert uncensored.option("--steps") == "4"
    assert "4step" in uncensored.option("-p")
    client.post("/v1/images/generations", json={"prompt": "x", "num_inference_steps": 8})
    assert "8step" in uncensored.option("-p")


def test_the_default_model_needs_no_uncensored_file(installed: Installed):
    require_extras()
    assert not any("uncensored" in repo.lower() for repo, _ in installed.files.values())


def test_an_unknown_qwen_model_lists_the_choices(
    installed: Installed, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("QWEN_MODEL", "bogus")
    result = CliRunner().invoke(cli, ["serve", "--backend", "qwen"])
    assert result.exit_code == 1
    assert "unknown QWEN_MODEL 'bogus'; choose one of: base, uncensored" in result.output


@pytest.mark.parametrize(
    "tag", ["<lora:/etc/x:1>", "<<LoRA:/etc/x:1>", "<lo<lora:/etc/x:1>ra:y:1>"]
)
def test_a_prompt_cannot_load_its_own_lora(installed: Installed, tag: str):
    TestClient(create_app()).post("/v1/images/generations", json={"prompt": f"a barn {tag}"})
    prompt = installed.option("-p")
    assert prompt.lower().count("<lora:") == 1
    assert prompt.endswith(f"<lora:{installed.weight('turbo8').stem}:1.0>")


def test_filepath_replies_write_the_png(installed: Installed, tmp_path: Path):
    reply = TestClient(create_app()).post(
        "/v1/images/generations", json={"prompt": "x", "response_format": "filepath"}
    )
    path = Path(reply.json()["data"][0]["filepath"])
    assert path.parent == tmp_path / "images"
    assert path.read_bytes().startswith(b"\x89PNG")


def test_health_and_models_name_the_model(installed: Installed):
    client = TestClient(create_app())
    assert client.get("/health").json() == {
        "status": "ok",
        "backend": "qwen",
        "model": "qwen-image-2.1",
    }
    assert client.get("/v1/models").json()["data"][0]["id"] == "qwen-image-2.1"
    assert not installed.log.exists()


def test_a_failed_render_reports_what_sd_cli_said(installed: Installed):
    server = QwenServer.from_env()
    with pytest.raises(RuntimeError, match="exited with 3: error: out of memory"):
        server.render("fail", None, None, None)
    client = TestClient(create_app(server), raise_server_exceptions=False)
    assert client.post("/v1/images/generations", json={"prompt": "fail"}).status_code == 500
    # The lock is free again.
    assert server.render("a barn", "64x64", 1, None).size == (64, 64)


def test_serve_names_every_missing_file(installed: Installed):
    installed.weight("vae").unlink()
    result = CliRunner().invoke(cli, ["serve", "--backend", "qwen"])
    assert result.exit_code == 1
    assert "research or evaluation" in result.output
    assert (
        "hf download Comfy-Org/Qwen-Image-2.1 vae/qwen_image_2.1_vae_bf16.safetensors"
        in result.output
    )
    assert "Traceback" not in result.output


def test_serve_without_sd_cli_says_where_to_get_it(
    installed: Installed, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("QWEN_SD_CLI", "/nonexistent/sd-cli")
    result = CliRunner().invoke(cli, ["serve", "--backend", "qwen"])
    assert result.exit_code == 1
    assert "sd-cli not found" in result.output


def test_serve_binds_its_own_port(installed: Installed, monkeypatch: pytest.MonkeyPatch):
    runs = []
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: runs.append((app.title, host, port)))
    monkeypatch.setenv("SDXL_SERVER_PORT", "9001")
    assert CliRunner().invoke(cli, ["serve", "--backend", "qwen"]).exit_code == 0
    monkeypatch.setenv("QWEN_SERVER_PORT", "9002")
    assert CliRunner().invoke(cli, ["serve", "--backend", "qwen"]).exit_code == 0
    title = "imagewright Qwen-Image server"
    assert runs == [(title, "127.0.0.1", 8093), (title, "127.0.0.1", 9002)]


def test_discovery_never_picks_the_research_only_server():
    """A client has to name this server; it must not become a silent fallback."""
    assert not any(str(DEFAULT_PORT) in url for url in DEFAULT_IMAGE_ENDPOINTS)
