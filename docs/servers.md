# Run an image server

`imagewright serve` runs an HTTP server that answers
[the HTTP contract](http-contract.md). The FLUX and SDXL servers keep their
model loaded between requests, so only the first render pays for the load; the
Qwen server loads its model for every render. Any client of the
contract can use it: `imagewright generate`, `ImageSynthesizer`,
`imagewright-mcp`, or gutenberg_kg's worker and apps.

| Backend | Model | Runs on | Extras | Default port |
|---|---|---|---|---|
| `flux` (default) | FLUX.2 Klein through mflux | Apple Silicon | `serve,flux` | 8090 |
| `sdxl` | SDXL-Lightning through diffusers | CUDA, MPS or CPU | `serve,sdxl` | 8091 |
| `qwen` | Qwen-Image 2.1 through stable-diffusion.cpp. Research or evaluation only | Tested on Apple Silicon | `serve`, plus `sd-cli` and its weights | 8093 |

## Start a server

```bash
pip install "imagewright[serve,flux]"
imagewright serve                    # FLUX.2 Klein on 127.0.0.1:8090
```

```bash
pip install "imagewright[serve,sdxl]"
imagewright serve --backend sdxl     # SDXL-Lightning on 127.0.0.1:8091
```

The Qwen server needs a program and weights first; see
[Set up the Qwen server](#set-up-the-qwen-server).

Without the extras, the command exits with status 1 and names the
`pip install` command:

```text
Error: torch, diffusers, transformers, accelerate, safetensors, huggingface_hub not installed; the SDXL server needs the 'serve,sdxl' extras: pip install "imagewright[serve,sdxl]"
```

To check that a server is up, ask its health route:

```bash
curl http://127.0.0.1:8090/health
```

Each server renders one image at a time; a second request waits for the
first to finish.

## Choose the bind address

| Option | Default |
|---|---|
| `--host HOST` | `MFLUX_SERVER_HOST` (`SDXL_SERVER_HOST` for `sdxl`, `QWEN_SERVER_HOST` for `qwen`), else `127.0.0.1` |
| `--port PORT` | `MFLUX_SERVER_PORT` (`SDXL_SERVER_PORT` for `sdxl`, `QWEN_SERVER_PORT` for `qwen`), else `8090` (`8091` for `sdxl`, `8093` for `qwen`) |

The servers have no authentication: anyone who can reach the port can render
images and fill the output directory. So they bind `127.0.0.1` by default, and
only the machine they run on can reach them. gutenberg_kg's servers bound
`0.0.0.0`. To share a server, pass `--host 0.0.0.0`, and do it only on a
network you trust.

## Run one FLUX server per machine

A FLUX server holds 12-15 GB with the model loaded, and every FLUX server
defaults to port 8090, including the one gutenberg_kg runs. Run one per
machine and point every client at it. To run a second one for a test, give it
another port and pass that endpoint to the client explicitly, or discovery
finds the server on 8090 instead:

```bash
imagewright serve --port 8092
imagewright generate "a lighthouse at dusk" --endpoint http://127.0.0.1:8092
```

## Configure the FLUX server

| Variable | Meaning | Default |
|---|---|---|
| `IMAGE_MODEL` | Hugging Face repo for FLUX.2 Klein. Fallback: `GUTENKG_IMAGE_MODEL` | `mlx-community/flux2-klein-4b-4bit` |
| `IMAGE_STEPS` | Inference steps when a request does not set them, or sets 0 | `4` |
| `IMAGE_PRELOAD` | `1`, `true` or `yes` (any case) loads the model before the server accepts requests | load on the first request |
| `IMAGE_IDLE_UNLOAD_S` | Unload the model after this many idle seconds | `0`, never |
| `IMAGE_OUTPUT_DIR` | Where `response_format=filepath` images go | `imagewright_images` in the system temp directory |
| `MFLUX_SERVER_HOST` | Bind address when `--host` is not given | `127.0.0.1` |
| `MFLUX_SERVER_PORT` | Port when `--port` is not given | `8090` |

Whatever repo `IMAGE_MODEL` names, the server reports its model as
`flux2-klein-4b` on `/health` and `/v1/models`; the contract fixes that id.

### Preload the model

By default the model loads on the first render, so the port opens at once and
the first request waits for the load. With `IMAGE_PRELOAD=1`, the server loads
the model before it accepts requests, and the first request renders at full
speed:

```bash
IMAGE_PRELOAD=1 imagewright serve
```

### Unload the model when idle

With `IMAGE_IDLE_UNLOAD_S` above 0, the server unloads the model after that
many seconds without a render, so a Mac with little memory gets its 12-15 GB
back. The next request loads the model again.

```bash
IMAGE_PRELOAD=1 IMAGE_IDLE_UNLOAD_S=600 imagewright serve
```

The server checks for an idle model every quarter of `IMAGE_IDLE_UNLOAD_S`,
kept between 5 and 30 seconds, so the unload can come up to that much later
than the limit. It never unloads in the middle of a render. `/health` reports
`loaded` and `idle_unload_s`, so you can watch it happen.

## Configure the SDXL server

| Variable | Meaning | Default |
|---|---|---|
| `SDXL_MODEL` | Lightning UNet: `sdxl_lightning_2`, `sdxl_lightning_4` or `sdxl_lightning_8` | `sdxl_lightning_4` |
| `SDXL_BASE` | SDXL base repo | `stabilityai/stable-diffusion-xl-base-1.0` |
| `SDXL_OFFLINE` | `1`, `true` or `yes` never contacts Hugging Face; the weights must be cached | download on first run |
| `MPS_DTYPE` | `float16`, with the fp16-fix VAE, or `float32` | `float16` |
| `IMAGE_OUTPUT_DIR` | Where `response_format=filepath` images go | `imagewright_images` in the system temp directory |
| `SDXL_SERVER_HOST` | Bind address when `--host` is not given | `127.0.0.1` |
| `SDXL_SERVER_PORT` | Port when `--port` is not given | `8091` |

The SDXL server builds its pipeline before it opens its port, so the port
opens only once the server can render. The first run downloads about 7 GB of
weights into the Hugging Face cache.

The server picks the device in this order: CUDA in float16, MPS in the
`MPS_DTYPE` precision, CPU in float32. In float16 it swaps in the
`madebyollin/sdxl-vae-fp16-fix` VAE, because the stock SDXL VAE overflows to
black images in float16.

A Lightning UNet is distilled for a fixed step count, so the server runs 2, 4
or 8 steps for the variant `SDXL_MODEL` names, whatever the request asks.

## Set up the Qwen server

!!! warning "Research or evaluation only"
    The weights are under the
    [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE).
    Commercial use needs a separate license from Qwen. For anything you sell,
    use another backend.

The Qwen server runs Qwen-Image 2.1 through `sd-cli`, the command-line program
of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). It
can render legible text in a picture.

1. Get `sd-cli` from the
   [stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases).
   Put it on the `PATH`, or set `QWEN_SD_CLI` to its path.
2. Download the weights, about 18 GB, into the Hugging Face cache. The server
   never downloads them itself.

    ```bash
    hf download leejet/Qwen-Image-2.1-GGUF qwen_image_2.1-Q8_0.gguf
    hf download Comfy-Org/Qwen-Image-2.1 \
        loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors \
        vae/qwen_image_2.1_vae_bf16.safetensors
    hf download Qwen/Qwen3-VL-8B-Instruct-GGUF Qwen3VL-8B-Instruct-Q8_0.gguf
    ```

3. Start the server and name it when you render:

    ```bash
    pip install "imagewright[serve]"
    imagewright serve --backend qwen
    imagewright generate "a tin robot, sign reading GROW" --endpoint http://127.0.0.1:8093
    ```

Discovery never picks this server, because of its license. Pass `--endpoint` or
set `IMAGE_ENDPOINT=http://127.0.0.1:8093`.

| Variable | Meaning | Default |
|---|---|---|
| `QWEN_SD_CLI` | Path to `sd-cli` | `sd-cli` on the `PATH` |
| `QWEN_MODEL` | `base`, or `uncensored` for the [uncensored version](#run-the-uncensored-version) | `base` |
| `HF_HUB_CACHE` | Hugging Face cache that holds the weights | `$HF_HOME/hub`, else `~/.cache/huggingface/hub` |
| `IMAGE_OUTPUT_DIR` | Where `response_format=filepath` images go | `imagewright_images` in the system temp directory |
| `QWEN_SERVER_HOST` | Bind address when `--host` is not given | `127.0.0.1` |
| `QWEN_SERVER_PORT` | Port when `--port` is not given | `8093` |

The Turbo LoRA is trained for 8 steps, so the server always runs 8, whatever
the request asks. It rounds each side of the size to a multiple of 32.

Every render is its own `sd-cli` run that loads the weights again. An idle
server therefore holds no model in memory, and even a small picture takes a
while. On a 64 GB M5 Max, a 1536x1024 picture took 87 seconds and a 768x512 one
took 21 to 27.

### Run the uncensored version

`QWEN_MODEL=uncensored` runs
`chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized` v0.2, a third-party
version of the model under the same research license. Its publisher describes
it as uncensored, so do not expect it to refuse a prompt. It has Turbo LoRAs
for 4 and 8 steps: the server runs 8 when a request asks for more than 4, and
4 otherwise. A 1536x1024 picture in 4 steps took 52 seconds on the same Mac.
It needs another 9 GB:

```bash
hf download chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized \
    omni_v0.2/qwen-image-2.1-omni-v0.2-Q8_0.gguf \
    omni_v0.2/chatrlabs-omni-turbo-v0.2-4step-fp32.safetensors \
    omni_v0.2/chatrlabs-omni-turbo-v0.2-8step-fp32.safetensors
QWEN_MODEL=uncensored imagewright serve --backend qwen
```

## Run the server as a service

On macOS, `imagewright service install` hands the server to launchd, which
starts it by itself and restarts it if it exits. The group is `imagewright
service`.

At login, for a Mac someone uses:

```bash
imagewright service install --host 0.0.0.0
```

At boot, for a headless Mac that should serve before anyone logs in:

```bash
sudo /path/to/venv/bin/imagewright service install --boot --host 0.0.0.0 --idle-unload 300
```

Give `sudo` the full path to the venv's `imagewright`, because `sudo` does not
keep your `PATH`. The daemon runs as the user who ran `sudo`, sets `HOME` to
that user's home (launchd gives a daemon none, and the model cache lives under
it) and logs to `~/Library/Logs/imagewright.log`. The labels are
`local.imagewright`, `local.imagewright-sdxl` and `local.imagewright-qwen`.

A Qwen service keeps the `QWEN_SD_CLI`, `QWEN_MODEL`, `HF_HOME` and
`HF_HUB_CACHE` settings of the shell that installs it. `sudo` drops those, so
for a boot service put them after `sudo`, before the `imagewright` path.

The command refuses to install while another server answers on the port.
gutenberg_kg's older LaunchAgent, `local.gutenkg-image`, serves on 8090; remove
it first with `make image-agent-uninstall` in gutenberg_kg.

With FileVault on, every boot stops at the unlock screen until someone types
the password, so nothing starts after a power cut until then. For a restart
you plan, `sudo fdesetup authrestart` unlocks the disk once, and the boot
service comes up with nobody logged in. MLX reaches the GPU from the daemon.

`imagewright service uninstall` (with `--boot` and `sudo` for the daemon)
stops the service and removes it.

## Run a server from Python

Each server module builds its FastAPI app with `create_app()`. To configure a
server in code instead of from the environment, pass a server object:

```python
import uvicorn
from imagewright.flux_server import FluxServer, create_app

server = FluxServer(preload=True, idle_unload_s=600)
uvicorn.run(create_app(server), host="127.0.0.1", port=8090)
```

`SdxlServer` takes `model`, `base`, `offline` and `output_dir` the same way.
`QwenServer` takes `sd_cli`, `weights`, `variant` and `output_dir`. See the
[FLUX server](api/flux_server.md), [SDXL server](api/sdxl_server.md) and
[Qwen server](api/qwen_server.md) API pages.
