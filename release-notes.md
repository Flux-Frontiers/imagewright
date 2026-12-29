# Release Notes -- v0.3.0

> Released: 2026-12-29

### Added

- **A Qwen server.** `imagewright serve --backend qwen` answers the contract
  with an 8-bit Qwen-Image 2.1 on port 8093, through stable-diffusion.cpp's
  `sd-cli` and Qwen's 8-step Turbo LoRA. `QWEN_MODEL=uncensored` runs a
  third-party version instead, in 4 or 8 steps. It needs only the `serve` extra;
  `sd-cli` and the weights (about 18 GB) are yours to install, and a missing
  one is named with the command that fixes it. Each render is its own `sd-cli`
  run, so an idle server holds no model in memory. The weights are licensed for
  research or evaluation only, so discovery never picks this server: name it
  with `--endpoint`. `imagewright service install --backend qwen` works too.

### Changed

- **A light banner.** The README shows a paper-colored banner in GitHub's light
  mode and keeps the dark one in dark mode.

- **Lock refreshed** onto the latest releases, among them mflux 0.25.0, mlx
  0.32.5, torch 2.16.0, diffusers 0.44.0, transformers 5.24.1, httpx 0.29.0,
  fastapi 0.170.3, uvicorn 0.58.0 and openai 3.76.1. No floor changed.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
