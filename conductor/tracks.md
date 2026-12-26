# Registro de Tracks

| Status | Track ID | Title | Created | Updated |
| ------ | -------- | ----- | ------- | ------- |
| [x] | `scaffold-core_20261226` | Core Project Scaffold, Schemas, Interfaces & Profile/Backup Manager | 2026-12-26 | 2026-12-26 |
| [x] | `color-engine_20261226` | Color Space Math, Clean-Room OBS Parity Filters & .cube I/O | 2026-12-26 | 2026-12-26 |
| [x] | `lut-optimizer-sim_20261226` | Synthetic Providers, Vision Metrics, Parametric LUT Optimizer & simulate CLI | 2026-12-26 | 2026-12-26 |
| [x] | `hardware-uvc-capture_20261226` | PyAV Capture Engine, Physical UVC Backends & Hardware CLI Commands | 2026-12-26 | 2026-12-26 |
| [x] | `calibration-cli-obs_20261226` | Interactive calibrate Wizard, Isolated obs-websocket v5 Deployment & Docs | 2026-12-26 | 2026-12-26 |
| [ ] | `guided-gui_20261226` | Didactic Guided Calibration GUI (max-cam gui) with Live Framing, Initial-vs-Final Capture & --log | 2026-12-26 | 2026-12-26 |

<!-- Tracks registered by /conductor-new-track -->

## Hoja de Ruta Planificada (Pendiente de Registrar con `/conductor-new-track`)

1. **`scaffold-core`** — Scaffold `uv`/`pyproject.toml`, `.gitignore`, esquemas Pydantic, interfaces `UVCController`/`FrameProvider`, gestor de perfiles y backups JSON, CLI base.
2. **`color-engine`** — Conversiones de color (sRGB/Linear/Oklab/YCbCr), filtros OBS *clean-room* (LUT trilineal + Sharpen), lector/escritor/validador `.cube` 33x33x33, comparativa `before_after.png`.
3. **`lut-optimizer-sim`** — `MockUVCController` (con rollback) + `MockFrameProvider` sintético, métricas de visión (rostro, hoja blanca anti-clipping, ruido temporal, motion blur, ángulo piel YCbCr), optimizador paramétrico `PchipInterpolator` + presets `--style` y comando `simulate`.
4. **`hardware-uvc-capture`** — `PyAVFrameProvider` (`MJPEG`, `Rec. 709`, `Partial`/`Full`, detección de cámara ocupada), backends UVC (`DirectShow COM` Windows / `v4l2-ctl` Linux) y comandos `list-devices`, `apply-uvc`, `restore-backup`, `preview`.
5. **`calibration-cli-obs`** — Calibración física Etapa 1, asistente guiado 4 capturas Etapa 2, módulo aislado `obs/` (`obsws-python` v5) y comandos `calibrate` y `deploy-obs`.
