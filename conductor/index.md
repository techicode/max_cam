# Conductor - AutoCamCal-OBS (`max_cam`)

Centro de navegación y contexto del proyecto **AutoCamCal-OBS**.

## Enlaces Rápidos

- [Definición del Producto](./product.md)
- [Guías del Producto](./product-guidelines.md)
- [Stack Tecnológico](./tech-stack.md)
- [Flujo de Trabajo y Commits](./workflow.md)
- [Registro de Tracks](./tracks.md)
- [Guía de Estilo Python](./code_styleguides/python.md)
- [Plan Base del Proyecto](../plan.md)

## Tracks Planificados (Hoja de Ruta)

1. `scaffold-core` — Estructura `uv`/`pyproject.toml`, modelos Pydantic, interfaces base y persistencia/rollback JSON.
2. `color-engine` — Conversiones de color, filtros OBS *clean-room* en Python, I/O + validación `.cube` 33x33x33 y `before_after.png`.
3. `lut-optimizer-sim` — Proveedores sintéticos (`MockUVCController`/`MockFrameProvider`), métricas de visión, optimizador paramétrico PCHIP y comando `simulate`.
4. `hardware-uvc-capture` — `PyAVFrameProvider` (`MJPEG`, `Rec. 709`, `Partial`/`Full`), backends UVC (`DirectShow COM` Windows / `v4l2-ctl` Linux) y comandos `list-devices`, `apply-uvc`, `restore-backup`, `preview`.
5. `calibration-cli-obs` — Calibración física Etapa 1, asistente de 4 capturas Etapa 2, módulo aislado `obs/` (`obs-websocket` v5) y comandos `calibrate` y `deploy-obs`.

## Tracks Activos

- [x] [`scaffold-core_20261226` — Core Project Scaffold, Schemas, Interfaces & Profile/Backup Manager](./tracks/scaffold-core_20261226/index.md)
- [x] [`color-engine_20261226` — Color Space Math, Clean-Room OBS Parity Filters & .cube I/O](./tracks/color-engine_20261226/index.md)
- [x] [`lut-optimizer-sim_20261226` — Synthetic Providers, Vision Metrics, Parametric LUT Optimizer & simulate CLI](./tracks/lut-optimizer-sim_20261226/index.md)
- [x] [`hardware-uvc-capture_20261226` — PyAV Capture Engine, Physical UVC Backends & Hardware CLI Commands](./tracks/hardware-uvc-capture_20261226/index.md)
- [x] [`calibration-cli-obs_20261226` — Interactive calibrate Wizard, Isolated obs-websocket v5 Deployment & Docs](./tracks/calibration-cli-obs_20261226/index.md)
- [x] [`guided-gui_20261226` — Didactic Guided Calibration GUI (max-cam gui) with Live Framing, Initial-vs-Final Capture & --log](./tracks/guided-gui_20261226/index.md)

<!-- Auto-populated by /conductor-new-track -->

## Próximo Paso

Todos los 6 tracks están completados. Ejecutar `uv run max-cam gui --log` (con OBS cerrado) o `uv run max-cam gui --demo --log` para probar en modo sintético.
