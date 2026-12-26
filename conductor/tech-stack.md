# Stack Tecnológico — AutoCamCal-OBS (`max_cam`)

## Entorno Verificado
- **Sistema Operativo base de desarrollo:** Windows 10 (`10.0.19045.0`), arquitectura extensible a Linux (`v4l2`).
- **Lenguaje:** Python `3.12.7` (compatible con Python `3.11+`).
- **Gestor de proyecto y entorno virtual:** `uv` (`0.9.5`) con `pyproject.toml` y entorno aislado `.venv/`.
- **FFmpeg / PyAV:** `ffmpeg 2026-12-10` (`libavdevice 63.6.100`, `libswscale 10.6.100`) y `av` (`PyAV 16.0.1`) con soporte `dshow` operativo.
- **Hardware detectado:** `"HD Pro Webcam C920"` (DirectShow video).

## Dependencias Principales (`pyproject.toml`)
- **Captura y decodificación:** `av` (PyAV / FFmpeg) para streaming `MJPEG` y conversión controlada `Rec. 709` (`Partial`/`Full`).
- **Cálculo numérico y optimización:** `numpy`, `scipy` (`PchipInterpolator`, optimización acotada).
- **Visión por computadora e imagen:** `opencv-python` (detección de rostro YuNet/Haar, Laplaciano, métricas espaciales), `Pillow` (exportación de comparativa `before_after.png`).
- **Modelado de datos y CLI:** `pydantic` v2 (esquemas de perfiles, configuraciones UVC y validación), `typer`, `rich`.
- **Control UVC por plataforma:**
  - **Windows:** Backend DirectShow COM (`comtypes` / `ctypes` sobre `IAMCameraControl` e `IAMVideoProcAmp`) sin requerir dependencias externas de Node/`uvcc`.
  - **Linux:** Wrapper sobre `v4l2-ctl`.
  - **Pruebas / Simulación:** `MockUVCController` en memoria con soporte de rollback.
- **Integración OBS (opcional y aislada):** `obsws-python` (`obs-websocket` v5) encapsulado exclusivamente en el paquete `obs/`.
- **Calidad y Testing:** `pytest` (y `ruff` para linting/formato en desarrollo).

## Estructura Modular Planificada
```text
src/max_cam/
├── uvc/          # Interfaz UVCController + Windows DirectShow COM + Linux v4l2 + Mock
├── capture/      # Interfaz FrameProvider + PyAVFrameProvider + MockFrameProvider
├── vision/       # Rostro, ROI hoja blanca, nitidez, ruido temporal, motion blur, YCbCr piel
├── color/        # Conversiones sRGB/Linear/Oklab/YCbCr, filtros OBS clean-room, .cube I/O, optimizador LUT
├── calibration/  # Etapa 1 UVC, Etapa 2 4-capturas, perfiles JSON y backup/rollback
├── obs/          # Cliente aislado obs-websocket v5 (deploy-obs)
└── cli.py        # CLI Typer (calibrate, preview, apply-uvc, deploy-obs, restore-backup, list-devices, simulate)
tests/            # Batería pytest con imágenes sintéticas y mocks sin hardware
```
