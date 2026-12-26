# AutoCamCal-OBS (`max_cam`)

Calibrador automático standalone de webcams UVC (caso base **Logitech HD Pro Webcam C920**, extensible a cualquier webcam UVC en Windows y Linux) y generador de 3D LUT `.cube` (`33x33x33`) con paridad matemática respecto a **OBS Studio**.

## Principios Clave

- **Standalone con OBS cerrado:** toma control exclusivo de la cámara vía `PyAV` (`FFmpeg` `MJPEG` en `dshow` / `v4l2`) con conversión explícita **`Rec. 709`** y rango **`Partial` (MPEG)** o **`Full` (JPEG)** configurable.
- **Control físico UVC seguro:** consulta dinámicamente `min`, `max`, `step` y `default` del dispositivo (DirectShow COM en Windows / `v4l2-ctl` en Linux), fija controles digitales destructivos en valores neutros de fábrica, espera `settle_ms` real y realiza backup JSON con **rollback automático** ante error o `Ctrl+C`.
- **Paridad *clean-room* con OBS:** evalúa LUT trilineal 3D + `Sharpen` post-LUT en Python/NumPy sin copiar código C/C++ de `libobs`. Consolida toda corrección tonal en un único archivo `.cube` versionado (`<perfil>_<YYYYMMDD_HHMMSS>.cube`) verificado automáticamente tras escribirse en disco.
- **Verificable sin hardware:** incluye `MockUVCController`, `MockFrameProvider`, el comando `simulate` y batería `pytest` determinista.

## Instalación (`uv`)

Requiere Python `>= 3.11` (desarrollado en `3.12`) y `ffmpeg` en el `PATH` del sistema.

```bash
# Instalar dependencias base + dev (Windows incluye comtypes automáticamente)
uv sync --all-extras
```

Para instalar solo el núcleo sin integración opcional de `obs-websocket`:

```bash
uv sync
```

## Flujo Recomendado (Paridad con OBS)

1. **Cierra OBS Studio** antes de calibrar o previsualizar para evitar bloqueo de cámara (`CameraBusyError`).
2. Verifica tu cámara y sus rangos UVC reales:
   ```bash
   uv run max-cam list-devices
   ```
3. Inicia la **GUI didáctica** (recomendado para verificar tu postura, apuntado de cámara y comparar Punto Inicial vs. Resultado Final) o usa la CLI:
   ```bash
   # GUI con cámara real y log en vivo (consola + logs/ + panel inferior)
   uv run max-cam gui --profile dia --color-range partial --style neutral --log

   # GUI en modo demo sin cámara física (para probar el flujo completo)
   uv run max-cam gui --demo --log
   ```
   O por consola directamente:
   ```bash
   uv run max-cam calibrate --profile dia --color-range partial --style neutral
   ```
   - `--color-range` debe coincidir con tu fuente **Dispositivo de captura de video** en OBS (`Rec. 709`, `Partial` o `Full`).
   - `--style` soporta `neutral`, `warm_natural` y `filmic`.
4. Previsualiza en vivo sin OBS (Raw vs. LUT + Sharpen):
   ```bash
   uv run max-cam preview dia
   ```
5. Abre OBS Studio (con **Servidor WebSocket v5** habilitado) e inyecta los 2 filtros (`clut_filter` + `sharpness_filter`):
   ```bash
   uv run max-cam deploy-obs dia --source "Webcam C920"
   ```
   *(Si tienes definida la variable `OBS_WEBSOCKET_PASSWORD` o usas `--password`, se autentica automáticamente).*
6. Tras reiniciar el PC, reaplica los ajustes UVC físicos guardados:
   ```bash
   uv run max-cam apply-uvc dia
   ```

## Referencia de Comandos CLI

| Comando | Descripción |
| --- | --- |
| `max-cam gui` | Abre la GUI didáctica con cámara en vivo, guías de encuadre, captura inicial vs. resultado final y `--log`. |
| `max-cam list-devices` | Lista cámaras detectadas y rangos UVC dinámicos (`min`, `max`, `step`, `default`, `current`). |
| `max-cam calibrate` | Asistente completo standalone (Etapa 1 UVC + Etapa 2 de 4 tomas + `.cube` + `before_after.png` + perfil JSON). |
| `max-cam preview <perfil>` | Vista previa en vivo lado a lado (señal cruda vs. LUT + Sharpen) sin OBS. |
| `max-cam apply-uvc <perfil>` | Reaplica los valores UVC físicos guardados en el perfil JSON (guardando backup previo). |
| `max-cam restore-backup` | Restaura el último snapshot UVC guardado antes de una modificación. |
| `max-cam deploy-obs <perfil>` | Paso opcional vía `obs-websocket` v5 que crea/actualiza `clut_filter` y `sharpness_filter`. |
| `max-cam simulate` | Corre el pipeline completo en modo sintético sin hardware ni OBS y reporta métricas antes/después. |

## Pruebas y Calidad

```bash
uv run pytest
uv run ruff check src tests
uv run max-cam simulate
```
