# Guías del Producto — AutoCamCal-OBS (`max_cam`)

## Voz, Tono e Idioma
- **Estilo:** Técnico, conciso y directo.
- **Idioma:** Código fuente, identificadores, docstrings y mensajes de commit en **inglés**; documentación de Conductor/guías del proyecto e instrucciones interactivas de la CLI en **español** claro y accionable.

## Invariantes Técnicas y Principios de Diseño (No Negociables)
1. **Operación standalone y paridad estricta con OBS:**
   - Captura exclusiva mediante **`PyAV` (FFmpeg)** en `MJPEG` (`dshow` en Windows / `v4l2` en Linux), nunca `cv2.VideoCapture` para medición de color.
   - Conversión explícita YUV→RGB (`swscale`) con **`Rec. 709`** y rango explícito **`Partial` (MPEG) o `Full` (JPEG)**.
   - Detección limpia si otro proceso (como OBS) ocupa la cámara.
2. **Implementación *clean-room* de filtros OBS:**
   - Prohibido copiar o compilar código C/C++ de `libobs` o `obs-filters`.
   - Replicar en Python/NumPy: interpolación trilineal 3D en `[0, 1]` sRGB + `lerp(original, lut_out, amount)` y `Sharpen` aplicado *después* del LUT.
   - Un único filtro de color (`clut_filter`) + `sharpness_filter` (`0.08–0.12`). Nunca apilar múltiples filtros de color.
   - Nombres de `.cube` siempre versionados (`<perfil>_<YYYYMMDD_HHMMSS>.cube`) para evitar caché obsoleta en OBS.
3. **Seguridad física UVC:**
   - Fijar `Brightness`, `Contrast`, `Saturation`, `Sharpness` y `Backlight Compensation` en valores neutros de fábrica; apagar modos automáticos y `Low Light Compensation`.
   - Descubrir `min`, `max`, `step` y `default` dinámicamente desde el dispositivo (nunca hardcodear rangos de la C920).
   - Esperar `settle_ms` (300–400 ms por defecto) y vaciar frames en buffer tras cada cambio UVC.
   - Guardar snapshot UVC JSON antes de modificar la cámara y restaurarlo automáticamente en excepciones o `Ctrl+C`.
4. **Rigor matemático y verificabilidad sin hardware:**
   - Validar hoja blanca en zona lineal (`140–210` en 8 bits, `<1%` píxeles `>= 245`), ajustando `Exposure` si hay clipping o subexposición.
   - LUT regularizado y estrictamente monotónico (`PchipInterpolator`), pendiente acotada en sombras, *chroma roll-off* en negros (`luma < 0.06`) y *filmic highlight roll-off* en altas luces.
   - Verificación obligatoria tras escribir el `.cube` en disco (relectura, ausencia de `NaN`, límites `[0, 1]`, monotonía en los 3 ejes, sanidad de las 8 esquinas).
   - Todo módulo hardware desacoplado detrás de interfaces (`UVCController`, `FrameProvider`) con contrapartes sintéticas verificables vía `pytest` y `simulate`.
