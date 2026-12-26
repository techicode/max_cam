# Definición del Producto — AutoCamCal-OBS (`max_cam`)

## Nombre y Descripción
**AutoCamCal-OBS** es una herramienta CLI en Python, ejecutable de forma **standalone con OBS cerrado**, que calibra automáticamente una webcam UVC (caso base: **Logitech HD Pro Webcam C920**, extensible a cualquier webcam UVC) sin requerir una imagen de referencia editada, generando un 3D LUT `.cube` (33x33x33), un ajuste conservador de nitidez (`Sharpen`) y un perfil JSON listo para OBS Studio.

## Problema que Resuelve
- **Inconsistencia de color y rango entre utilidades y OBS:** Usar `cv2.VideoCapture` implícito suele mezclar matrices `Rec. 601`/`Rec. 709` y rangos `Partial`/`Full` distintos a los configurados en OBS.
- **Bloqueo de cámara y latencia:** Calibrar a través de OBS abierto impide el acceso exclusivo de alta velocidad o introduce capturas lentas por WebSocket.
- **Degradación por filtros apilados y caché de OBS:** Apilar `Levels`, `Color Correction` y `LUT` degrada la señal de 8 bits; sobrescribir la misma ruta `.cube` hace que OBS ignore cambios en caché.
- **Volatilidad de controles UVC:** Cámaras como la C920 reinician sus ajustes físicos tras reiniciar el equipo y sus controles digitales (`Brightness`, `Contrast`, `Saturation`, `Sharpness`) destruyen rango dinámico si se alteran.

## Usuarios Objetivo
- Streamers, creadores de contenido y profesionales en videollamadas que usan webcams UVC con OBS Studio en Windows y Linux.
- Desarrolladores que necesitan un pipeline de calibración reproducible, verificable sin hardware mediante simulación (`simulate` y `pytest`).

## Objetivos Clave
1. **Calibración física UVC segura (Etapa 1):** Optimizar únicamente controles reales del sensor (`Focus`, `White Balance`, `Exposure`, `Gain`) consultando rangos dinámicos del dispositivo, fijando controles digitales en valores neutros de fábrica, esperando `settle_ms` real y guardando snapshot inicial con rollback automático ante error o `Ctrl+C`.
2. **Calibración de color en software con paridad de OBS (Etapa 2):** Guiar 4 capturas (hoja blanca con validación anti-clipping, postura normal, acercamiento ~20 cm y giro ~45°), optimizar un único 3D LUT paramétrico y monotónico (`PchipInterpolator`) en espacio perceptual (Oklab/CIELAB + línea de piel YCbCr ~123°) con soporte `--style` (`neutral`, `warm_natural`, `filmic`), evaluado con matemática *clean-room* equivalente a los shaders de OBS (`clut_filter` + `sharpness_filter`).
3. **Persistencia, verificación sin hardware y despliegue opcional:** Guardar perfiles JSON por escenario (`dia`, `noche`, etc.), exportar `.cube` versionados (`<perfil>_<YYYYMMDD_HHMMSS>.cube`) con verificación obligatoria post-escritura en disco, generar comparativa `before_after.png`, ofrecer comando `simulate` end-to-end sin hardware y proveer despliegue opcional en OBS vía `obs-websocket` v5.

## Comandos CLI Esperados
- `calibrate`: Asistente completo (Etapa 1 + Etapa 2 + `.cube` + perfil JSON).
- `preview <perfil>`: Vista previa en vivo comparando señal cruda vs. LUT + Sharpen (sin OBS).
- `apply-uvc <perfil>`: Reaplica ajustes UVC del perfil guardado.
- `deploy-obs <perfil>`: Paso opcional para inyectar/actualizar `clut_filter` y `sharpness_filter` vía `obs-websocket` v5.
- `restore-backup`: Restaura el último snapshot UVC guardado.
- `list-devices`: Lista cámaras y rangos reales de sus controles UVC.
- `simulate`: Ejecuta todo el pipeline end-to-end con proveedores sintéticos y reporta métricas antes/después.
