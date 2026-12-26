# Proyecto: AutoCamCal-OBS — Calibrador Automático Standalone de Webcam UVC y Generador de LUT para OBS (Modo Sin Referencia)

## 1. Visión y Objetivo
Construir una herramienta en Python, ejecutable de forma **standalone con OBS cerrado**, que calibre automáticamente una webcam UVC (caso base: Logitech C920, extensible a cualquier webcam UVC) sin requerir una imagen de referencia editada, y genere un perfil listo para usar en OBS Studio:

1. **Calibración física UVC (hardware):** optimizar únicamente los controles reales del sensor (`Focus`, `White Balance`, `Exposure`, `Gain`) para obtener una señal base limpia, neutra, sin altas luces quemadas y con mínimo ruido.
2. **Calibración de color en software (rápida y con paridad de OBS):** a partir de una secuencia guiada de capturas (incluyendo una hoja blanca como referencia física), calcular un 3D LUT (`.cube` 33x33x33) y un valor conservador de `Sharpen`, evaluados en Python con la misma matemática de los filtros de OBS.
3. **Persistencia y despliegue opcional en OBS:** guardar perfiles por escenario de iluminación (`dia`, `noche`, etc.) en JSON con `{uvc_settings, decode_settings, lut_path, obs_filter_settings}`, soportar restauración/rollback del estado original de la cámara, y ofrecer integración **opcional** con `obs-websocket` v5 para inyectar los filtros en OBS cuando el usuario lo abra.

---

## 2. Principios e Invariantes Técnicas (NO negociables)

### A. Operación standalone y paridad de decodificación con OBS
- **Sin conflictos de bloqueo de cámara:** la calibración corre con OBS cerrado, tomando control exclusivo de la webcam para leer frames a máxima velocidad sin pasar por capturas lentas vía WebSocket. Si la cámara está ocupada por otro proceso (como OBS), detectarlo limpiamente y avisar al usuario.
- **Paridad estricta de color (`PyAV` / FFmpeg):** NO depender de la decodificación implícita de `cv2.VideoCapture` (que suele variar matriz `Rec. 601`/`Rec. 709` y rango de color según backend). Capturar el stream con **`PyAV` (FFmpeg)** en `MJPEG` (`dshow` en Windows / `v4l2` en Linux) controlando explícitamente la conversión YUV→RGB (`swscale`) con **`Rec. 709`** y rango explícito **`Partial` (MPEG) o `Full` (JPEG)** configurable por el usuario para que los píxeles medidos coincidan con la fuente configurada en OBS.

### B. Paridad con los filtros de OBS (implementación *clean-room* en Python)
- **NO compilar ni copiar código C/C++ de `libobs` ni `obs-filters`** (evita acoplamiento con Direct3D/OpenGL y obligaciones GPLv2).
- Replicar en Python/NumPy la matemática estándar equivalente a los shaders de OBS (`color_grade_filter.effect` y `sharpness_filter.effect`) para previsualizar y evaluar cambios en tiempo real con fidelidad:
  - **LUT 3D:** interpolación trilineal sobre espacio `[0, 1]` sRGB + mezcla lineal `lerp(original, lut_out, amount)`.
  - **Sharpen:** kernel espacial equivalente aplicado *después* del LUT.
- **Un solo filtro de color en OBS:** no apilar `Levels` + `Color Correction` + `LUT`. Toda transformación puntual de color (punto negro, balance fino, curvas RGB, contraste, saturación y protección de altas luces) debe consolidarse en un único `.cube` 33x33x33. En OBS solo se configuran dos filtros: `clut_filter` (Apply LUT) y `sharpness_filter` (Sharpen, rango `0.08–0.12`).
- **Prevención de caché en OBS:** guardar siempre archivos `.cube` con nombre versionado (`<perfil>_<YYYYMMDD_HHMMSS>.cube`) para evitar que OBS ignore cambios al sobrescribir la misma ruta.

### C. Control físico UVC seguro y dinámico
- **No optimizar controles digitales destructivos:** fijar `Brightness`, `Contrast`, `Saturation`, `Sharpness` y `Backlight Compensation` en sus valores neutros de fábrica; desactivar `Auto Exposure`, `Auto White Balance`, `Auto Focus` y `Low Light Compensation`.
- **Descubrimiento dinámico de rangos:** NO hardcodear rangos de la C920 (los rangos y unidades difieren entre DirectShow en Windows y `v4l2` en Linux). Consultar dinámicamente `min`, `max`, `step` y `default` de cada control soportado por la cámara.
- **Tiempo de asentamiento real:** tras cada cambio UVC, esperar `settle_ms` configurable (por defecto 300–400 ms) y descartar los frames en buffer antes de medir.
- **Respaldo y rollback automático:** guardar un snapshot JSON de la configuración UVC inicial antes de tocar cualquier valor y restaurarlo automáticamente si ocurre un error o el usuario cancela con `Ctrl+C`.

### D. Rigor matemático en la hoja blanca y generación del LUT
- **Validación anti-clipping en hoja blanca:** al medir la hoja blanca en el ROI central, verificar que los tres canales estén en zona lineal útil (`140–210` en 8 bits, con `<1%` de píxeles `>= 245`). Si algún canal se satura o está subexpuesto, ajustar `Exposure` automáticamente antes de calcular el balance de blancos.
- **LUT paramétrico y regularizado (nunca mapeo libre por píxel):**
  - Curvas estrictamente monotónicas por canal (ej. `PchipInterpolator`), sin inversiones tonales.
  - Pendiente máxima acotada en sombras para no amplificar ruido MJPEG de 8 bits.
  - *Chroma roll-off* suave en sombras muy profundas (luma `< 0.06`) para evitar grano rojizo/azulado en negros.
  - *Filmic highlight roll-off* en altas luces para proteger la frente/rostro ante sobreexposición.
  - **Verificación post-exportación obligatoria:** releer el archivo `.cube` escrito en disco, aplicar interpolación trilineal y comprobar ausencia de `NaN`/valores fuera de `[0, 1]`, monotonía en los 3 ejes y sanidad en las 8 esquinas del cubo RGB.

---

## 3. Flujo Funcional del Producto (CLI Interactiva)

### Pre-vuelo
- Detectar dispositivos de video disponibles, permitir seleccionar cámara, resolución/FPS (defecto `1920x1080@30`), `Color Range` objetivo (`partial`/`full`, debe coincidir con OBS) y nombre del perfil.
- Verificar acceso exclusivo a la cámara y guardar backup UVC inicial.

### Etapa 1 — Calibración Física UVC (~45 a 90 s, secuencial)
1. **Reset limpio:** apagar todos los modos automáticos y fijar controles digitales en su valor neutro de fábrica.
2. **Enfoque (`Focus`):** detectar ROI del rostro (ej. OpenCV YuNet/Haar o MediaPipe) y buscar el máximo de nitidez (varianza del Laplaciano en rostro/lentes) usando búsqueda eficiente (barrido grueso + refinamiento local / Golden Section).
3. **Balance de blancos hardware (`White Balance`):** pedir al usuario sostener una hoja blanca frente al rostro (mostrar indicador visual o instrucciones claras). Validar exposición sin clipping y hacer búsqueda 1D en Kelvin minimizando la diferencia entre R, G y B en el ROI de la hoja.
4. **Exposición y Ganancia (`Exposure` + `Gain`):** con el usuario en postura normal haciendo un leve movimiento de cabeza/mano (~2 s por evaluación), explorar combinaciones válidas `(Exposure, Gain)` (optimización bayesiana o búsqueda estructurada acotada) balanceando:
   - Mínimo ruido temporal (desviación estándar píxel a píxel entre frames consecutivos en zonas estáticas del fondo).
   - Penalización por desenfoque de movimiento si la exposición es demasiado larga.
   - Luminancia media de piel en rango objetivo (`~55%–68%`) con `<0.5%` de píxeles quemados en rostro.

### Etapa 2 — Captura Guiada (4 tomas) y Cálculo del LUT
Con los parámetros UVC ya fijados, guiar al usuario con cuenta regresiva:
1. **Captura A — Hoja blanca (ráfaga de 10 frames promediados):** referencia limpia para corregir desvío residual de balance de blancos en luz lineal.
2. **Captura B — Postura normal mirando a cámara (10 frames promediados):** referencia libre de ruido para histograma global, punto negro y tono de piel.
3. **Captura C — Acercamiento (~20 cm hacia la cámara/pantalla, 5 frames promediados):** restricción de seguridad para calibrar el *highlight roll-off* y evitar quemar la frente al inclinarse.
4. **Captura D — Giro lateral (~45°) o leve alejamiento (5 frames promediados):** validación de transiciones de sombra en rostro/cuello y control de ruido en fondo.

### Motor de Optimización de Color (Fase 2)
Optimizar el LUT en espacio perceptual (**Oklab** o **CIELAB**) + validación de la **línea de tono de piel en YCbCr** (~123°):
- Neutralizar desvío residual de Captura A.
- Fijar punto negro limpio sin aplastar detalle útil (Capturas B y D).
- Equilibrar contraste/medios tonos y naturalidad de piel (Captura B).
- Penalizar clipping en Captura C y ruido cromático en sombras de Captura D.
- Soportar `--style` con presets sutiles sobre la base calibrada: `neutral`, `warm_natural` y `filmic`.
- Exportar `<perfil>_<timestamp>.cube` (Adobe Cube 1.0, 33x33x33), generar comparativa visual `before_after.png` (y opcionalmente una ventana de vista previa en vivo aplicando el pipeline Python equivalente a OBS) y guardar el perfil completo en JSON.

### Comandos CLI esperados
- `calibrate`: ejecuta el asistente completo (Etapa 1 + Etapa 2 + generación de `.cube` y perfil).
- `preview <perfil>`: abre vista previa en vivo comparando señal cruda vs. LUT + Sharpen (sin OBS).
- `apply-uvc <perfil>`: reaplica los ajustes UVC guardados en el perfil (útil al iniciar el sistema, ya que webcams como la C920 reinician sus valores tras reiniciar el PC).
- `deploy-obs <perfil>`: **paso opcional** que se conecta a `obs-websocket` v5 (cuando OBS ya está abierto), crea/actualiza `clut_filter` con la ruta versionada del `.cube` y `sharpness_filter` sobre la fuente indicada.
- `restore-backup`: restaura el último snapshot UVC guardado.
- `list-devices`: lista cámaras y sus controles UVC con rangos reales.
- `simulate`: corre todo el pipeline matemático y de calibración de extremo a extremo usando un proveedor sintético (sin hardware físico ni OBS) y reporta métricas antes/después.

---

## 4. Arquitectura y Stack Técnico
- **Lenguaje:** Python 3.11+ (`pyproject.toml`, compatible con `uv` o `venv`).
- **Dependencias principales:** `av` (PyAV), `numpy`, `scipy`, `opencv-python`, `Pillow`, `pydantic`, `typer` (o `click`), `rich`, `obsws-python` (opcional/aislado en módulo OBS), `pytest`.
- **Módulos desacoplados con interfaces claras:**
  - `uvc/`: interfaz `UVCController` + backends concretos (Windows DirectShow/COM o wrapper `uvcc`, Linux `v4l2-ctl`, y `MockUVCController`).
  - `capture/`: interfaz `FrameProvider` + implementación principal `PyAVFrameProvider` (control explícito de `MJPEG`, `Rec. 709` y `Partial`/`Full`) + `MockFrameProvider`.
  - `vision/`: detección de rostro, detección/validación de ROI de hoja blanca, nitidez (Laplaciano), ruido temporal, detección de motion blur, clipping y ángulo de tono de piel YCbCr.
  - `color/`: conversiones sRGB/Linear/Oklab/YCbCr, réplica *clean-room* de filtros OBS (LUT trilineal + Sharpen), optimizador paramétrico del LUT, lector/escritor/validador `.cube` y generador de `before_after.png`.
  - `calibration/`: lógica de optimización física Etapa 1, asistente de 4 capturas Etapa 2 y gestor de perfiles/backups JSON.
  - `obs/`: cliente aislado `obs-websocket` v5 únicamente para despliegue/verificación opcional de filtros.
  - `cli.py`: interfaz de comandos.

---

## 5. Pruebas, Calidad y Git
- **Repositorio Git limpio:** inicializar con `.gitignore` excluyendo `.venv/`, `__pycache__/`, `.env`, capturas personales (`captures/`), previews y artefactos temporales (`output/`). Trabajar con commits atómicos y descriptivos.
- **Verificabilidad sin hardware:** construir una batería de pruebas `pytest` con imágenes sintéticas degradadas (tinte azulado frío, velo gris/rango lavado, baja exposición con ruido, frente quemada al acercarse) que valide:
  - Detección de clipping en hoja blanca y convergencia de balance de blancos.
  - Reducción medible de error de color/exposición tras aplicar el `.cube` re-leído desde disco.
  - Monotonía estricta, límites `[0, 1]` y comportamiento estable en las 8 esquinas del cubo.
  - Paridad entre el aplicador de LUT Python y un evaluador de referencia trilineal.
  - Rollback correcto ante interrupción en `MockUVCController`.

---

## 6. Instrucciones para Conductor (Planificación)
1. Antes de proponer el plan o escribir código, inspecciona el entorno local: sistema operativo, versión de Python, disponibilidad de `PyAV`/FFmpeg, y herramientas UVC disponibles (`v4l2-ctl` en Linux o interfaces DirectShow/`uvcc` en Windows).
2. Diseña tú mismo la división en especificaciones y tracks incrementales que consideres más limpia y mantenible según las dependencias reales del proyecto (sin forzar una estructura rígida predefinida).
3. Único requisito por cada track o hito que propongas: debe dejar un entregable funcional verificable con `pytest` (y con el comando `simulate` cuando aplique) y respaldado en Git antes de avanzar al siguiente.
4. Presenta el diagnóstico del entorno y tu propuesta de especificación/tracks para aprobación antes de comenzar la implementación.