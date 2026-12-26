# Guía de Estilo Python — AutoCamCal-OBS (`max_cam`)

## Principios Generales
- **Versión objetivo:** Python 3.11+ (desarrollo principal en 3.12).
- **Estilo:** PEP 8, longitud máxima de línea 100 caracteres, comillas dobles consistentes (`ruff format` / `ruff check`).
- **Tipado estático:** Type hints obligatorios en firmas de funciones públicas, métodos de interfaces y modelos Pydantic (`from __future__ import annotations` cuando mejore legibilidad).
- **Inmutabilidad y validación en límites:** Usar `pydantic.BaseModel` o `@dataclass(frozen=True, slots=True)` para configuraciones, rangos UVC, métricas y resultados de calibración.

## Diseño y Arquitectura
- **Interfaces explícitas:** Hardware (`UVCController`, `FrameProvider`) definido mediante `abc.ABC` o `typing.Protocol` para permitir intercambio limpio entre implementaciones físicas y `Mock*`.
- **Gestión segura de recursos:** Usar context managers (`__enter__`/`__exit__` o `contextlib.contextmanager`) para abrir/cerrar dispositivos de cámara y garantizar el rollback UVC incluso ante `KeyboardInterrupt` o excepciones.
- **NumPy y rendimiento:** Vectorizar operaciones de imagen y LUTs 3D en `float32`/`float64` evitando bucles Python sobre píxeles. Validar explícitamente `dtype` y rangos (`[0.0, 1.0]` vs `uint8 [0, 255]`).
- **Docstrings y comentarios:** Docstrings concisos estilo Google en módulos, clases y funciones públicas (en inglés). Comentar el *por qué* de invariantes técnicas (por ejemplo, `settle_ms`, `Rec. 709`, límites de pendiente).

## Pruebas (`pytest`)
- Ubicar pruebas en `tests/` reflejando la estructura de `src/max_cam/`.
- Nombrar pruebas de forma descriptiva: `test_<unidad>_<comportamiento_esperado>`.
- Todas las pruebas unitarias y de integración sin cámara deben ejecutarse de forma determinista sin depender de webcam física ni OBS abierto.
