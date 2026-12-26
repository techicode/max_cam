# Flujo de Trabajo y Política de Commits — AutoCamCal-OBS (`max_cam`)

## 1. Estrategia Git y Ramas
- **Repositorio remoto:** `origin` -> `https://github.com/techicode/max_cam.git` (cuenta GitHub `techicode` vía `gh`/SSH).
- **Rama principal:** `main` (siempre en estado verde: todos los tests pasan y `simulate` funciona cuando aplica).
- **Ramas por Track:** Cada track de Conductor trabaja en su propia rama `track/<track-id>` creada desde `main` (por ejemplo, `track/scaffold-core`, `track/color-engine`).
- **Integración a `main`:** Al completar y verificar un track, se realiza `git merge --no-ff track/<track-id>` sobre `main` para conservar trazabilidad clara del historial por track, seguido de `git push origin main` (y eliminación opcional de la rama local/remota ya integrada).

## 2. Política de Commits (Conventional Commits Atómicos)
- **Formato obligatorio:** `<tipo>(<alcance>): <descripción imperativa breve>`
  - `feat`: nueva funcionalidad o módulo (ej. `feat(color): add trilinear 3D LUT evaluator with OBS parity`)
  - `fix`: corrección de error o ajuste de borde (ej. `fix(uvc): restore initial snapshot on KeyboardInterrupt`)
  - `test`: pruebas unitarias o sintéticas (ej. `test(cube): verify monotonicity and 8 corners after reload`)
  - `refactor`: mejora interna sin cambio de comportamiento
  - `docs`: documentación o artefactos Conductor (`docs(conductor): initialize project setup`)
  - `chore`: configuración de proyecto, dependencias o tooling (`chore(repo): add pyproject.toml and gitignore`)
- **Reglas de granularidad y push:**
  - Cada commit debe ser **atómico** (correspondiente a una tarea o subtarea lógica completa y coherente) y no mezclar cambios no relacionados.
  - Nunca commitear archivos ignorados, capturas personales (`captures/`), artefactos temporales (`output/`), `.venv/` ni credenciales.
  - **Push remoto:** Se realiza `git push` a `origin` al cerrar cada **fase** o al integrar un **track** completo en `main`.

## 3. Política de TDD y Calidad
- **TDD Moderado:** Los tests en `pytest` se escriben junto con la implementación de cada tarea (y antes del commit). Toda lógica matemática, de color, validación `.cube`, estado de perfiles y rollback debe tener cobertura determinista sin hardware real.
- **Revisión y calidad de código:** Auto-revisión rigurosa del diff antes de commitear (funciones pequeñas, sin duplicación, manejo explícito de errores y limpieza de recursos/cámara).

## 4. Checkpoints de Verificación (Gate Obligatorio)
Antes de **cada commit**:
1. Ejecutar `uv run pytest` (todos los tests deben pasar sin skips ni regresiones).
2. Si el cambio afecta al pipeline de calibración o CLI, ejecutar `uv run max-cam simulate` (cuando esté implementado) y verificar métricas válidas.
3. Revisar `git status` y `git diff --staged` para asegurar que el commit sea limpio y atómico.

Antes de **cerrar cada Track y hacer merge a `main`**:
1. Ejecutar la suite completa `uv run pytest` + verificación CLI (`simulate` / comandos disponibles).
2. Confirmar que el entregable cumple todos los criterios de aceptación de `spec.md` y `plan.md` del track.
3. Actualizar `conductor/tracks.md` y hacer `merge --no-ff` a `main` + `git push origin main`.
