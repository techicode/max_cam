"""Didactic Tkinter GUI application for guided AutoCamCal-OBS calibration."""

from __future__ import annotations

import logging
import queue
import threading
import time
import tkinter as tk
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from PIL import Image, ImageTk

from max_cam.calibration import ProfileStore
from max_cam.exceptions import MaxCamError
from max_cam.gui.session import (
    STEP_DESCRIPTIONS,
    CalibrationStep,
    GuiCalibrationSession,
    GuiSessionArtifacts,
    GuiSessionConfig,
    LiveFrameSample,
)
from max_cam.logging_utils import configure_logging, shutdown_logging
from max_cam.models import ColorRange, ColorStyle
from max_cam.obs import OBSFilterDeployer
from max_cam.uvc import discover_uvc_devices

logger = logging.getLogger("max_cam.gui.app")

_STEP_ORDER: tuple[CalibrationStep, ...] = (
    CalibrationStep.FRAMING_BASELINE,
    CalibrationStep.STAGE1_FOCUS,
    CalibrationStep.STAGE1_WHITE_BALANCE,
    CalibrationStep.STAGE1_EXPOSURE_GAIN,
    CalibrationStep.CAPTURE_A,
    CalibrationStep.CAPTURE_B,
    CalibrationStep.CAPTURE_C,
    CalibrationStep.CAPTURE_D,
    CalibrationStep.OPTIMIZE_AND_FINAL,
    CalibrationStep.COMPLETE,
)

_ACTION_LABELS: dict[CalibrationStep, str] = {
    CalibrationStep.FRAMING_BASELINE: "Guardar Punto Inicial y Continuar",
    CalibrationStep.STAGE1_FOCUS: "Ejecutar Calibración de Focus",
    CalibrationStep.STAGE1_WHITE_BALANCE: "Ejecutar White Balance (Hoja Blanca)",
    CalibrationStep.STAGE1_EXPOSURE_GAIN: "Ejecutar Exposición y Ganancia",
    CalibrationStep.CAPTURE_A: "Capturar Toma A — Hoja Blanca",
    CalibrationStep.CAPTURE_B: "Capturar Toma B — Postura Normal",
    CalibrationStep.CAPTURE_C: "Capturar Toma C — Acercamiento ~20 cm",
    CalibrationStep.CAPTURE_D: "Capturar Toma D — Giro ~45°",
    CalibrationStep.OPTIMIZE_AND_FINAL: "Generar LUT .cube y Captura Final",
    CalibrationStep.COMPLETE: "Desplegar Filtros en OBS",
}


class MaxCamGuiApp:
    """Interactive Tkinter window guiding framing, UVC tuning, 4-shot capture, and comparison."""

    def __init__(
        self,
        root: tk.Tk,
        initial_config: GuiSessionConfig | None = None,
        *,
        countdown_s: int = 3,
        show_log_panel: bool = False,
        log_file: Path | None = None,
        auto_start: bool = True,
    ) -> None:
        self.root = root
        self.config = initial_config or GuiSessionConfig()
        self._countdown_s = max(0, countdown_s)
        self._show_log_panel = show_log_panel
        self._log_file = log_file

        self._ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._frame_lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._latest_sample: LiveFrameSample | None = None
        self._step_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._camera_thread: threading.Thread | None = None
        self._overlay_thread: threading.Thread | None = None
        self._latest_raw_rgb: Any = None
        self._latest_raw_seq: int = 0
        self._busy = False
        self._countdown_text: str | None = None

        self.session: GuiCalibrationSession | None = None
        self._photo_live: ImageTk.PhotoImage | None = None
        self._photo_cmp: ImageTk.PhotoImage | None = None
        self._cmp_source_image: Image.Image | None = None
        self._cmp_last_size: tuple[int, int] = (0, 0)

        self._configure_window()
        self._build_variables()
        self._build_layout()

        if show_log_panel or log_file is not None:
            configure_logging(
                enabled=True,
                log_file=log_file,
                gui_sink=lambda line: self._ui_queue.put(("log", line)),
            )

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(40, self._poll_ui_queue)

        if auto_start:
            self.root.after(120, self.connect_camera)

    def _configure_window(self) -> None:
        self.root.title("AutoCamCal-OBS — Asistente Guiado de Calibración")
        self.root.geometry("1220x820")
        self.root.minsize(1020, 700)
        self.root.configure(bg="#151820")

        style = ttk.Style(self.root)
        with suppress(tk.TclError):
            style.theme_use("clam")
        style.configure("TFrame", background="#151820")
        style.configure("Card.TFrame", background="#1e232e", relief="flat")
        style.configure(
            "TLabel",
            background="#151820",
            foreground="#e6ebf5",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Card.TLabel",
            background="#1e232e",
            foreground="#e6ebf5",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Title.TLabel",
            background="#1e232e",
            foreground="#7ce0a8",
            font=("Segoe UI", 12, "bold"),
        )
        style.configure(
            "TNotebook",
            background="#151820",
            borderwidth=0,
        )
        style.configure(
            "TNotebook.Tab",
            background="#222836",
            foreground="#cfd8e8",
            padding=(12, 6),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#2f384a")],
            foreground=[("selected", "#ffffff")],
        )

    def _build_variables(self) -> None:
        self.var_profile = tk.StringVar(value=self.config.profile_name)
        self.var_device = tk.StringVar(value=self.config.device or "Automático")
        self.var_range = tk.StringVar(value=self.config.color_range.value)
        self.var_style = tk.StringVar(value=self.config.style.value)
        self.var_demo = tk.BooleanVar(value=self.config.demo_mode)
        self.var_lut_live = tk.BooleanVar(value=False)

        base_title, base_desc = STEP_DESCRIPTIONS[CalibrationStep.FRAMING_BASELINE]
        self.var_step_title = tk.StringVar(value=base_title)
        self.var_step_desc = tk.StringVar(value=base_desc)
        self.var_live_metrics = tk.StringVar(value="Cámara desconectada.")
        self.var_status = tk.StringVar(value="Listo para conectar cámara.")

        self.var_obs_source = tk.StringVar(value="Webcam C920")
        self.var_obs_host = tk.StringVar(value="localhost")
        self.var_obs_port = tk.StringVar(value="4455")
        self.var_obs_pass = tk.StringVar(value="")

    def _build_layout(self) -> None:
        # Top control bar
        top = ttk.Frame(self.root, style="Card.TFrame", padding=10)
        top.pack(fill="x", padx=10, pady=(10, 6))

        ttk.Label(top, text="Perfil:", style="Card.TLabel").pack(side="left", padx=(0, 4))
        ttk.Entry(top, textvariable=self.var_profile, width=14).pack(side="left", padx=(0, 10))

        ttk.Label(top, text="Cámara:", style="Card.TLabel").pack(side="left", padx=(0, 4))
        dev_names = ["Automático"]
        if not self.config.demo_mode:
            with suppress(Exception):
                dev_names.extend(d.name for d in discover_uvc_devices())
        self.combo_device = ttk.Combobox(
            top,
            textvariable=self.var_device,
            values=dev_names,
            width=24,
            state="readonly",
        )
        self.combo_device.pack(side="left", padx=(0, 10))

        ttk.Label(top, text="Rango OBS:", style="Card.TLabel").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            top,
            textvariable=self.var_range,
            values=[ColorRange.PARTIAL.value, ColorRange.FULL.value],
            width=9,
            state="readonly",
        ).pack(side="left", padx=(0, 10))

        ttk.Label(top, text="Estilo:", style="Card.TLabel").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            top,
            textvariable=self.var_style,
            values=[s.value for s in ColorStyle],
            width=13,
            state="readonly",
        ).pack(side="left", padx=(0, 10))

        tk.Checkbutton(
            top,
            text="Modo Demo",
            variable=self.var_demo,
            bg="#1e232e",
            fg="#e6ebf5",
            selectcolor="#2c3445",
            activebackground="#1e232e",
        ).pack(side="left", padx=(0, 10))

        self.btn_connect = tk.Button(
            top,
            text="Conectar Cámara",
            command=self.connect_camera,
            bg="#2b6cb0",
            fg="#ffffff",
            relief="flat",
            padx=10,
            pady=4,
            takefocus=0,
        )
        self.btn_connect.pack(side="left", padx=(0, 6))

        self.btn_cancel = tk.Button(
            top,
            text="Cancelar / Restaurar UVC",
            command=self.cancel_session,
            bg="#8b2e2e",
            fg="#ffffff",
            relief="flat",
            padx=10,
            pady=4,
            takefocus=0,
        )
        self.btn_cancel.pack(side="right")

        # Main split: Left video/comparison notebook, Right didactic stepper & metrics
        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=10, pady=4)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        self.notebook = ttk.Notebook(left)
        self.notebook.pack(fill="both", expand=True)

        tab_live = ttk.Frame(self.notebook, style="Card.TFrame")
        tab_cmp = ttk.Frame(self.notebook, style="Card.TFrame")
        self.notebook.add(tab_live, text="  Cámara en Vivo (Guías)  ")
        self.notebook.add(tab_cmp, text="  Punto Inicial vs. Resultado Final  ")

        self.lbl_live_video = tk.Label(
            tab_live,
            bg="#0e1116",
            text="Esperando señal de cámara...",
            fg="#8c96a8",
        )
        self.lbl_live_video.pack(fill="both", expand=True, padx=6, pady=6)

        live_ctrl = ttk.Frame(tab_live, style="Card.TFrame", padding=(8, 4))
        live_ctrl.pack(fill="x")
        self.chk_lut_live = tk.Checkbutton(
            live_ctrl,
            text="Previsualizar LUT + Sharpen en Vivo (Paridad OBS)",
            variable=self.var_lut_live,
            command=self._on_toggle_live_lut,
            state="disabled",
            bg="#1e232e",
            fg="#9ee6bf",
            selectcolor="#2c3445",
            activebackground="#1e232e",
        )
        self.chk_lut_live.pack(side="left")

        self.lbl_cmp_image = tk.Label(
            tab_cmp,
            bg="#0e1116",
            text="Aquí aparecerá la comparativa Punto Inicial vs. Resultado Final.",
            fg="#8c96a8",
        )
        self.lbl_cmp_image.pack(fill="both", expand=True, padx=6, pady=6)
        self.lbl_cmp_image.bind("<Configure>", self._on_cmp_resize)

        # Right sidebar: Stepper + Instruction card + Metrics + Action button + OBS panel
        right = ttk.Frame(body, style="Card.TFrame", width=380, padding=12)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        ttk.Label(right, text="Progreso de Calibración", style="Title.TLabel").pack(anchor="w")
        self.step_labels: dict[CalibrationStep, tk.Label] = {}
        stepper_box = tk.Frame(right, bg="#1e232e")
        stepper_box.pack(fill="x", pady=(6, 10))
        for st in _STEP_ORDER:
            lbl = tk.Label(
                stepper_box,
                text=f"○  {STEP_DESCRIPTIONS[st][0]}",
                anchor="w",
                bg="#1e232e",
                fg="#98a2b3",
                font=("Segoe UI", 9),
            )
            lbl.pack(fill="x", pady=1)
            self.step_labels[st] = lbl

        instr_card = tk.Frame(right, bg="#252c3a", padx=10, pady=10)
        instr_card.pack(fill="x", pady=(2, 10))
        tk.Label(
            instr_card,
            textvariable=self.var_step_title,
            bg="#252c3a",
            fg="#7ce0a8",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            instr_card,
            textvariable=self.var_step_desc,
            bg="#252c3a",
            fg="#e6ebf5",
            font=("Segoe UI", 9),
            justify="left",
            wraplength=330,
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        self.btn_action = tk.Button(
            right,
            text=_ACTION_LABELS[CalibrationStep.FRAMING_BASELINE],
            command=self.execute_current_step,
            bg="#2f855a",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=12,
            pady=9,
            state="disabled",
        )
        self.btn_action.pack(fill="x", pady=(0, 10))

        metrics_box = tk.Frame(right, bg="#181c24", padx=8, pady=8)
        metrics_box.pack(fill="both", expand=True)
        tk.Label(
            metrics_box,
            text="Métricas y Estado en Vivo",
            bg="#181c24",
            fg="#9ec5ff",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            metrics_box,
            textvariable=self.var_live_metrics,
            bg="#181c24",
            fg="#d7dfed",
            font=("Consolas", 9),
            justify="left",
            wraplength=330,
            anchor="nw",
        ).pack(fill="both", expand=True, pady=(4, 0))

        # Compact OBS Deploy box (enabled at COMPLETE)
        obs_box = tk.Frame(right, bg="#222836", padx=8, pady=6)
        obs_box.pack(fill="x", pady=(8, 0))
        tk.Label(
            obs_box,
            text="Despliegue OBS (WebSocket v5)",
            bg="#222836",
            fg="#cfd8e8",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        tk.Label(obs_box, text="Fuente:", bg="#222836", fg="#b8c2d4", font=("Segoe UI", 8)).grid(
            row=1, column=0, sticky="w"
        )
        ttk.Entry(obs_box, textvariable=self.var_obs_source, width=22).grid(
            row=1, column=1, sticky="ew", padx=(4, 0)
        )
        tk.Label(
            obs_box,
            text="Host:Puerto",
            bg="#222836",
            fg="#b8c2d4",
            font=("Segoe UI", 8),
        ).grid(row=2, column=0, sticky="w", pady=(3, 0))
        hp = tk.Frame(obs_box, bg="#222836")
        hp.grid(row=2, column=1, sticky="ew", padx=(4, 0), pady=(3, 0))
        ttk.Entry(hp, textvariable=self.var_obs_host, width=12).pack(side="left")
        ttk.Entry(hp, textvariable=self.var_obs_port, width=6).pack(side="left", padx=(4, 0))
        tk.Label(
            obs_box,
            text="Contraseña:",
            bg="#222836",
            fg="#b8c2d4",
            font=("Segoe UI", 8),
        ).grid(row=3, column=0, sticky="w", pady=(3, 0))
        ttk.Entry(obs_box, textvariable=self.var_obs_pass, show="*", width=22).grid(
            row=3, column=1, sticky="ew", padx=(4, 0), pady=(3, 0)
        )
        self.btn_deploy_obs = tk.Button(
            obs_box,
            text="Desplegar Perfil en OBS",
            command=self.deploy_profile_to_obs,
            bg="#3182ce",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=8,
            pady=5,
            takefocus=0,
        )
        self.btn_deploy_obs.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        obs_box.columnconfigure(1, weight=1)

        # Bottom status + optional live log panel
        bottom = ttk.Frame(self.root, style="Card.TFrame", padding=(10, 6))
        bottom.pack(fill="x", padx=10, pady=(4, 10))
        tk.Label(
            bottom,
            textvariable=self.var_status,
            bg="#1e232e",
            fg="#b8c4d8",
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill="x")

        if self._show_log_panel:
            self.txt_log = tk.Text(
                bottom,
                height=7,
                bg="#0d1015",
                fg="#9de0b5",
                font=("Consolas", 8),
                state="disabled",
                wrap="none",
            )
            self.txt_log.pack(fill="x", pady=(6, 0))
        else:
            self.txt_log = None

    def _build_session_config(self) -> GuiSessionConfig:
        dev_choice = self.var_device.get().strip()
        device = None if dev_choice in ("", "Automático") else dev_choice
        return GuiSessionConfig(
            profile_name=self.var_profile.get().strip() or "dia",
            device=device,
            style=ColorStyle(self.var_style.get()),
            color_range=ColorRange(self.var_range.get()),
            demo_mode=bool(self.var_demo.get()),
            demo_scene=self.config.demo_scene,
            output_dir=self.config.output_dir,
            profiles_dir=self.config.profiles_dir,
            backups_dir=self.config.backups_dir,
        )

    def connect_camera(self, *, force: bool = False) -> None:
        """Open camera/UVC session cleanly and start the background live preview loop."""
        if self._busy:
            return
        if (
            not force
            and self.session is not None
            and (
                self.session.step is not CalibrationStep.FRAMING_BASELINE
                or self.session.completed
            )
        ):
            confirm = True
            with suppress(tk.TclError):
                confirm = messagebox.askyesno(
                    "Reconectar cámara",
                    "¿Deseas reconectar la cámara y reiniciar el asistente al Paso 1?\n\n"
                    "Nota: si ya completaste la calibración, tu perfil .json y LUT .cube "
                    "permanecen guardados en disco y puedes desplegarlos en OBS sin recalibrar.",
                )
            if not confirm:
                return

        self._stop_camera_thread()
        if self.session is not None:
            self.session.cancel_and_restore()
            self.session = None

        self._reset_comparison_view()

        cfg = self._build_session_config()
        session = GuiCalibrationSession(cfg)
        try:
            dev = session.start()
        except MaxCamError as exc:
            logger.error("Could not open camera: %s", exc)
            self.var_status.set(f"Error al abrir cámara: {exc}")
            with suppress(tk.TclError):
                messagebox.showerror("Cámara ocupada o no disponible", str(exc))
            return

        self.session = session
        self.var_lut_live.set(False)
        self.chk_lut_live.configure(state="disabled")
        self.btn_action.configure(state="normal")
        self.var_status.set(f"Conectado a '{dev.name}' ({dev.backend}).")
        self._refresh_stepper_ui()

        self._stop_event.clear()
        self._latest_raw_rgb = None
        self._latest_raw_seq = 0
        self._camera_thread = threading.Thread(target=self._camera_grab_loop, daemon=True)
        self._overlay_thread = threading.Thread(target=self._overlay_worker_loop, daemon=True)
        self._camera_thread.start()
        self._overlay_thread.start()

    def _stop_camera_thread(self) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        for t in (self._camera_thread, self._overlay_thread):
            if t is not None and t.is_alive():
                t.join(timeout=1.5)
        self._camera_thread = None
        self._overlay_thread = None

    def _camera_grab_loop(self) -> None:
        """Drain camera frames continuously into a 1-slot buffer to prevent DirectShow lag."""
        while not self._stop_event.is_set():
            sess = self.session
            if sess is None:
                break
            acquired = self._step_lock.acquire(timeout=0.05)
            if not acquired:
                continue
            try:
                if sess.frames is None:
                    break
                captured = sess.frames.read_frame()
                with self._frame_lock:
                    self._latest_raw_rgb = captured.rgb
                    self._latest_raw_seq += 1
                self._new_frame_event.set()
                # MockFrameProvider has no hardware frame pacing; pace gently in demo mode.
                if sess.config.demo_mode:
                    time.sleep(0.03)
            except Exception as exc:
                logger.warning("Live frame read failed: %s", exc)
                self._ui_queue.put(("status", f"Error de lectura de frame: {exc}"))
                time.sleep(0.20)
            finally:
                self._step_lock.release()

    def _overlay_worker_loop(self) -> None:
        """Render overlays only for the freshest available frame (drops intermediate frames)."""
        last_seq = -1
        while not self._stop_event.is_set():
            sess = self.session
            if sess is None:
                break
            with self._frame_lock:
                raw_rgb = self._latest_raw_rgb
                seq = self._latest_raw_seq
            if raw_rgb is None or seq == last_seq:
                self._new_frame_event.wait(timeout=0.05)
                self._new_frame_event.clear()
                continue
            last_seq = seq
            try:
                sample = sess.render_live_sample(
                    raw_rgb,
                    countdown_text=self._countdown_text,
                    max_display_width=780,
                )
                with self._frame_lock:
                    self._latest_sample = sample
            except Exception as exc:
                logger.warning("Overlay render failed: %s", exc)
                time.sleep(0.05)

    def _on_toggle_live_lut(self) -> None:
        if self.session is not None:
            self.session.live_lut_preview = bool(self.var_lut_live.get())
            logger.info("Live LUT preview toggled -> %s", self.session.live_lut_preview)

    def execute_current_step(self) -> None:
        """Dispatch the active calibration step asynchronously on a worker thread."""
        if self._busy or self.session is None:
            return
        step = self.session.step
        if step is CalibrationStep.COMPLETE:
            self.deploy_profile_to_obs()
            return

        handlers: dict[CalibrationStep, Callable[[], None]] = {
            CalibrationStep.FRAMING_BASELINE: self._do_initial_baseline,
            CalibrationStep.STAGE1_FOCUS: self._do_focus,
            CalibrationStep.STAGE1_WHITE_BALANCE: self._do_white_balance,
            CalibrationStep.STAGE1_EXPOSURE_GAIN: self._do_exposure_gain,
            CalibrationStep.CAPTURE_A: lambda: self._do_stage2_capture("A"),
            CalibrationStep.CAPTURE_B: lambda: self._do_stage2_capture("B"),
            CalibrationStep.CAPTURE_C: lambda: self._do_stage2_capture("C"),
            CalibrationStep.CAPTURE_D: lambda: self._do_stage2_capture("D"),
            CalibrationStep.OPTIMIZE_AND_FINAL: self._do_finalize,
        }
        handler = handlers.get(step)
        if handler is not None:
            self._run_async(handler)

    def _run_async(self, fn: Callable[[], None]) -> None:
        self._busy = True
        self.btn_action.configure(state="disabled")
        self.btn_deploy_obs.configure(state="disabled")
        self.var_status.set("Ejecutando paso actual...")

        def _worker() -> None:
            try:
                fn()
            except Exception as exc:
                logger.exception("Step execution failed: %s", exc)
                self._ui_queue.put(("error", str(exc)))
            finally:
                self._ui_queue.put(("done_step", None))

        threading.Thread(target=_worker, daemon=True).start()

    def _do_initial_baseline(self) -> None:
        assert self.session is not None
        with self._step_lock:
            path = self.session.capture_initial_baseline()
        self._ui_queue.put(("status", f"Punto inicial guardado en {path}"))

    def _do_focus(self) -> None:
        assert self.session is not None
        with self._step_lock:
            focus, sharp = self.session.run_focus_step()
        self._ui_queue.put(("status", f"Focus óptimo={focus} (nitidez={sharp:.1f})"))

    def _do_white_balance(self) -> None:
        assert self.session is not None
        with self._step_lock:
            wb, rep = self.session.run_white_balance_step()
        self._ui_queue.put(("status", f"White Balance={wb}K (hoja={rep.status})"))

    def _do_exposure_gain(self) -> None:
        assert self.session is not None
        with self._step_lock:
            res = self.session.run_exposure_gain_step()
        self._ui_queue.put(
            (
                "status",
                f"Exposure={res.exposure_value}, Gain={res.gain_value}, "
                f"SkinLuma={res.skin_luma:.2f}",
            )
        )

    def _do_stage2_capture(self, shot_key: str) -> None:
        assert self.session is not None
        for sec in range(self._countdown_s, 0, -1):
            self._countdown_text = str(sec)
            time.sleep(1.0)
        self._countdown_text = "CAPTURANDO"
        with self._step_lock:
            self.session.capture_stage2_shot(shot_key)
        self._countdown_text = None
        self._ui_queue.put(("status", f"Captura {shot_key} completada."))

    def _do_finalize(self) -> None:
        assert self.session is not None
        with self._step_lock:
            artifacts = self.session.finalize_and_capture_result()
        self._ui_queue.put(("artifacts", artifacts))

    def _deploy_profile_worker(self) -> None:
        profile_name = self.var_profile.get().strip() or "dia"
        if self.session is not None and self.session.artifacts is not None:
            profile = self.session.artifacts.stage2.profile
        else:
            profile = ProfileStore(self.config.profiles_dir).load(profile_name)
        port_int = int(self.var_obs_port.get().strip() or "4455")
        deployer = OBSFilterDeployer(
            host=self.var_obs_host.get().strip() or "localhost",
            port=port_int,
            password=self.var_obs_pass.get() or None,
        )
        rep = deployer.deploy_profile(
            profile,
            source_name=self.var_obs_source.get().strip() or "Webcam C920",
        )
        logger.info(
            "Deployed profile '%s' to OBS '%s': LUT=%s, Sharpen=%s",
            profile.name,
            rep.source_name,
            rep.lut_action,
            rep.sharpen_action,
        )
        self._ui_queue.put(
            (
                "status",
                f"OBS actualizado ({rep.source_name}): "
                f"LUT={rep.lut_action}, Sharpen={rep.sharpen_action}",
            )
        )

    def deploy_profile_to_obs(self) -> None:
        """Deploy active calibration artifacts or a saved profile from disk to OBS."""
        if self._busy:
            return
        self._run_async(self._deploy_profile_worker)

    def _poll_ui_queue(self) -> None:
        if self._stop_event.is_set() and self.session is None:
            return
        latest_sample: LiveFrameSample | None = None
        with self._frame_lock:
            if self._latest_sample is not None:
                latest_sample = self._latest_sample
                self._latest_sample = None
        if latest_sample is not None:
            self._render_live_sample(latest_sample)

        with suppress(queue.Empty):
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "status":
                    self.var_status.set(str(payload))
                elif kind == "error":
                    self.var_status.set(f"Error: {payload}")
                    with suppress(tk.TclError):
                        messagebox.showerror("Error de Calibración", str(payload))
                elif kind == "artifacts":
                    self._show_final_artifacts(payload)
                elif kind == "log":
                    self._append_log_line(str(payload))
                elif kind == "done_step":
                    self._busy = False
                    self.btn_deploy_obs.configure(state="normal")
                    if self.session is not None:
                        self.btn_action.configure(state="normal")
                        self._refresh_stepper_ui()
        with suppress(tk.TclError):
            self.root.after(15, self._poll_ui_queue)

    def _reset_comparison_view(self) -> None:
        self._cmp_source_image = None
        self._photo_cmp = None
        self._cmp_last_size = (0, 0)
        with suppress(tk.TclError):
            self.lbl_cmp_image.configure(
                image="",
                text="Aquí aparecerá la comparativa Punto Inicial vs. Resultado Final.",
            )
            self.notebook.select(0)
            self.var_live_metrics.set("Conectando cámara...")

    def _on_cmp_resize(self, event: Any) -> None:
        if self._cmp_source_image is None:
            return
        w = int(getattr(event, "width", 0))
        h = int(getattr(event, "height", 0))
        if w < 120 or h < 120:
            return
        target = (max(320, w - 12), max(220, h - 12))
        if target == self._cmp_last_size:
            return
        self._render_cmp_image(target)

    def _render_cmp_image(self, max_size: tuple[int, int] | None = None) -> None:
        if self._cmp_source_image is None:
            return
        if max_size is None:
            w = self.lbl_cmp_image.winfo_width()
            h = self.lbl_cmp_image.winfo_height()
            max_size = (w - 12, h - 12) if w > 120 and h > 120 else (780, 500)
        src = self._cmp_source_image
        scale = min(max_size[0] / src.width, max_size[1] / src.height)
        new_w = max(160, int(round(src.width * scale)))
        new_h = max(90, int(round(src.height * scale)))
        resized = src.resize((new_w, new_h), Image.Resampling.BILINEAR)
        self._cmp_last_size = max_size
        self._photo_cmp = ImageTk.PhotoImage(resized)
        self.lbl_cmp_image.configure(image=self._photo_cmp, text="")

    def _render_live_sample(self, sample: LiveFrameSample) -> None:
        img = Image.fromarray(sample.display_rgb, mode="RGB")
        lbl_w = self.lbl_live_video.winfo_width()
        lbl_h = self.lbl_live_video.winfo_height()
        if lbl_w > img.width + 24 and lbl_h > img.height + 24:
            scale = min((lbl_w - 12) / img.width, (lbl_h - 12) / img.height)
            if scale > 1.02:
                img = img.resize(
                    (int(round(img.width * scale)), int(round(img.height * scale))),
                    Image.Resampling.BILINEAR,
                )
        self._photo_live = ImageTk.PhotoImage(img)
        self.lbl_live_video.configure(image=self._photo_live, text="")

        if self.session is not None and self.session.step is CalibrationStep.COMPLETE:
            return

        if sample.white_sheet is not None:
            ws = sample.white_sheet
            r, g, b = ws.mean_rgb_8bit
            self.var_live_metrics.set(
                f"Hoja Blanca ({ws.status})\n"
                f"RGB medio (8-bit): ({r:.1f}, {g:.1f}, {b:.1f})\n"
                f"Zona lineal (140-210): {'SI' if ws.in_linear_zone else 'NO'}\n"
                f"Clipping >=245: {ws.clipped_fraction:.2%} (meta < 1%)\n"
                f"Desvío WB: {ws.wb_error_rgb:.1f}"
            )
        elif sample.framing is not None:
            fr = sample.framing
            self.var_live_metrics.set(
                f"Rostro detectado: {'SI' if fr.face_roi.detected else 'NO (fallback)'}\n"
                f"Centrado: {'OK' if fr.centered else 'Ajustar'}\n"
                f"Guía: {fr.hint}\n"
                f"Luminancia rostro: {fr.luma:.2f}"
            )

    def _show_final_artifacts(self, artifacts: GuiSessionArtifacts) -> None:
        opt = artifacts.stage2.optimization
        s1 = artifacts.stage1
        self.var_live_metrics.set(
            f"Resultado Final (verificado en disco)\n"
            f"UVC: Focus={s1.focus_value}, WB={s1.white_balance_kelvin}K, "
            f"Exp={s1.exposure_value}, Gain={s1.gain_value}\n"
            f"WB Oklab dE: {opt.before_white_delta_e:.4f} -> {opt.after_white_delta_e:.4f}\n"
            f"Piel Luma: {opt.before_skin_luma:.3f} -> {opt.after_skin_luma:.3f}\n"
            f"Piel YCbCr err: {opt.before_skin_angle_err:.1f}° -> {opt.after_skin_angle_err:.1f}°\n"
            f"Clipping C: {opt.before_closeup_clipped:.3f} -> {opt.after_closeup_clipped:.3f}\n"
            f"Negro P02: {opt.before_black_p02:.3f} -> {opt.after_black_p02:.3f}\n"
            f"LUT: {artifacts.stage2.lut_path.name}"
        )

        with Image.open(artifacts.initial_vs_final_path) as cmp_img:
            self._cmp_source_image = cmp_img.copy()
        self._cmp_last_size = (0, 0)
        self._render_cmp_image()
        self.notebook.select(1)

        self.chk_lut_live.configure(state="normal")
        self.var_lut_live.set(True)
        self.var_status.set(
            f"¡Listo! Comparativa guardada en {artifacts.initial_vs_final_path}"
        )

    def _refresh_stepper_ui(self) -> None:
        if self.session is None:
            return
        current = self.session.step
        cur_idx = _STEP_ORDER.index(current)
        for idx, st in enumerate(_STEP_ORDER):
            title = STEP_DESCRIPTIONS[st][0]
            lbl = self.step_labels[st]
            if idx < cur_idx or (st is CalibrationStep.COMPLETE and self.session.completed):
                lbl.configure(text=f"✓  {title}", fg="#7ce0a8")
            elif idx == cur_idx:
                lbl.configure(text=f"▶  {title}", fg="#ffffff", font=("Segoe UI", 9, "bold"))
            else:
                lbl.configure(text=f"○  {title}", fg="#8c96a8", font=("Segoe UI", 9))

        self.var_step_title.set(STEP_DESCRIPTIONS[current][0])
        self.var_step_desc.set(STEP_DESCRIPTIONS[current][1])
        self.btn_action.configure(text=_ACTION_LABELS[current])

    def _append_log_line(self, line: str) -> None:
        if self.txt_log is None:
            return
        with suppress(tk.TclError):
            self.txt_log.configure(state="normal")
            self.txt_log.insert("end", line + "\n")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")

    def run_automated_demo_walkthrough(self, *, close_after_ms: int = 800) -> None:
        """Execute all steps automatically in --demo mode for live end-to-end verification."""
        def _auto() -> None:
            while not self._stop_event.is_set() and self.session is None:
                time.sleep(0.05)
            if self.session is None:
                return
            for fn in (
                self._do_initial_baseline,
                self._do_focus,
                self._do_white_balance,
                self._do_exposure_gain,
                lambda: self._do_stage2_capture("A"),
                lambda: self._do_stage2_capture("B"),
                lambda: self._do_stage2_capture("C"),
                lambda: self._do_stage2_capture("D"),
                self._do_finalize,
            ):
                if self._stop_event.is_set():
                    return
                fn()
                self._ui_queue.put(("done_step", None))
                time.sleep(0.05)
            if close_after_ms >= 0:
                self.root.after(close_after_ms, self.on_close)

        threading.Thread(target=_auto, daemon=True).start()

    def cancel_session(self) -> None:
        """Cancel active calibration and restore initial UVC snapshot."""
        self._stop_camera_thread()
        if self.session is not None:
            restored = self.session.cancel_and_restore()
            self.session = None
            self.var_status.set(
                "Calibración cancelada; UVC restaurado."
                if restored
                else "Sesión cerrada."
            )
        self.btn_action.configure(state="disabled")

    def on_close(self) -> None:
        """Safely stop threads, rollback UVC if incomplete, close logs, and destroy window."""
        self._stop_camera_thread()
        if self.session is not None:
            self.session.cancel_and_restore()
            self.session = None
        shutdown_logging()
        with suppress(tk.TclError):
            self.root.destroy()


def launch_gui(
    config: GuiSessionConfig | None = None,
    *,
    countdown_s: int = 3,
    show_log_panel: bool = False,
    log_file: Path | None = None,
    auto_demo_walkthrough: bool = False,
) -> Path | None:
    """Launch the Tkinter didactic calibration GUI and return active log path if any."""
    active_log = None
    root = tk.Tk()
    app = MaxCamGuiApp(
        root,
        initial_config=config,
        countdown_s=countdown_s,
        show_log_panel=show_log_panel,
        log_file=log_file,
        auto_start=True,
    )
    if show_log_panel or log_file is not None:
        for h in logging.getLogger("max_cam").handlers:
            base = getattr(h, "baseFilename", None)
            if base:
                active_log = Path(base)
                break
    if auto_demo_walkthrough:
        app.run_automated_demo_walkthrough(close_after_ms=600)
    root.mainloop()
    return active_log
