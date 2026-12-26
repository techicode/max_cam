"""Windows DirectShow COM backend for dynamic UVC camera control."""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from max_cam.exceptions import DeviceNotFoundError, UVCControlError
from max_cam.models import (
    UVCControlName,
    UVCControlSpec,
    UVCControlState,
    UVCDeviceInfo,
)
from max_cam.uvc.base import UVCController

# DirectShow CameraControl / VideoProcAmp flags
DSHOW_FLAGS_AUTO = 0x0001
DSHOW_FLAGS_MANUAL = 0x0002

# CameraControlProperty IDs (strmif.h)
_CAM_CTRL_EXPOSURE = 4
_CAM_CTRL_FOCUS = 6

# VideoProcAmpProperty IDs (strmif.h)
_PROC_AMP_BRIGHTNESS = 0
_PROC_AMP_CONTRAST = 1
_PROC_AMP_SATURATION = 3
_PROC_AMP_SHARPNESS = 4
_PROC_AMP_WHITE_BALANCE = 7
_PROC_AMP_BACKLIGHT_COMP = 8
_PROC_AMP_GAIN = 9

_CAMERA_CONTROL_MAP: dict[UVCControlName, int] = {
    UVCControlName.EXPOSURE: _CAM_CTRL_EXPOSURE,
    UVCControlName.FOCUS: _CAM_CTRL_FOCUS,
}

_VIDEO_PROC_AMP_MAP: dict[UVCControlName, int] = {
    UVCControlName.BRIGHTNESS: _PROC_AMP_BRIGHTNESS,
    UVCControlName.CONTRAST: _PROC_AMP_CONTRAST,
    UVCControlName.SATURATION: _PROC_AMP_SATURATION,
    UVCControlName.SHARPNESS: _PROC_AMP_SHARPNESS,
    UVCControlName.WHITE_BALANCE: _PROC_AMP_WHITE_BALANCE,
    UVCControlName.BACKLIGHT_COMPENSATION: _PROC_AMP_BACKLIGHT_COMP,
    UVCControlName.GAIN: _PROC_AMP_GAIN,
}


class DirectShowPropertyInterface(Protocol):
    """Protocol matching IAMCameraControl / IAMVideoProcAmp COM calls."""

    def GetRange(
        self,
        prop: int,
    ) -> tuple[int, int, int, int, int]:
        """Return (min_val, max_val, step, default, caps_flags)."""

    def Get(self, prop: int) -> tuple[int, int]:
        """Return (value, flags)."""

    def Set(self, prop: int, value: int, flags: int) -> None:
        """Set property value and flags."""


@dataclass(slots=True)
class DirectShowDeviceBinding:
    """Resolved DirectShow device metadata and COM property interfaces."""

    info: UVCDeviceInfo
    camera_control: DirectShowPropertyInterface | None
    video_proc_amp: DirectShowPropertyInterface | None
    release_fn: Callable[[], None] | None = None


def _build_com_interfaces() -> tuple[Any, ...]:
    """Define DirectShow COM interfaces lazily on Windows via comtypes."""
    from ctypes import HRESULT, POINTER, Structure, byref, c_long, c_void_p
    from ctypes.wintypes import DWORD, ULONG

    import comtypes
    import comtypes.client
    from comtypes import COMMETHOD, GUID, IUnknown
    from comtypes.automation import VARIANT

    clsid_system_device_enum = GUID("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")
    clsid_video_input_category = GUID("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")

    class IPropertyBag(IUnknown):
        _iid_ = GUID("{55272A00-42CB-11CE-8135-00AA004BB851}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "Read",
                (["in"], ctypes.c_wchar_p, "pszPropName"),
                (["in", "out"], POINTER(VARIANT), "pVar"),
                (["in"], c_void_p, "pErrorLog"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "Write",
                (["in"], ctypes.c_wchar_p, "pszPropName"),
                (["in"], POINTER(VARIANT), "pVar"),
            ),
        ]

    class IMoniker(IUnknown):
        _iid_ = GUID("{0000000f-0000-0000-C000-000000000046}")
        _methods_ = [
            # IPersist + IPersistStream methods (unused slots padded cleanly)
            COMMETHOD([], HRESULT, "GetClassID", (["out"], POINTER(GUID), "pClassID")),
            COMMETHOD([], HRESULT, "IsDirty"),
            COMMETHOD([], HRESULT, "Load", (["in"], c_void_p, "pStm")),
            COMMETHOD(
                [],
                HRESULT,
                "Save",
                (["in"], c_void_p, "pStm"),
                (["in"], c_long, "fClearDirty"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "GetSizeMax",
                (["out"], POINTER(ctypes.c_ulonglong), "pcbSize"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "BindToObject",
                (["in"], c_void_p, "pbc"),
                (["in"], c_void_p, "pmkToLeft"),
                (["in"], POINTER(GUID), "riidResult"),
                (["out"], POINTER(POINTER(IUnknown)), "ppvResult"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "BindToStorage",
                (["in"], c_void_p, "pbc"),
                (["in"], c_void_p, "pmkToLeft"),
                (["in"], POINTER(GUID), "riid"),
                (["out"], POINTER(POINTER(IUnknown)), "ppvObj"),
            ),
        ]

    class IEnumMoniker(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "Next",
                (["in"], ULONG, "celt"),
                (["out"], POINTER(POINTER(IMoniker)), "rgelt"),
                (["out"], POINTER(ULONG), "pceltFetched"),
            ),
            COMMETHOD([], HRESULT, "Skip", (["in"], ULONG, "celt")),
            COMMETHOD([], HRESULT, "Reset"),
            COMMETHOD([], HRESULT, "Clone", (["out"], POINTER(POINTER(IUnknown)), "ppenum")),
        ]

    class ICreateDevEnum(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "CreateClassEnumerator",
                (["in"], POINTER(GUID), "clsidDeviceClass"),
                (["out"], POINTER(POINTER(IEnumMoniker)), "ppEnumMoniker"),
                (["in"], DWORD, "dwFlags"),
            ),
        ]

    class IBaseFilter(IUnknown):
        _iid_ = GUID("{56a86895-0ad4-11ce-b03a-0020af0ba770}")

    class IAMCameraControl(IUnknown):
        _iid_ = GUID("{C6E13370-30AC-11d0-A18C-00A0C9118956}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "GetRange",
                (["in"], c_long, "Property"),
                (["out"], POINTER(c_long), "pMin"),
                (["out"], POINTER(c_long), "pMax"),
                (["out"], POINTER(c_long), "pSteppingDelta"),
                (["out"], POINTER(c_long), "pDefault"),
                (["out"], POINTER(c_long), "pCapsFlags"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "Set",
                (["in"], c_long, "Property"),
                (["in"], c_long, "lValue"),
                (["in"], c_long, "Flags"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "Get",
                (["in"], c_long, "Property"),
                (["out"], POINTER(c_long), "lValue"),
                (["out"], POINTER(c_long), "Flags"),
            ),
        ]

    class IAMVideoProcAmp(IUnknown):
        _iid_ = GUID("{C6E13360-30AC-11d0-A18C-00A0C9118956}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "GetRange",
                (["in"], c_long, "Property"),
                (["out"], POINTER(c_long), "pMin"),
                (["out"], POINTER(c_long), "pMax"),
                (["out"], POINTER(c_long), "pSteppingDelta"),
                (["out"], POINTER(c_long), "pDefault"),
                (["out"], POINTER(c_long), "pCapsFlags"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "Set",
                (["in"], c_long, "Property"),
                (["in"], c_long, "lValue"),
                (["in"], c_long, "Flags"),
            ),
            COMMETHOD(
                [],
                HRESULT,
                "Get",
                (["in"], c_long, "Property"),
                (["out"], POINTER(c_long), "lValue"),
                (["out"], POINTER(c_long), "Flags"),
            ),
        ]

    _ = Structure  # keep reference clean if needed
    return (
        comtypes,
        comtypes.client,
        byref,
        VARIANT,
        clsid_system_device_enum,
        clsid_video_input_category,
        ICreateDevEnum,
        IEnumMoniker,
        IMoniker,
        IPropertyBag,
        IBaseFilter,
        IAMCameraControl,
        IAMVideoProcAmp,
    )


def _read_prop_bag_str(bag: Any, prop_name: str, variant_cls: Any) -> str | None:
    try:
        val = bag.Read(prop_name, variant_cls(), None)
        return str(val) if val is not None else None
    except Exception:
        return None


def list_dshow_devices() -> list[UVCDeviceInfo]:
    """Enumerate Windows DirectShow video input devices via COM."""
    if sys.platform != "win32":
        return []
    (
        comtypes,
        comtypes_client,
        byref,
        variant_cls,
        clsid_dev_enum,
        clsid_video_cat,
        i_create_dev_enum,
        _,
        _,
        i_property_bag,
        _,
        _,
        _,
    ) = _build_com_interfaces()

    comtypes.CoInitialize()
    devices: list[UVCDeviceInfo] = []
    try:
        dev_enum = comtypes_client.CreateObject(clsid_dev_enum, interface=i_create_dev_enum)
        enum_moniker = dev_enum.CreateClassEnumerator(byref(clsid_video_cat), 0)
        if not enum_moniker:
            return []
        while True:
            moniker, fetched = enum_moniker.Next(1)
            if not fetched or not moniker:
                break
            storage = moniker.BindToStorage(None, None, byref(i_property_bag._iid_))
            bag = storage.QueryInterface(i_property_bag)
            name = _read_prop_bag_str(bag, "FriendlyName", variant_cls) or "Unknown"
            dev_path = _read_prop_bag_str(bag, "DevicePath", variant_cls)
            devices.append(
                UVCDeviceInfo(
                    device_id=dev_path or name,
                    name=name,
                    backend="dshow",
                    alternative_name=dev_path,
                )
            )
    finally:
        comtypes.CoUninitialize()
    return devices


def _bind_dshow_device(target: str | UVCDeviceInfo | None) -> DirectShowDeviceBinding:
    if sys.platform != "win32":
        raise UVCControlError("DirectShow backend is only supported on Windows")
    (
        comtypes,
        comtypes_client,
        byref,
        variant_cls,
        clsid_dev_enum,
        clsid_video_cat,
        i_create_dev_enum,
        _,
        _,
        i_property_bag,
        i_base_filter,
        i_cam_ctrl,
        i_proc_amp,
    ) = _build_com_interfaces()

    comtypes.CoInitialize()
    try:
        dev_enum = comtypes_client.CreateObject(clsid_dev_enum, interface=i_create_dev_enum)
        enum_moniker = dev_enum.CreateClassEnumerator(byref(clsid_video_cat), 0)
        if not enum_moniker:
            raise DeviceNotFoundError("No DirectShow video capture devices found")

        needle = (
            target.name
            if isinstance(target, UVCDeviceInfo)
            else target
        )
        needle_alt = target.alternative_name if isinstance(target, UVCDeviceInfo) else None

        matched_moniker: Any = None
        matched_info: UVCDeviceInfo | None = None
        while True:
            moniker, fetched = enum_moniker.Next(1)
            if not fetched or not moniker:
                break
            storage = moniker.BindToStorage(None, None, byref(i_property_bag._iid_))
            bag = storage.QueryInterface(i_property_bag)
            name = _read_prop_bag_str(bag, "FriendlyName", variant_cls) or "Unknown"
            dev_path = _read_prop_bag_str(bag, "DevicePath", variant_cls)
            info = UVCDeviceInfo(
                device_id=dev_path or name,
                name=name,
                backend="dshow",
                alternative_name=dev_path,
            )
            if (
                needle is None
                or needle in (name, dev_path)
                or (needle_alt and needle_alt == dev_path)
                or needle.lower() in name.lower()
            ):
                matched_moniker = moniker
                matched_info = info
                break

        if matched_moniker is None or matched_info is None:
            raise DeviceNotFoundError(f"DirectShow camera not found: {target!r}")

        try:
            base_unk = matched_moniker.BindToObject(None, None, byref(i_base_filter._iid_))
        except Exception as exc:
            raise UVCControlError(
                f"Failed binding DirectShow filter for {matched_info.name!r}: {exc}"
            ) from exc
        cam_ctrl: DirectShowPropertyInterface | None = None
        proc_amp: DirectShowPropertyInterface | None = None
        try:
            cam_ctrl = base_unk.QueryInterface(i_cam_ctrl)
        except Exception:
            cam_ctrl = None
        try:
            proc_amp = base_unk.QueryInterface(i_proc_amp)
        except Exception:
            proc_amp = None

        return DirectShowDeviceBinding(
            info=matched_info,
            camera_control=cam_ctrl,
            video_proc_amp=proc_amp,
            release_fn=comtypes.CoUninitialize,
        )
    except Exception:
        comtypes.CoUninitialize()
        raise


class DirectShowUVCController(UVCController):
    """Windows DirectShow UVCController using IAMCameraControl & IAMVideoProcAmp."""

    def __init__(
        self,
        device: str | UVCDeviceInfo | None = None,
        *,
        default_settle_ms: int = 350,
        binder: Callable[[str | UVCDeviceInfo | None], DirectShowDeviceBinding] | None = None,
    ) -> None:
        super().__init__(default_settle_ms=default_settle_ms)
        self._target = device
        self._binder = binder or _bind_dshow_device
        self._binding: DirectShowDeviceBinding | None = None

    @property
    def device_info(self) -> UVCDeviceInfo:
        if self._binding is not None:
            return self._binding.info
        if isinstance(self._target, UVCDeviceInfo):
            return self._target
        name = self._target or "DirectShow Camera"
        return UVCDeviceInfo(device_id=name, name=name, backend="dshow")

    def open(self) -> None:
        self._binding = self._binder(self._target)

    def close(self) -> None:
        if self._binding is not None:
            release = self._binding.release_fn
            self._binding = None
            if release is not None:
                release()

    def _require_binding(self) -> DirectShowDeviceBinding:
        if self._binding is None:
            raise UVCControlError("DirectShowUVCController must be opened before use")
        return self._binding

    def _resolve_iface_and_prop(
        self,
        control: UVCControlName,
    ) -> tuple[DirectShowPropertyInterface, int]:
        binding = self._require_binding()
        if control in _CAMERA_CONTROL_MAP:
            if binding.camera_control is None:
                raise UVCControlError(f"IAMCameraControl unavailable for {control.value}")
            return binding.camera_control, _CAMERA_CONTROL_MAP[control]
        if control in _VIDEO_PROC_AMP_MAP:
            if binding.video_proc_amp is None:
                raise UVCControlError(f"IAMVideoProcAmp unavailable for {control.value}")
            return binding.video_proc_amp, _VIDEO_PROC_AMP_MAP[control]
        raise UVCControlError(f"Control {control.value!r} not mapped on DirectShow")

    def get_specs(self) -> dict[UVCControlName, UVCControlSpec]:
        binding = self._require_binding()
        specs: dict[UVCControlName, UVCControlSpec] = {}
        candidates: list[tuple[UVCControlName, DirectShowPropertyInterface | None, int]] = [
            (name, binding.camera_control, prop) for name, prop in _CAMERA_CONTROL_MAP.items()
        ] + [
            (name, binding.video_proc_amp, prop) for name, prop in _VIDEO_PROC_AMP_MAP.items()
        ]
        for name, iface, prop in candidates:
            if iface is None:
                continue
            try:
                lo, hi, step, default, caps = iface.GetRange(prop)
            except Exception:
                continue
            safe_step = max(1, int(step))
            safe_lo = int(lo)
            safe_hi = int(hi)
            safe_default = max(safe_lo, min(safe_hi, int(default)))
            specs[name] = UVCControlSpec(
                name=name,
                min_value=safe_lo,
                max_value=safe_hi,
                step=safe_step,
                default=safe_default,
                supports_auto=bool(caps & DSHOW_FLAGS_AUTO),
            )
        return specs

    def get_control(self, control: UVCControlName) -> UVCControlState:
        iface, prop = self._resolve_iface_and_prop(control)
        try:
            val, flags = iface.Get(prop)
        except Exception as exc:
            raise UVCControlError(f"Failed reading {control.value}: {exc}") from exc
        return UVCControlState(value=int(val), is_auto=bool(flags & DSHOW_FLAGS_AUTO))

    def set_control(
        self,
        control: UVCControlName,
        value: int,
        *,
        is_auto: bool = False,
        settle_ms: int | None = None,
    ) -> UVCControlState:
        specs = self.get_specs()
        if control not in specs:
            raise UVCControlError(f"Control {control.value!r} not supported by device")
        spec = specs[control]
        snapped = spec.clamp_and_snap(value)
        iface, prop = self._resolve_iface_and_prop(control)

        use_auto = bool(is_auto and spec.supports_auto)
        flags = DSHOW_FLAGS_AUTO if use_auto else DSHOW_FLAGS_MANUAL
        try:
            iface.Set(prop, snapped, flags)
        except Exception as exc:
            raise UVCControlError(f"Failed setting {control.value}={snapped}: {exc}") from exc

        wait_ms = self._default_settle_ms if settle_ms is None else max(0, settle_ms)
        if wait_ms > 0:
            time.sleep(wait_ms / 1000.0)
        return UVCControlState(value=snapped, is_auto=use_auto)
