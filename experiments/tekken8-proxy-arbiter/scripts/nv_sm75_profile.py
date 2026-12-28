#!/usr/bin/env python3
"""
SM75 NVIDIA Driver (NVAPI DRS) Profile Manager
Reversible native driver tuning for Tekken 8 (Polaris-Win64-Shipping.exe) and other games.

Uses nvapi64.dll directly via ctypes (no external dependencies):
- Global: Shader Cache enabled + Shader Disk Cache Max Size (Unlimited / 10 GB)
- Per-App: Power Management (Prefer Maximum Performance), Threaded Optimization,
           Maximum Pre-rendered Frames = 1, and native Driver-Level DLSS-SR Override
           (Preset E/F/J/K/Latest + optional custom scaling ratio 33..100%).
- Optional: Toggle official NVIDIA DLSS HUD indicator (ShowDlssIndicator) in registry.
"""

import argparse
import ctypes
import json
import sys
import winreg
from pathlib import Path

DEFAULT_EXE = "Polaris-Win64-Shipping.exe"
DEFAULT_BACKUP = Path(__file__).resolve().parent.parent / "results" / "nv_drs_backup.json"

# Verified NVAPI QueryInterface function IDs (Windows x64 nvapi64.dll)
FN_INITIALIZE = 0x0150E828
FN_UNLOAD = 0xD22BDD7E
FN_DRS_CREATE_SESSION = 0x0694D52E
FN_DRS_DESTROY_SESSION = 0xDAD9CFF8
FN_DRS_LOAD_SETTINGS = 0x375DBD6B
FN_DRS_SAVE_SETTINGS = 0xFCBC7E14
FN_DRS_GET_BASE_GLOBAL_PROFILE = 0xDA8466A0
FN_DRS_FIND_APP_BY_NAME = 0xEEE566B2
FN_DRS_CREATE_PROFILE = 0xCC176068
FN_DRS_CREATE_APPLICATION = 0x4347A9DE
FN_DRS_GET_SETTING = 0x73BF8338
FN_DRS_SET_SETTING = 0x577DD202
FN_DRS_DELETE_PROFILE_SETTING = 0xE4A26362
FN_DRS_ENUM_SETTINGS = 0xAE3039DA
FN_DRS_GET_SETTING_NAME_FROM_ID = 0xD61CBE6E

# Verified DRS setting IDs on driver 621.47 (Turing SM75)
SID_SHADER_CACHE = 0x00198FFF
SID_SHADER_CACHE_MAX_SIZE = 0x00AC8497
SID_POWER_MANAGEMENT = 0x1057EB71
SID_THREADED_OPT = 0x20C1221E
SID_MAX_PRERENDERED_FRAMES = 0x007BA09E
SID_DLSS_SR_OVERRIDE = 0x10E41E01
SID_DLSS_SR_PRESET = 0x10E41DF3
SID_DLSS_SR_SCALE = 0x10E41DF5

NVDRS_DWORD_TYPE = 0
NVAPI_OK = 0
NVAPI_SETTING_NOT_FOUND = -160
NVAPI_EXECUTABLE_NOT_FOUND = -163

DLSS_PRESETS = {
    "default": 0x0,
    "a": 0x1,
    "b": 0x2,
    "c": 0x3,
    "d": 0x4,
    "e": 0x5,
    "f": 0x6,
    "j": 0xA,
    "k": 0xB,
    "latest": 0xFFFFFF,
}

SHADER_CACHE_SIZES = {
    "driver": 0x4000,       # Driver default
    "10gb": 10240,          # 10 GiB (in MiB)
    "100gb": 102400,        # 100 GiB (in MiB)
    "unlimited": 0xFFFFFFFF,
}

MANAGED_GLOBAL_IDS = [SID_SHADER_CACHE, SID_SHADER_CACHE_MAX_SIZE]
MANAGED_APP_IDS = [
    SID_POWER_MANAGEMENT,
    SID_THREADED_OPT,
    SID_MAX_PRERENDERED_FRAMES,
    SID_DLSS_SR_OVERRIDE,
    SID_DLSS_SR_PRESET,
    SID_DLSS_SR_SCALE,
]


class NVDRS_APPLICATION_V3(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("isPredefined", ctypes.c_uint32),
        ("appName", ctypes.c_uint16 * 2048),
        ("userFriendlyName", ctypes.c_uint16 * 2048),
        ("launcher", ctypes.c_uint16 * 2048),
        ("fileInFolder", ctypes.c_uint16 * 2048),
        ("flags", ctypes.c_uint32),
    ]


class NVDRS_PROFILE_V1(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("profileName", ctypes.c_uint16 * 2048),
        ("gpuSupport", ctypes.c_uint32),
        ("isPredefined", ctypes.c_uint32),
        ("numOfApps", ctypes.c_uint32),
        ("numOfSettings", ctypes.c_uint32),
    ]


class NVDRS_SETTING_V1(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("settingName", ctypes.c_uint16 * 2048),
        ("settingId", ctypes.c_uint32),
        ("settingType", ctypes.c_uint32),
        ("settingLocation", ctypes.c_uint32),
        ("isCurrentPredefined", ctypes.c_uint32),
        ("isPredefinedValid", ctypes.c_uint32),
        ("predefinedUnion", ctypes.c_ubyte * 4100),
        ("currentUnion", ctypes.c_ubyte * 4100),
    ]


def _set_utf16(arr, text: str):
    ctypes.memset(arr, 0, ctypes.sizeof(arr))
    for idx, ch in enumerate(text[:2047]):
        arr[idx] = ord(ch)


class NvApiDrs:
    def __init__(self):
        self.dll = ctypes.WinDLL("nvapi64.dll")
        self._qi = self.dll.nvapi_QueryInterface
        self._qi.argtypes = [ctypes.c_uint32]
        self._qi.restype = ctypes.c_void_p

        self._init = self._fn(FN_INITIALIZE, ctypes.c_int, [])
        self._unload = self._fn(FN_UNLOAD, ctypes.c_int, [])
        self._create_session = self._fn(FN_DRS_CREATE_SESSION, ctypes.c_int, [ctypes.POINTER(ctypes.c_void_p)])
        self._destroy_session = self._fn(FN_DRS_DESTROY_SESSION, ctypes.c_int, [ctypes.c_void_p])
        self._load_settings = self._fn(FN_DRS_LOAD_SETTINGS, ctypes.c_int, [ctypes.c_void_p])
        self._save_settings = self._fn(FN_DRS_SAVE_SETTINGS, ctypes.c_int, [ctypes.c_void_p])
        self._get_base_global = self._fn(
            FN_DRS_GET_BASE_GLOBAL_PROFILE, ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        )
        self._find_app = self._fn(
            FN_DRS_FIND_APP_BY_NAME,
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
        )
        self._create_profile = self._fn(
            FN_DRS_CREATE_PROFILE,
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
        )
        self._create_app = self._fn(
            FN_DRS_CREATE_APPLICATION, ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        )
        self._get_setting = self._fn(
            FN_DRS_GET_SETTING,
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(NVDRS_SETTING_V1)],
        )
        self._set_setting = self._fn(
            FN_DRS_SET_SETTING,
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(NVDRS_SETTING_V1)],
        )
        self._del_setting = self._fn(
            FN_DRS_DELETE_PROFILE_SETTING, ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        )
        self._enum_settings = self._fn(
            FN_DRS_ENUM_SETTINGS,
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p],
        )
        self._get_name = self._fn(
            FN_DRS_GET_SETTING_NAME_FROM_ID,
            ctypes.c_int,
            [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16 * 2048)],
        )
        self.sess = ctypes.c_void_p()

    def _fn(self, fid, restype, argtypes):
        addr = self._qi(fid)
        if not addr:
            raise RuntimeError(f"NVAPI function {hex(fid)} unavailable")
        return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

    def __enter__(self):
        rc = self._init()
        if rc != NVAPI_OK:
            raise RuntimeError(f"NvAPI_Initialize failed: {rc}")
        rc = self._create_session(ctypes.byref(self.sess))
        if rc != NVAPI_OK:
            self._unload()
            raise RuntimeError(f"NvAPI_DRS_CreateSession failed: {rc}")
        rc = self._load_settings(self.sess)
        if rc != NVAPI_OK:
            self._destroy_session(self.sess)
            self._unload()
            raise RuntimeError(f"NvAPI_DRS_LoadSettings failed: {rc}")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.sess:
            self._destroy_session(self.sess)
            self.sess = ctypes.c_void_p()
        self._unload()

    def save(self):
        rc = self._save_settings(self.sess)
        if rc != NVAPI_OK:
            raise RuntimeError(f"NvAPI_DRS_SaveSettings failed: {rc}")

    def get_global_profile(self):
        hp = ctypes.c_void_p()
        rc = self._get_base_global(self.sess, ctypes.byref(hp))
        if rc != NVAPI_OK:
            raise RuntimeError(f"NvAPI_DRS_GetBaseGlobalProfile failed: {rc}")
        return hp

    def find_or_create_app_profile(self, exe_name: str, create: bool = False):
        app = NVDRS_APPLICATION_V3()
        app.version = ctypes.sizeof(NVDRS_APPLICATION_V3) | (3 << 16)
        hp = ctypes.c_void_p()
        rc = self._find_app(self.sess, exe_name, ctypes.byref(hp), ctypes.byref(app))
        if rc == NVAPI_OK:
            return hp, ctypes.wstring_at(app.appName)
        if not create or rc != NVAPI_EXECUTABLE_NOT_FOUND:
            raise RuntimeError(f"FindApplicationByName({exe_name}) failed: {rc}")

        prof = NVDRS_PROFILE_V1()
        prof.version = ctypes.sizeof(NVDRS_PROFILE_V1) | (1 << 16)
        _set_utf16(prof.profileName, f"SM75_{Path(exe_name).stem}")
        rc = self._create_profile(self.sess, ctypes.byref(prof), ctypes.byref(hp))
        if rc != NVAPI_OK:
            raise RuntimeError(f"NvAPI_DRS_CreateProfile failed: {rc}")

        new_app = NVDRS_APPLICATION_V3()
        new_app.version = ctypes.sizeof(NVDRS_APPLICATION_V3) | (3 << 16)
        _set_utf16(new_app.appName, exe_name)
        _set_utf16(new_app.userFriendlyName, Path(exe_name).stem)
        rc = self._create_app(self.sess, hp, ctypes.byref(new_app))
        if rc != NVAPI_OK:
            raise RuntimeError(f"NvAPI_DRS_CreateApplication failed: {rc}")
        return hp, exe_name

    def setting_name(self, sid: int) -> str:
        buf = (ctypes.c_uint16 * 2048)()
        if self._get_name(sid, ctypes.byref(buf)) == NVAPI_OK:
            return ctypes.wstring_at(buf)
        return hex(sid)

    def get_dword(self, hprof, sid: int):
        st = NVDRS_SETTING_V1()
        st.version = ctypes.sizeof(NVDRS_SETTING_V1) | (1 << 16)
        rc = self._get_setting(self.sess, hprof, sid, ctypes.byref(st))
        if rc == NVAPI_SETTING_NOT_FOUND:
            return None
        if rc != NVAPI_OK:
            raise RuntimeError(f"GetSetting({hex(sid)}) failed: {rc}")
        val = int.from_bytes(bytes(st.currentUnion[:4]), "little")
        return {"value": val, "is_predefined": bool(st.isCurrentPredefined)}

    def set_dword(self, hprof, sid: int, value: int):
        st = NVDRS_SETTING_V1()
        st.version = ctypes.sizeof(NVDRS_SETTING_V1) | (1 << 16)
        st.settingId = sid
        st.settingType = NVDRS_DWORD_TYPE
        raw = int(value).to_bytes(4, "little", signed=False)
        for i in range(4):
            st.currentUnion[i] = raw[i]
        rc = self._set_setting(self.sess, hprof, ctypes.byref(st))
        if rc != NVAPI_OK:
            raise RuntimeError(f"SetSetting({hex(sid)}={hex(value)}) failed: {rc}")

    def delete_setting(self, hprof, sid: int):
        rc = self._del_setting(self.sess, hprof, sid)
        if rc not in (NVAPI_OK, NVAPI_SETTING_NOT_FOUND):
            raise RuntimeError(f"DeleteProfileSetting({hex(sid)}) failed: {rc}")

    def enum_profile(self, hprof):
        cnt = ctypes.c_uint32(128)
        arr = (NVDRS_SETTING_V1 * 128)()
        ver = ctypes.sizeof(NVDRS_SETTING_V1) | (1 << 16)
        for i in range(128):
            arr[i].version = ver
        rc = self._enum_settings(self.sess, hprof, 0, ctypes.byref(cnt), arr)
        if rc != NVAPI_OK:
            return []
        out = []
        for i in range(cnt.value):
            s = arr[i]
            val = int.from_bytes(bytes(s.currentUnion[:4]), "little")
            out.append({
                "id": s.settingId,
                "name": ctypes.wstring_at(s.settingName) or self.setting_name(s.settingId),
                "value": val,
                "is_predefined": bool(s.isCurrentPredefined),
            })
        return out


def read_dlss_hud() -> int:
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\NVIDIA Corporation\Global\NGXCore") as k:
            val, _ = winreg.QueryValueEx(k, "ShowDlssIndicator")
            return int(val)
    except OSError:
        return 0


def set_dlss_hud(enabled: bool):
    val = 1024 if enabled else 0
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\NVIDIA Corporation\Global\NGXCore",
            0,
            winreg.KEY_SET_VALUE,
        ) as k:
            winreg.SetValueEx(k, "ShowDlssIndicator", 0, winreg.REG_DWORD, val)
        print(f"[+] ShowDlssIndicator set to {val} ({'ON' if enabled else 'OFF'})")
    except PermissionError:
        print(
            "[!] Writing HKLM\\SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore\\ShowDlssIndicator requires Administrator.\n"
            f"    Run in an elevated PowerShell:\n"
            f"    reg add \"HKLM\\SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore\" /v ShowDlssIndicator /t REG_DWORD /d {val} /f"
        )
        sys.exit(1)


def capture_backup(drs: NvApiDrs, exe_name: str, out_path: Path):
    hglob = drs.get_global_profile()
    happ, resolved = drs.find_or_create_app_profile(exe_name, create=False)
    data = {
        "exe": resolved,
        "global": {hex(sid): drs.get_dword(hglob, sid) for sid in MANAGED_GLOBAL_IDS},
        "app": {hex(sid): drs.get_dword(happ, sid) for sid in MANAGED_APP_IDS},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[+] Backup saved to {out_path}")


def cmd_inspect(args):
    with NvApiDrs() as drs:
        hglob = drs.get_global_profile()
        print("=== NVIDIA Global Profile ===")
        for item in drs.enum_profile(hglob):
            print(f"  {hex(item['id']):10s} | {item['name']}: {hex(item['value'])} ({item['value']})")

        happ, resolved = drs.find_or_create_app_profile(args.exe, create=False)
        print(f"\n=== App Profile: {resolved} ===")
        for item in drs.enum_profile(happ):
            tag = "predef" if item["is_predefined"] else "custom"
            print(f"  {hex(item['id']):10s} | [{tag:6s}] {item['name']}: {hex(item['value'])} ({item['value']})")

    hud = read_dlss_hud()
    print(f"\n=== NGXCore DLSS HUD ===\n  ShowDlssIndicator = {hud} ({'ON' if hud == 1024 else 'OFF'})")


def cmd_backup(args):
    with NvApiDrs() as drs:
        capture_backup(drs, args.exe, Path(args.out))


def cmd_apply(args):
    backup_path = Path(args.backup)
    with NvApiDrs() as drs:
        if not backup_path.exists():
            capture_backup(drs, args.exe, backup_path)

        hglob = drs.get_global_profile()
        happ, resolved = drs.find_or_create_app_profile(args.exe, create=True)

        # Global shader cache tuning
        sc_size = SHADER_CACHE_SIZES[args.shader_cache.lower()]
        drs.set_dword(hglob, SID_SHADER_CACHE, 1)
        drs.set_dword(hglob, SID_SHADER_CACHE_MAX_SIZE, sc_size)

        # Per-app SM75 profile
        drs.set_dword(happ, SID_POWER_MANAGEMENT, 0x1 if args.power == "max" else 0x5)
        drs.set_dword(happ, SID_THREADED_OPT, 0x1)
        if args.low_latency == "on":
            drs.set_dword(happ, SID_MAX_PRERENDERED_FRAMES, 0x1)
        else:
            drs.delete_setting(happ, SID_MAX_PRERENDERED_FRAMES)

        preset_val = DLSS_PRESETS[args.preset.lower()]
        if preset_val != 0:
            drs.set_dword(happ, SID_DLSS_SR_OVERRIDE, 0x1)
            drs.set_dword(happ, SID_DLSS_SR_PRESET, preset_val)
        else:
            drs.delete_setting(happ, SID_DLSS_SR_OVERRIDE)
            drs.delete_setting(happ, SID_DLSS_SR_PRESET)

        if args.dlss_scale > 0:
            if not (33 <= args.dlss_scale <= 100):
                raise ValueError("--dlss-scale must be 0 (app default) or 33..100")
            drs.set_dword(happ, SID_DLSS_SR_OVERRIDE, 0x1)
            drs.set_dword(happ, SID_DLSS_SR_SCALE, args.dlss_scale)
        else:
            drs.delete_setting(happ, SID_DLSS_SR_SCALE)

        drs.save()
        print(f"[+] Applied SM75 NVAPI profile for {resolved}:")
        print(f"    Global Shader Cache       : ON, Max Size = {args.shader_cache} ({hex(sc_size)})")
        print(f"    Power Management Mode     : {'Prefer Maximum Performance (0x1)' if args.power == 'max' else 'Normal (0x5)'}")
        print(f"    Threaded Optimization     : ON (0x1)")
        print(f"    Max Pre-rendered Frames   : {'1 (Low Latency)' if args.low_latency == 'on' else 'Driver Default'}")
        print(f"    Driver DLSS-SR Override   : {'ON, Preset ' + args.preset.upper() + ' (' + hex(preset_val) + ')' if preset_val else 'OFF'}")
        if args.dlss_scale > 0:
            print(f"    Driver DLSS-SR Scale      : {args.dlss_scale}%")


def cmd_restore(args):
    backup_path = Path(args.backup)
    if not backup_path.exists():
        print(f"[!] Backup file not found: {backup_path}")
        sys.exit(1)
    data = json.loads(backup_path.read_text(encoding="utf-8"))
    with NvApiDrs() as drs:
        hglob = drs.get_global_profile()
        happ, resolved = drs.find_or_create_app_profile(data["exe"], create=False)

        for sid_hex, prev in data["global"].items():
            sid = int(sid_hex, 16)
            if prev is None:
                drs.delete_setting(hglob, sid)
            else:
                drs.set_dword(hglob, sid, prev["value"])

        for sid_hex, prev in data["app"].items():
            sid = int(sid_hex, 16)
            if prev is None:
                drs.delete_setting(happ, sid)
            else:
                drs.set_dword(happ, sid, prev["value"])

        drs.save()
        print(f"[+] Restored Global + {resolved} DRS settings from {backup_path}")


def main():
    p = argparse.ArgumentParser(description="SM75 NVIDIA Driver (NVAPI DRS) Profile Manager")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect current Global and App DRS settings")
    p_ins.add_argument("--exe", default=DEFAULT_EXE)
    p_ins.set_defaults(func=cmd_inspect)

    p_bak = sub.add_parser("backup", help="Save current managed DRS settings to JSON")
    p_bak.add_argument("--exe", default=DEFAULT_EXE)
    p_bak.add_argument("--out", default=str(DEFAULT_BACKUP))
    p_bak.set_defaults(func=cmd_backup)

    p_app = sub.add_parser("apply", help="Apply SM75 Global + App DRS profile (auto-backs up first)")
    p_app.add_argument("--exe", default=DEFAULT_EXE)
    p_app.add_argument("--backup", default=str(DEFAULT_BACKUP))
    p_app.add_argument("--shader-cache", choices=list(SHADER_CACHE_SIZES.keys()), default="unlimited")
    p_app.add_argument("--preset", choices=list(DLSS_PRESETS.keys()), default="e")
    p_app.add_argument("--dlss-scale", type=int, default=0, help="0=app controlled, or 33..100%%")
    p_app.add_argument("--power", choices=["max", "normal"], default="max")
    p_app.add_argument("--low-latency", choices=["on", "off"], default="on")
    p_app.set_defaults(func=cmd_apply)

    p_res = sub.add_parser("restore", help="Restore Global + App DRS settings from JSON backup")
    p_res.add_argument("--backup", default=str(DEFAULT_BACKUP))
    p_res.set_defaults(func=cmd_restore)

    p_hud = sub.add_parser("dlss-hud", help="Toggle official NVIDIA ShowDlssIndicator overlay")
    g = p_hud.add_mutually_exclusive_group(required=True)
    g.add_argument("--on", action="store_true")
    g.add_argument("--off", action="store_true")
    p_hud.set_defaults(func=lambda a: set_dlss_hud(a.on))

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
