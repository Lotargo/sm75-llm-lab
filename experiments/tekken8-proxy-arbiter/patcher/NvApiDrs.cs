using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace Sm75Tekken8Patcher
{
    public sealed class NvApiDrs : IDisposable
    {
        public const string DefaultExeName = "Polaris-Win64-Shipping.exe";

        // Verified NVAPI QueryInterface function IDs (Windows x64 nvapi64.dll)
        private const uint FN_INITIALIZE = 0x0150E828;
        private const uint FN_UNLOAD = 0xD22BDD7E;
        private const uint FN_DRS_CREATE_SESSION = 0x0694D52E;
        private const uint FN_DRS_DESTROY_SESSION = 0xDAD9CFF8;
        private const uint FN_DRS_LOAD_SETTINGS = 0x375DBD6B;
        private const uint FN_DRS_SAVE_SETTINGS = 0xFCBC7E14;
        private const uint FN_DRS_GET_BASE_GLOBAL_PROFILE = 0xDA8466A0;
        private const uint FN_DRS_FIND_APP_BY_NAME = 0xEEE566B2;
        private const uint FN_DRS_CREATE_PROFILE = 0xCC176068;
        private const uint FN_DRS_CREATE_APPLICATION = 0x4347A9DE;
        private const uint FN_DRS_GET_SETTING = 0x73BF8338;
        private const uint FN_DRS_SET_SETTING = 0x577DD202;
        private const uint FN_DRS_DELETE_PROFILE_SETTING = 0xE4A26362;

        // Verified DRS Setting IDs
        public const uint SID_SHADER_CACHE = 0x00198FFF;
        public const uint SID_SHADER_CACHE_MAX_SIZE = 0x00AC8497;
        public const uint SID_POWER_MANAGEMENT = 0x1057EB71;
        public const uint SID_THREADED_OPT = 0x20C1221E;
        public const uint SID_MAX_PRERENDERED_FRAMES = 0x007BA09E;
        public const uint SID_DLSS_SR_OVERRIDE = 0x10E41E01;
        public const uint SID_DLSS_SR_PRESET = 0x10E41DF3;
        public const uint SID_DLSS_SR_SCALE = 0x10E41DF5;

        public static readonly uint[] ManagedGlobalIds = new uint[]
        {
            SID_SHADER_CACHE,
            SID_SHADER_CACHE_MAX_SIZE
        };

        public static readonly uint[] ManagedAppIds = new uint[]
        {
            SID_POWER_MANAGEMENT,
            SID_THREADED_OPT,
            SID_MAX_PRERENDERED_FRAMES,
            SID_DLSS_SR_OVERRIDE,
            SID_DLSS_SR_PRESET,
            SID_DLSS_SR_SCALE
        };

        private const uint NVDRS_DWORD_TYPE = 0;
        private const int NVAPI_OK = 0;
        private const int NVAPI_SETTING_NOT_FOUND = -160;
        private const int NVAPI_EXECUTABLE_NOT_FOUND = -163;

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern IntPtr LoadLibrary(string lpFileName);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool FreeLibrary(IntPtr hModule);

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Ansi)]
        private static extern IntPtr GetProcAddress(IntPtr hModule, string procName);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate IntPtr QueryInterfaceDelegate(uint id);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int InitDelegate();

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int UnloadDelegate();

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int CreateSessionDelegate(out IntPtr hSession);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int DestroySessionDelegate(IntPtr hSession);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int LoadSettingsDelegate(IntPtr hSession);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int SaveSettingsDelegate(IntPtr hSession);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int GetGlobalProfileDelegate(IntPtr hSession, out IntPtr hProfile);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int FindAppByNameDelegate(
            IntPtr hSession,
            [MarshalAs(UnmanagedType.LPWStr)] string appName,
            out IntPtr hProfile,
            IntPtr pApplication);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int CreateProfileDelegate(IntPtr hSession, IntPtr pProfileInfo, out IntPtr hProfile);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int CreateApplicationDelegate(IntPtr hSession, IntPtr hProfile, IntPtr pApplication);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int GetSettingDelegate(IntPtr hSession, IntPtr hProfile, uint settingId, IntPtr pSetting);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int SetSettingDelegate(IntPtr hSession, IntPtr hProfile, IntPtr pSetting);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        private delegate int DeleteSettingDelegate(IntPtr hSession, IntPtr hProfile, uint settingId);

        // Exact struct sizes matching nvapi.h & nv_sm75_profile.py (x64)
        private const int SIZE_APPLICATION_V3 = 4 + 4 + (4 * 4096) + 4; // 16396
        private const int SIZE_PROFILE_V1 = 4 + 4096 + 16;              // 4116
        private const int SIZE_SETTING_V1 = 4 + 4096 + 20 + 4100 + 4100;// 12320

        private IntPtr _module;
        private IntPtr _session;
        private bool _initialized;

        private readonly QueryInterfaceDelegate _qi;
        private readonly InitDelegate _init;
        private readonly UnloadDelegate _unload;
        private readonly CreateSessionDelegate _createSession;
        private readonly DestroySessionDelegate _destroySession;
        private readonly LoadSettingsDelegate _loadSettings;
        private readonly SaveSettingsDelegate _saveSettings;
        private readonly GetGlobalProfileDelegate _getGlobalProfile;
        private readonly FindAppByNameDelegate _findApp;
        private readonly CreateProfileDelegate _createProfile;
        private readonly CreateApplicationDelegate _createApp;
        private readonly GetSettingDelegate _getSetting;
        private readonly SetSettingDelegate _setSetting;
        private readonly DeleteSettingDelegate _deleteSetting;

        public NvApiDrs()
        {
            _module = LoadLibrary("nvapi64.dll");
            if (_module == IntPtr.Zero)
                throw new InvalidOperationException("nvapi64.dll not found (NVIDIA driver required).");

            IntPtr qiPtr = GetProcAddress(_module, "nvapi_QueryInterface");
            if (qiPtr == IntPtr.Zero)
                throw new InvalidOperationException("nvapi_QueryInterface export not found.");

            _qi = (QueryInterfaceDelegate)Marshal.GetDelegateForFunctionPointer(qiPtr, typeof(QueryInterfaceDelegate));

            _init = Resolve<InitDelegate>(FN_INITIALIZE);
            _unload = Resolve<UnloadDelegate>(FN_UNLOAD);
            _createSession = Resolve<CreateSessionDelegate>(FN_DRS_CREATE_SESSION);
            _destroySession = Resolve<DestroySessionDelegate>(FN_DRS_DESTROY_SESSION);
            _loadSettings = Resolve<LoadSettingsDelegate>(FN_DRS_LOAD_SETTINGS);
            _saveSettings = Resolve<SaveSettingsDelegate>(FN_DRS_SAVE_SETTINGS);
            _getGlobalProfile = Resolve<GetGlobalProfileDelegate>(FN_DRS_GET_BASE_GLOBAL_PROFILE);
            _findApp = Resolve<FindAppByNameDelegate>(FN_DRS_FIND_APP_BY_NAME);
            _createProfile = Resolve<CreateProfileDelegate>(FN_DRS_CREATE_PROFILE);
            _createApp = Resolve<CreateApplicationDelegate>(FN_DRS_CREATE_APPLICATION);
            _getSetting = Resolve<GetSettingDelegate>(FN_DRS_GET_SETTING);
            _setSetting = Resolve<SetSettingDelegate>(FN_DRS_SET_SETTING);
            _deleteSetting = Resolve<DeleteSettingDelegate>(FN_DRS_DELETE_PROFILE_SETTING);

            int rc = _init();
            if (rc != NVAPI_OK)
                throw new InvalidOperationException("NvAPI_Initialize failed: " + rc);
            _initialized = true;

            rc = _createSession(out _session);
            if (rc != NVAPI_OK)
                throw new InvalidOperationException("NvAPI_DRS_CreateSession failed: " + rc);

            rc = _loadSettings(_session);
            if (rc != NVAPI_OK)
                throw new InvalidOperationException("NvAPI_DRS_LoadSettings failed: " + rc);
        }

        private T Resolve<T>(uint fid) where T : class
        {
            IntPtr p = _qi(fid);
            if (p == IntPtr.Zero)
                throw new InvalidOperationException(string.Format("NVAPI function 0x{0:X8} unavailable.", fid));
            return (T)(object)Marshal.GetDelegateForFunctionPointer(p, typeof(T));
        }

        private static void WriteUtf16(byte[] buf, int offset, string text, int maxChars)
        {
            if (string.IsNullOrEmpty(text)) return;
            int len = Math.Min(text.Length, maxChars - 1);
            byte[] bytes = Encoding.Unicode.GetBytes(text.Substring(0, len));
            Buffer.BlockCopy(bytes, 0, buf, offset, bytes.Length);
        }

        private static string ReadUtf16(byte[] buf, int offset, int maxChars)
        {
            int chars = 0;
            while (chars < maxChars)
            {
                int pos = offset + chars * 2;
                if (buf[pos] == 0 && buf[pos + 1] == 0) break;
                chars++;
            }
            return chars == 0 ? string.Empty : Encoding.Unicode.GetString(buf, offset, chars * 2);
        }

        public IntPtr GetGlobalProfile()
        {
            IntPtr hp;
            int rc = _getGlobalProfile(_session, out hp);
            if (rc != NVAPI_OK)
                throw new InvalidOperationException("NvAPI_DRS_GetBaseGlobalProfile failed: " + rc);
            return hp;
        }

        public IntPtr FindOrCreateAppProfile(string exeName, bool create, out string resolvedAppName)
        {
            byte[] appBuf = new byte[SIZE_APPLICATION_V3];
            uint appVer = (uint)SIZE_APPLICATION_V3 | (3u << 16);
            Buffer.BlockCopy(BitConverter.GetBytes(appVer), 0, appBuf, 0, 4);

            IntPtr pApp = Marshal.AllocHGlobal(SIZE_APPLICATION_V3);
            try
            {
                Marshal.Copy(appBuf, 0, pApp, SIZE_APPLICATION_V3);
                IntPtr hp;
                int rc = _findApp(_session, exeName, out hp, pApp);
                if (rc == NVAPI_OK)
                {
                    Marshal.Copy(pApp, appBuf, 0, SIZE_APPLICATION_V3);
                    resolvedAppName = ReadUtf16(appBuf, 8, 2048);
                    if (string.IsNullOrEmpty(resolvedAppName)) resolvedAppName = exeName;
                    return hp;
                }

                if (!create || rc != NVAPI_EXECUTABLE_NOT_FOUND)
                    throw new InvalidOperationException(string.Format("FindApplicationByName({0}) failed: {1}", exeName, rc));
            }
            finally
            {
                Marshal.FreeHGlobal(pApp);
            }

            // Create new profile and bind executable
            byte[] profBuf = new byte[SIZE_PROFILE_V1];
            uint profVer = (uint)SIZE_PROFILE_V1 | (1u << 16);
            Buffer.BlockCopy(BitConverter.GetBytes(profVer), 0, profBuf, 0, 4);
            WriteUtf16(profBuf, 4, "SM75_" + Path.GetFileNameWithoutExtension(exeName), 2048);

            IntPtr hProfile;
            IntPtr pProf = Marshal.AllocHGlobal(SIZE_PROFILE_V1);
            try
            {
                Marshal.Copy(profBuf, 0, pProf, SIZE_PROFILE_V1);
                int rc = _createProfile(_session, pProf, out hProfile);
                if (rc != NVAPI_OK)
                    throw new InvalidOperationException("NvAPI_DRS_CreateProfile failed: " + rc);
            }
            finally
            {
                Marshal.FreeHGlobal(pProf);
            }

            byte[] newAppBuf = new byte[SIZE_APPLICATION_V3];
            Buffer.BlockCopy(BitConverter.GetBytes(appVer), 0, newAppBuf, 0, 4);
            WriteUtf16(newAppBuf, 8, exeName, 2048);
            WriteUtf16(newAppBuf, 8 + 4096, Path.GetFileNameWithoutExtension(exeName), 2048);

            IntPtr pNewApp = Marshal.AllocHGlobal(SIZE_APPLICATION_V3);
            try
            {
                Marshal.Copy(newAppBuf, 0, pNewApp, SIZE_APPLICATION_V3);
                int rc = _createApp(_session, hProfile, pNewApp);
                if (rc != NVAPI_OK)
                    throw new InvalidOperationException("NvAPI_DRS_CreateApplication failed: " + rc);
            }
            finally
            {
                Marshal.FreeHGlobal(pNewApp);
            }

            resolvedAppName = exeName;
            return hProfile;
        }

        public uint? GetDword(IntPtr hProfile, uint settingId)
        {
            byte[] stBuf = new byte[SIZE_SETTING_V1];
            uint stVer = (uint)SIZE_SETTING_V1 | (1u << 16);
            Buffer.BlockCopy(BitConverter.GetBytes(stVer), 0, stBuf, 0, 4);

            IntPtr pSt = Marshal.AllocHGlobal(SIZE_SETTING_V1);
            try
            {
                Marshal.Copy(stBuf, 0, pSt, SIZE_SETTING_V1);
                int rc = _getSetting(_session, hProfile, settingId, pSt);
                if (rc == NVAPI_SETTING_NOT_FOUND)
                    return null;
                if (rc != NVAPI_OK)
                    throw new InvalidOperationException(string.Format("GetSetting(0x{0:X8}) failed: {1}", settingId, rc));

                Marshal.Copy(pSt, stBuf, 0, SIZE_SETTING_V1);
                // currentUnion offset: 4 (version) + 4096 (settingName) + 20 (5 uints) + 4100 (predefinedUnion) = 8220
                return BitConverter.ToUInt32(stBuf, 8220);
            }
            finally
            {
                Marshal.FreeHGlobal(pSt);
            }
        }

        public void SetDword(IntPtr hProfile, uint settingId, uint value)
        {
            byte[] stBuf = new byte[SIZE_SETTING_V1];
            uint stVer = (uint)SIZE_SETTING_V1 | (1u << 16);
            Buffer.BlockCopy(BitConverter.GetBytes(stVer), 0, stBuf, 0, 4);
            // settingId offset = 4 + 4096 = 4100
            Buffer.BlockCopy(BitConverter.GetBytes(settingId), 0, stBuf, 4100, 4);
            // settingType offset = 4104
            Buffer.BlockCopy(BitConverter.GetBytes(NVDRS_DWORD_TYPE), 0, stBuf, 4104, 4);
            // currentUnion offset = 8220
            Buffer.BlockCopy(BitConverter.GetBytes(value), 0, stBuf, 8220, 4);

            IntPtr pSt = Marshal.AllocHGlobal(SIZE_SETTING_V1);
            try
            {
                Marshal.Copy(stBuf, 0, pSt, SIZE_SETTING_V1);
                int rc = _setSetting(_session, hProfile, pSt);
                if (rc != NVAPI_OK)
                    throw new InvalidOperationException(string.Format("SetSetting(0x{0:X8}=0x{1:X}) failed: {2}", settingId, value, rc));
            }
            finally
            {
                Marshal.FreeHGlobal(pSt);
            }
        }

        public void DeleteSetting(IntPtr hProfile, uint settingId)
        {
            int rc = _deleteSetting(_session, hProfile, settingId);
            if (rc != NVAPI_OK && rc != NVAPI_SETTING_NOT_FOUND)
                throw new InvalidOperationException(string.Format("DeleteProfileSetting(0x{0:X8}) failed: {1}", settingId, rc));
        }

        public void Save()
        {
            int rc = _saveSettings(_session);
            if (rc != NVAPI_OK)
                throw new InvalidOperationException("NvAPI_DRS_SaveSettings failed: " + rc);
        }

        public void CaptureBackup(string exeName, string backupPath)
        {
            IntPtr hGlob = GetGlobalProfile();
            string resolved;
            IntPtr hApp;
            bool appFound = true;
            try
            {
                hApp = FindOrCreateAppProfile(exeName, false, out resolved);
            }
            catch
            {
                appFound = false;
                hApp = IntPtr.Zero;
                resolved = exeName;
            }

            var lines = new List<string>();
            lines.Add("EXE=" + resolved);
            foreach (uint sid in ManagedGlobalIds)
            {
                uint? val = GetDword(hGlob, sid);
                lines.Add(string.Format("GLOBAL:0x{0:X8}={1}", sid, val.HasValue ? ("0x" + val.Value.ToString("X")) : "NULL"));
            }
            foreach (uint sid in ManagedAppIds)
            {
                uint? val = appFound ? GetDword(hApp, sid) : null;
                lines.Add(string.Format("APP:0x{0:X8}={1}", sid, val.HasValue ? ("0x" + val.Value.ToString("X")) : "NULL"));
            }

            string dir = Path.GetDirectoryName(backupPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllLines(backupPath, lines.ToArray(), Encoding.UTF8);
        }

        public string ApplySm75Profile(string exeName)
        {
            IntPtr hGlob = GetGlobalProfile();
            string resolved;
            IntPtr hApp = FindOrCreateAppProfile(exeName, true, out resolved);

            // Global: Shader Cache ON + Unlimited
            SetDword(hGlob, SID_SHADER_CACHE, 1u);
            SetDword(hGlob, SID_SHADER_CACHE_MAX_SIZE, 0xFFFFFFFFu);

            // Per-App: Prefer Max Perf, Threaded Opt ON, Low Latency = 1, DLSS-SR Override ON + Preset E
            SetDword(hApp, SID_POWER_MANAGEMENT, 0x1u);
            SetDword(hApp, SID_THREADED_OPT, 0x1u);
            SetDword(hApp, SID_MAX_PRERENDERED_FRAMES, 0x1u);
            SetDword(hApp, SID_DLSS_SR_OVERRIDE, 0x1u);
            SetDword(hApp, SID_DLSS_SR_PRESET, 0x5u);
            DeleteSetting(hApp, SID_DLSS_SR_SCALE);

            Save();
            return resolved;
        }

        public string RestoreBackup(string backupPath)
        {
            if (!File.Exists(backupPath))
                throw new FileNotFoundException("NVAPI DRS backup not found: " + backupPath);

            string[] lines = File.ReadAllLines(backupPath, Encoding.UTF8);
            string exeName = DefaultExeName;
            foreach (string line in lines)
            {
                if (line.StartsWith("EXE=", StringComparison.OrdinalIgnoreCase))
                    exeName = line.Substring(4).Trim();
            }

            IntPtr hGlob = GetGlobalProfile();
            string resolved;
            IntPtr hApp = FindOrCreateAppProfile(exeName, false, out resolved);

            foreach (string raw in lines)
            {
                string line = raw.Trim();
                if (line.Length == 0 || line.StartsWith("EXE=", StringComparison.OrdinalIgnoreCase)) continue;
                int eq = line.IndexOf('=');
                int col = line.IndexOf(':');
                if (col <= 0 || eq <= col) continue;

                string scope = line.Substring(0, col).ToUpperInvariant();
                string sidStr = line.Substring(col + 1, eq - col - 1).Trim();
                string valStr = line.Substring(eq + 1).Trim();

                uint sid = Convert.ToUInt32(sidStr, 16);
                IntPtr target = (scope == "GLOBAL") ? hGlob : hApp;

                if (string.Equals(valStr, "NULL", StringComparison.OrdinalIgnoreCase))
                {
                    DeleteSetting(target, sid);
                }
                else
                {
                    uint v = valStr.StartsWith("0x", StringComparison.OrdinalIgnoreCase)
                        ? Convert.ToUInt32(valStr, 16)
                        : Convert.ToUInt32(valStr, 10);
                    SetDword(target, sid, v);
                }
            }

            Save();
            return resolved;
        }

        public string InspectSummary(string exeName)
        {
            IntPtr hGlob = GetGlobalProfile();
            string resolved;
            IntPtr hApp = FindOrCreateAppProfile(exeName, false, out resolved);

            uint? sc = GetDword(hGlob, SID_SHADER_CACHE);
            uint? scMax = GetDword(hGlob, SID_SHADER_CACHE_MAX_SIZE);
            uint? pwr = GetDword(hApp, SID_POWER_MANAGEMENT);
            uint? thr = GetDword(hApp, SID_THREADED_OPT);
            uint? pre = GetDword(hApp, SID_MAX_PRERENDERED_FRAMES);
            uint? dlssOvr = GetDword(hApp, SID_DLSS_SR_OVERRIDE);
            uint? dlssPre = GetDword(hApp, SID_DLSS_SR_PRESET);

            return string.Format(
                "NVAPI DRS [{0}]: ShaderCache={1} (Max=0x{2:X}), Power=0x{3:X}, Threaded=0x{4:X}, PreRender={5}, DLSS_Override={6}, Preset=0x{7:X}",
                resolved,
                sc.HasValue ? sc.Value.ToString() : "default",
                scMax.HasValue ? scMax.Value : 0u,
                pwr.HasValue ? pwr.Value : 0u,
                thr.HasValue ? thr.Value : 0u,
                pre.HasValue ? pre.Value.ToString() : "default",
                dlssOvr.HasValue ? dlssOvr.Value.ToString() : "off",
                dlssPre.HasValue ? dlssPre.Value : 0u
            );
        }

        public void Dispose()
        {
            if (_session != IntPtr.Zero)
            {
                try { _destroySession(_session); } catch { }
                _session = IntPtr.Zero;
            }
            if (_initialized)
            {
                try { _unload(); } catch { }
                _initialized = false;
            }
            if (_module != IntPtr.Zero)
            {
                try { FreeLibrary(_module); } catch { }
                _module = IntPtr.Zero;
            }
        }
    }
}
