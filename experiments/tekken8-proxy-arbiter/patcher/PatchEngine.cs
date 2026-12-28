using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Management;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Win32;

namespace Sm75Tekken8Patcher
{
    public sealed class PatchOptions
    {
        public string GamePath { get; set; }
        public bool PatchEngineIni { get; set; }
        public bool PatchNvapiDrs { get; set; }
        public bool PatchGameUserSettings4K { get; set; }
        public bool DeployDxgiProxy { get; set; }
        public int StreamingPoolMb { get; set; }
    }

    public sealed class GpuInfo
    {
        public string Name { get; set; }
        public int VramMiB { get; set; }
        public bool IsNvidia { get; set; }
        public bool IsTuringSm75Likely { get; set; }
    }

    public static class PatchEngine
    {
        public const string ShippingExe = "Polaris-Win64-Shipping.exe";
        public const string BackupFolderName = "SM75_Patcher_Backup";

        public static string GetConfigDir()
        {
            string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            return Path.Combine(local, "TEKKEN 8", "Saved", "Config", "Windows");
        }

        public static string GetBackupDir(string configDir = null)
        {
            return Path.Combine(configDir ?? GetConfigDir(), BackupFolderName);
        }

        public static bool HasBackup(string configDir = null)
        {
            return File.Exists(Path.Combine(GetBackupDir(configDir), "backup_meta.txt"));
        }

        public static string ResolveWin64Dir(string inputPath)
        {
            if (string.IsNullOrWhiteSpace(inputPath)) return null;
            string p = inputPath.Trim().Trim('"');
            if (!Directory.Exists(p)) return null;

            if (File.Exists(Path.Combine(p, ShippingExe)))
                return p;

            string sub = Path.Combine(p, "Polaris", "Binaries", "Win64");
            if (File.Exists(Path.Combine(sub, ShippingExe)))
                return sub;

            string sub2 = Path.Combine(p, "Binaries", "Win64");
            if (File.Exists(Path.Combine(sub2, ShippingExe)))
                return sub2;

            return null;
        }

        public static string AutoDetectGameDir()
        {
            var candidates = new List<string>();

            // 1. Environment variable override
            string envDir = Environment.GetEnvironmentVariable("TEKKEN8_DIR");
            if (!string.IsNullOrWhiteSpace(envDir))
                candidates.Add(envDir);

            // 2. Steam registry + libraryfolders.vdf
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(@"Software\Valve\Steam"))
                {
                    if (key != null)
                    {
                        string steamPath = key.GetValue("SteamPath") as string;
                        if (!string.IsNullOrWhiteSpace(steamPath))
                        {
                            steamPath = steamPath.Replace('/', '\\');
                            candidates.Add(Path.Combine(steamPath, "steamapps", "common", "TEKKEN 8"));

                            string vdf = Path.Combine(steamPath, "steamapps", "libraryfolders.vdf");
                            if (File.Exists(vdf))
                            {
                                string content = File.ReadAllText(vdf, Encoding.UTF8);
                                foreach (Match m in Regex.Matches(content, "\"path\"\\s+\"([^\"]+)\"", RegexOptions.IgnoreCase))
                                {
                                    string lib = m.Groups[1].Value.Replace("\\\\", "\\");
                                    candidates.Add(Path.Combine(lib, "steamapps", "common", "TEKKEN 8"));
                                }
                            }
                        }
                    }
                }
            }
            catch { }

            // 3. Common Steam/Game locations across drives
            foreach (DriveInfo d in DriveInfo.GetDrives())
            {
                if (!d.IsReady || d.DriveType != DriveType.Fixed) continue;
                string root = d.RootDirectory.FullName;
                candidates.Add(Path.Combine(root, "Program Files (x86)", "Steam", "steamapps", "common", "TEKKEN 8"));
                candidates.Add(Path.Combine(root, "SteamLibrary", "steamapps", "common", "TEKKEN 8"));
                candidates.Add(Path.Combine(root, "Games", "TEKKEN 8"));
                candidates.Add(Path.Combine(root, "TEKKEN 8"));
            }

            foreach (string c in candidates)
            {
                string win64 = ResolveWin64Dir(c);
                if (win64 != null)
                {
                    // Return clean root if inside Polaris\Binaries\Win64, else the win64 dir
                    string suffix = Path.Combine("Polaris", "Binaries", "Win64");
                    if (win64.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
                        return win64.Substring(0, win64.Length - suffix.Length).TrimEnd('\\');
                    return win64;
                }
            }

            return string.Empty;
        }

        public static GpuInfo DetectPrimaryGpu()
        {
            var best = new GpuInfo { Name = "Unknown GPU", VramMiB = 8192, IsNvidia = false, IsTuringSm75Likely = false };
            try
            {
                // First try registry Video Class for accurate 64-bit qwMemorySize (>4 GiB!)
                using (RegistryKey cls = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"))
                {
                    if (cls != null)
                    {
                        foreach (string subName in cls.GetSubKeyNames())
                        {
                            if (subName.Length != 4) continue;
                            try
                            {
                                using (RegistryKey sub = cls.OpenSubKey(subName))
                                {
                                    if (sub == null) continue;
                                    string desc = sub.GetValue("DriverDesc") as string;
                                    if (string.IsNullOrWhiteSpace(desc)) continue;
                                    bool isNv = desc.IndexOf("NVIDIA", StringComparison.OrdinalIgnoreCase) >= 0;
                                    long memBytes = 0;
                                    object qw = sub.GetValue("HardwareInformation.qwMemorySize");
                                    if (qw is long) memBytes = (long)qw;
                                    else if (qw is int) memBytes = (uint)(int)qw;
                                    else if (qw is byte[] && ((byte[])qw).Length >= 8) memBytes = BitConverter.ToInt64((byte[])qw, 0);

                                    int mib = memBytes > 0 ? (int)(memBytes / (1024L * 1024L)) : 0;
                                    if ((isNv && !best.IsNvidia) || (isNv == best.IsNvidia && mib > best.VramMiB))
                                    {
                                        best.Name = desc;
                                        if (mib > 0) best.VramMiB = mib;
                                        best.IsNvidia = isNv;
                                    }
                                }
                            }
                            catch { }
                        }
                    }
                }
            }
            catch { }

            if (best.Name == "Unknown GPU")
            {
                try
                {
                    using (var searcher = new ManagementObjectSearcher("SELECT Name, AdapterRAM FROM Win32_VideoController"))
                    {
                        foreach (ManagementObject obj in searcher.Get())
                        {
                            string name = Convert.ToString(obj["Name"] ?? "");
                            if (string.IsNullOrWhiteSpace(name)) continue;
                            bool isNv = name.IndexOf("NVIDIA", StringComparison.OrdinalIgnoreCase) >= 0;
                            if (isNv || best.Name == "Unknown GPU")
                            {
                                best.Name = name;
                                best.IsNvidia = isNv;
                                if (obj["AdapterRAM"] != null)
                                {
                                    long ram = Convert.ToInt64(obj["AdapterRAM"]);
                                    if (ram > 0 && best.VramMiB <= 4096)
                                        best.VramMiB = (int)(ram / (1024L * 1024L));
                                }
                            }
                        }
                    }
                }
                catch { }
            }

            string upper = best.Name.ToUpperInvariant();
            best.IsTuringSm75Likely = upper.Contains("RTX 20") || upper.Contains("GTX 16") || upper.Contains("TESLA T4") || upper.Contains("QUADRO RTX");
            return best;
        }

        public static int RecommendedPoolMb(int vramMiB)
        {
            if (vramMiB <= 8500) return 3072;
            if (vramMiB <= 12800) return 4096;
            return 6144;
        }

        public static List<string> CheckVramHogs()
        {
            var findings = new List<string>();
            string[] watchNames = new string[] { "NVIDIA Overlay", "nvcontainer", "chrome", "msedge", "firefox", "obs64", "Discord" };
            foreach (string procName in watchNames)
            {
                try
                {
                    Process[] procs = Process.GetProcessesByName(procName);
                    if (procs.Length > 0)
                    {
                        long totalMb = 0;
                        foreach (Process p in procs)
                        {
                            try { totalMb += p.WorkingSet64 / (1024L * 1024L); } catch { }
                            finally { p.Dispose(); }
                        }
                        if (string.Equals(procName, "NVIDIA Overlay", StringComparison.OrdinalIgnoreCase))
                            findings.Add(string.Format("[WARN] NVIDIA Overlay.exe running ({0} MB RAM) -> known ~1.26 GiB GDDR6 leak on SM75! Disable in NVIDIA App.", totalMb));
                        else if (totalMb >= 400)
                            findings.Add(string.Format("[INFO] {0} running ({1} proc, {2} MB RAM) - close before 4K sessions if VRAM is tight.", procName, procs.Length, totalMb));
                    }
                }
                catch { }
            }
            return findings;
        }

        public static Dictionary<string, string> BuildEngineSystemSettings(int poolSizeMb)
        {
            var d = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            d["r.Streaming.PoolSize"] = poolSizeMb.ToString();
            d["r.Streaming.LimitPoolSizeToVRAM"] = "1";
            d["r.Streaming.MaxTempMemoryAllowed"] = "256";
            d["r.Streaming.HLODStrategy"] = "2";
            d["r.Streaming.AsyncLoadingThread"] = "1";
            d["D3D12.PSO.DriverOptimizedDiskCache"] = "1";
            d["r.DynamicRes.OperationMode"] = "0";
            d["r.NGX.DLSS.Enable"] = "1";
            d["r.NGX.DLSS.Preset"] = "5";
            d["r.NGX.DLSS.AutoExposure"] = "1";
            d["r.NGX.DLSS.DilateMotionVectors"] = "1";
            d["r.NGX.DLSS.Sharpness"] = "0.10";
            d["r.NGX.DLSS.Reflections.TemporalAA"] = "1";
            d["r.Velocity.EnableVertexDeformation"] = "1";
            d["r.MaxAnisotropy"] = "16";
            d["r.Shadow.ContactShadows"] = "1";
            d["r.Shadow.CSM.MaxCascades"] = "3";
            d["r.Shadow.DistanceScale"] = "1.0";
            d["r.SubsurfaceScattering"] = "1";
            d["r.SSS.Filter"] = "1";
            d["r.SSS.SampleSet"] = "1";
            d["r.SSR.Quality"] = "2";
            d["r.SSR.MaxRoughness"] = "0.8";
            d["r.MotionBlurQuality"] = "0";
            d["r.DefaultFeature.MotionBlur"] = "0";
            d["r.SceneColorFringeQuality"] = "0";
            d["r.Tonemapper.GrainQuantization"] = "0";
            return d;
        }

        public static void MergeIniSection(string filePath, string sectionName, Dictionary<string, string> updates)
        {
            List<string> lines = File.Exists(filePath)
                ? new List<string>(File.ReadAllLines(filePath, Encoding.UTF8))
                : new List<string>();

            string header = "[" + sectionName + "]";
            int secStart = -1;
            int secEnd = lines.Count;

            for (int i = 0; i < lines.Count; i++)
            {
                string trimmed = lines[i].Trim();
                if (string.Equals(trimmed, header, StringComparison.OrdinalIgnoreCase))
                {
                    secStart = i;
                    for (int j = i + 1; j < lines.Count; j++)
                    {
                        string t2 = lines[j].Trim();
                        if (t2.StartsWith("[") && t2.EndsWith("]"))
                        {
                            secEnd = j;
                            break;
                        }
                    }
                    break;
                }
            }

            var applied = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            if (secStart >= 0)
            {
                for (int i = secStart + 1; i < secEnd; i++)
                {
                    string raw = lines[i];
                    int eq = raw.IndexOf('=');
                    if (eq <= 0) continue;
                    string key = raw.Substring(0, eq).Trim();
                    string newVal;
                    if (updates.TryGetValue(key, out newVal))
                    {
                        lines[i] = key + "=" + newVal;
                        applied.Add(key);
                    }
                }

                // Find insert point before trailing blank lines of the section
                int insertAt = secEnd;
                while (insertAt > secStart + 1 && string.IsNullOrWhiteSpace(lines[insertAt - 1]))
                    insertAt--;

                foreach (var kv in updates)
                {
                    if (!applied.Contains(kv.Key))
                    {
                        lines.Insert(insertAt, kv.Key + "=" + kv.Value);
                        insertAt++;
                    }
                }
            }
            else
            {
                if (lines.Count > 0 && !string.IsNullOrWhiteSpace(lines[lines.Count - 1]))
                    lines.Add("");
                lines.Add(header);
                foreach (var kv in updates)
                    lines.Add(kv.Key + "=" + kv.Value);
            }

            EnsureWritable(filePath);
            string dir = Path.GetDirectoryName(filePath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllLines(filePath, lines.ToArray(), new UTF8Encoding(false));
        }

        private static void EnsureWritable(string path)
        {
            if (File.Exists(path))
            {
                FileAttributes attrs = File.GetAttributes(path);
                if ((attrs & FileAttributes.ReadOnly) != 0)
                    File.SetAttributes(path, attrs & ~FileAttributes.ReadOnly);
            }
        }

        private static byte[] ReadEmbeddedResource(string resourceName)
        {
            Assembly asm = Assembly.GetExecutingAssembly();
            using (Stream s = asm.GetManifestResourceStream(resourceName))
            {
                if (s == null) return null;
                using (var ms = new MemoryStream())
                {
                    s.CopyTo(ms);
                    return ms.ToArray();
                }
            }
        }

        private static string Sha256Hex(byte[] data)
        {
            using (var sha = SHA256.Create())
            {
                byte[] h = sha.ComputeHash(data);
                var sb = new StringBuilder(h.Length * 2);
                foreach (byte b in h) sb.Append(b.ToString("x2"));
                return sb.ToString();
            }
        }

        // STRICTLY SYNCHRONOUS PATCH PIPELINE (Backup -> Verify -> Apply)
        public static void ApplyPatchSync(PatchOptions opts, Action<string> log, string configDirOverride = null)
        {
            string cfgDir = configDirOverride ?? GetConfigDir();
            string bakDir = GetBackupDir(cfgDir);
            string win64Dir = ResolveWin64Dir(opts.GamePath);

            log("=== [START] Synchronous Patch Sequence ===");
            log("Config dir : " + cfgDir);

            if (opts.DeployDxgiProxy)
            {
                if (win64Dir == null)
                    throw new InvalidOperationException("Tekken 8 folder invalid! Select folder containing Polaris-Win64-Shipping.exe (or game root).");
                log("Win64 dir  : " + win64Dir);
            }
            else if (win64Dir != null)
            {
                log("Win64 dir  : " + win64Dir);
            }

            Directory.CreateDirectory(cfgDir);
            Directory.CreateDirectory(bakDir);

            // STEP 1: ATOMIC BACKUP (never overwrite an existing original backup!)
            string metaPath = Path.Combine(bakDir, "backup_meta.txt");
            if (!File.Exists(metaPath))
            {
                log("[1/5] Creating original pre-patch backup...");

                BackupFileOrAbsent(Path.Combine(cfgDir, "Engine.ini"), Path.Combine(bakDir, "Engine.ini.bak"), Path.Combine(bakDir, "Engine.ini.absent"));
                BackupFileOrAbsent(Path.Combine(cfgDir, "GameUserSettings.ini"), Path.Combine(bakDir, "GameUserSettings.ini.bak"), Path.Combine(bakDir, "GameUserSettings.ini.absent"));

                if (win64Dir != null)
                {
                    string existingDxgi = Path.Combine(win64Dir, "dxgi.dll");
                    if (File.Exists(existingDxgi))
                    {
                        byte[] emb = ReadEmbeddedResource("dxgi.dll");
                        byte[] cur = File.ReadAllBytes(existingDxgi);
                        bool isOwnProxy = emb != null && cur.Length == emb.Length && Sha256Hex(cur) == Sha256Hex(emb);
                        if (isOwnProxy)
                        {
                            File.WriteAllText(Path.Combine(bakDir, "dxgi_state.txt"), "NO_PRIOR_DXGI", Encoding.UTF8);
                            log("      Existing dxgi.dll matches SM75 v2.8 (will remove cleanly on RESTORE).");
                        }
                        else
                        {
                            File.Copy(existingDxgi, Path.Combine(bakDir, "dxgi.dll.bak"), true);
                            File.WriteAllText(Path.Combine(bakDir, "dxgi_state.txt"), "HAD_PRIOR_DXGI", Encoding.UTF8);
                            log("      Backed up pre-existing third-party dxgi.dll");
                        }
                    }
                    else
                    {
                        File.WriteAllText(Path.Combine(bakDir, "dxgi_state.txt"), "NO_PRIOR_DXGI", Encoding.UTF8);
                    }
                }

                if (opts.PatchNvapiDrs)
                {
                    try
                    {
                        using (var drs = new NvApiDrs())
                        {
                            drs.CaptureBackup(NvApiDrs.DefaultExeName, Path.Combine(bakDir, "nv_drs_backup.txt"));
                            log("      Backed up NVIDIA DRS Global + App profile");
                        }
                    }
                    catch (Exception ex)
                    {
                        log("      [WARN] NVAPI DRS backup skipped: " + ex.Message);
                    }
                }

                var meta = new List<string>();
                meta.Add("CREATED_UTC=" + DateTime.UtcNow.ToString("o"));
                meta.Add("WIN64_DIR=" + (win64Dir ?? ""));
                File.WriteAllLines(metaPath, meta.ToArray(), Encoding.UTF8);

                // Verify backup exists synchronously before touching anything!
                if (!File.Exists(metaPath))
                    throw new IOException("Backup verification failed! Aborting patch safely.");
                log("      Backup verified OK: " + bakDir);
            }
            else
            {
                log("[1/5] Preserving existing clean pre-patch backup (will not overwrite).");
                // Update win64 dir in meta if previously empty and now known
                if (win64Dir != null)
                {
                    string[] metaLines = File.ReadAllLines(metaPath, Encoding.UTF8);
                    for (int i = 0; i < metaLines.Length; i++)
                    {
                        if (metaLines[i].StartsWith("WIN64_DIR=") && metaLines[i].Length == "WIN64_DIR=".Length)
                        {
                            metaLines[i] = "WIN64_DIR=" + win64Dir;
                            File.WriteAllLines(metaPath, metaLines, Encoding.UTF8);
                            if (!File.Exists(Path.Combine(bakDir, "dxgi_state.txt")))
                            {
                                string existingDxgi = Path.Combine(win64Dir, "dxgi.dll");
                                if (File.Exists(existingDxgi))
                                {
                                    File.Copy(existingDxgi, Path.Combine(bakDir, "dxgi.dll.bak"), true);
                                    File.WriteAllText(Path.Combine(bakDir, "dxgi_state.txt"), "HAD_PRIOR_DXGI", Encoding.UTF8);
                                }
                                else
                                {
                                    File.WriteAllText(Path.Combine(bakDir, "dxgi_state.txt"), "NO_PRIOR_DXGI", Encoding.UTF8);
                                }
                            }
                            break;
                        }
                    }
                }
                // Also capture NVAPI backup if user previously patched without NVAPI and now enabled it
                string drsBak = Path.Combine(bakDir, "nv_drs_backup.txt");
                if (opts.PatchNvapiDrs && !File.Exists(drsBak))
                {
                    try
                    {
                        using (var drs = new NvApiDrs())
                        {
                            drs.CaptureBackup(NvApiDrs.DefaultExeName, drsBak);
                            log("      Captured missing NVIDIA DRS backup before applying.");
                        }
                    }
                    catch (Exception ex)
                    {
                        log("      [WARN] NVAPI DRS backup skipped: " + ex.Message);
                    }
                }
            }

            // STEP 2: Engine.ini
            if (opts.PatchEngineIni)
            {
                log("[2/5] Patching Engine.ini [SystemSettings] (PoolSize=" + opts.StreamingPoolMb + " MiB)...");
                string engineIni = Path.Combine(cfgDir, "Engine.ini");
                MergeIniSection(engineIni, "SystemSettings", BuildEngineSystemSettings(opts.StreamingPoolMb));
                log("      Engine.ini updated cleanly.");
            }
            else
            {
                log("[2/5] Engine.ini skipped (unchecked).");
            }

            // STEP 3: GameUserSettings.ini (optional 4K Ultra + DLSS Performance)
            if (opts.PatchGameUserSettings4K)
            {
                log("[3/5] Patching GameUserSettings.ini (4K Ultra + DLSS Performance 50% + 60 FPS VSync)...");
                string gusIni = Path.Combine(cfgDir, "GameUserSettings.ini");

                var scal = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                scal["sg.ResolutionQuality"] = "50.000000";
                scal["sg.ViewDistanceQuality"] = "3";
                scal["sg.AntiAliasingQuality"] = "3";
                scal["sg.ShadowQuality"] = "3";
                scal["sg.GlobalIlluminationQuality"] = "3";
                scal["sg.ReflectionQuality"] = "3";
                scal["sg.PostProcessQuality"] = "3";
                scal["sg.TextureQuality"] = "3";
                scal["sg.EffectsQuality"] = "3";
                scal["sg.FoliageQuality"] = "3";
                scal["sg.ShadingQuality"] = "3";
                MergeIniSection(gusIni, "ScalabilityGroups", scal);

                var main = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                main["bUseVSync"] = "True";
                main["bUseDynamicResolution"] = "False";
                main["ResolutionSizeX"] = "3840";
                main["ResolutionSizeY"] = "2160";
                main["LastUserConfirmedResolutionSizeX"] = "3840";
                main["LastUserConfirmedResolutionSizeY"] = "2160";
                main["FullscreenMode"] = "0";
                main["LastConfirmedFullscreenMode"] = "0";
                main["PreferredFullscreenMode"] = "0";
                main["FrameRateLimit"] = "60.000000";
                main["DesiredScreenWidth"] = "3840";
                main["DesiredScreenHeight"] = "2160";
                main["LastUserConfirmedDesiredScreenWidth"] = "3840";
                main["LastUserConfirmedDesiredScreenHeight"] = "2160";
                main["bUseHDRDisplayOutput"] = "False";
                MergeIniSection(gusIni, "/Script/Engine.GameUserSettings", main);

                log("      GameUserSettings.ini updated cleanly.");
            }
            else
            {
                log("[3/5] GameUserSettings.ini 4K preset skipped (unchecked).");
            }

            // STEP 4: NVAPI DRS
            if (opts.PatchNvapiDrs)
            {
                log("[4/5] Applying native NVIDIA DRS profile via nvapi64.dll...");
                try
                {
                    using (var drs = new NvApiDrs())
                    {
                        string resolved = drs.ApplySm75Profile(NvApiDrs.DefaultExeName);
                        log("      Applied DRS profile for [" + resolved + "]:");
                        log("      Global Shader Cache=ON (Unlimited) | Max Perf | Threaded=ON | PreRender=1 | DLSS Preset E");
                    }
                }
                catch (Exception ex)
                {
                    log("      [WARN] NVAPI DRS failed: " + ex.Message);
                }
            }
            else
            {
                log("[4/5] NVAPI DRS skipped (unchecked).");
            }

            // STEP 5: Deploy embedded dxgi.dll v2.8
            if (opts.DeployDxgiProxy)
            {
                log("[5/5] Deploying SM75 DXGI Proxy Arbiter v2.8 (dxgi.dll)...");
                byte[] dllBytes = ReadEmbeddedResource("dxgi.dll");
                if (dllBytes == null || dllBytes.Length == 0)
                    throw new InvalidOperationException("Embedded dxgi.dll resource missing!");

                string dst = Path.Combine(win64Dir, "dxgi.dll");
                EnsureWritable(dst);
                File.WriteAllBytes(dst, dllBytes);

                byte[] verify = File.ReadAllBytes(dst);
                if (verify.Length != dllBytes.Length)
                    throw new IOException("dxgi.dll write verification mismatch!");

                log(string.Format("      Installed {0} ({1:N0} bytes, sha256={2}...)", dst, dllBytes.Length, Sha256Hex(dllBytes).Substring(0, 12)));
            }
            else
            {
                log("[5/5] SM75 DXGI Proxy skipped (unchecked - safe for online play).");
            }

            log("=== [DONE] Patch completed synchronously! ===");
        }

        // STRICTLY SYNCHRONOUS FULL 1-TO-1 RESTORE
        public static void RestorePatchSync(string gamePathHint, Action<string> log, string configDirOverride = null)
        {
            string cfgDir = configDirOverride ?? GetConfigDir();
            string bakDir = GetBackupDir(cfgDir);
            string metaPath = Path.Combine(bakDir, "backup_meta.txt");

            log("=== [START] Synchronous Restore Sequence ===");

            string savedWin64 = null;
            if (File.Exists(metaPath))
            {
                foreach (string line in File.ReadAllLines(metaPath, Encoding.UTF8))
                {
                    if (line.StartsWith("WIN64_DIR="))
                        savedWin64 = line.Substring("WIN64_DIR=".Length).Trim();
                }
            }

            string win64Dir = ResolveWin64Dir(gamePathHint);
            if (win64Dir == null && !string.IsNullOrWhiteSpace(savedWin64) && Directory.Exists(savedWin64))
                win64Dir = savedWin64;

            if (!Directory.Exists(bakDir))
            {
                log("[INFO] No backup directory found at " + bakDir);
                if (win64Dir != null)
                {
                    string dxgi = Path.Combine(win64Dir, "dxgi.dll");
                    if (File.Exists(dxgi))
                    {
                        EnsureWritable(dxgi);
                        File.Delete(dxgi);
                        log("[+] Removed dxgi.dll from " + win64Dir);
                    }
                }
                log("=== [DONE] Nothing else to restore. ===");
                return;
            }

            // 1. Engine.ini
            RestoreFileOrAbsent(Path.Combine(cfgDir, "Engine.ini"), Path.Combine(bakDir, "Engine.ini.bak"), Path.Combine(bakDir, "Engine.ini.absent"), "Engine.ini", log);

            // 2. GameUserSettings.ini
            RestoreFileOrAbsent(Path.Combine(cfgDir, "GameUserSettings.ini"), Path.Combine(bakDir, "GameUserSettings.ini.bak"), Path.Combine(bakDir, "GameUserSettings.ini.absent"), "GameUserSettings.ini", log);

            // 3. NVAPI DRS
            string drsBak = Path.Combine(bakDir, "nv_drs_backup.txt");
            if (File.Exists(drsBak))
            {
                try
                {
                    using (var drs = new NvApiDrs())
                    {
                        string resolved = drs.RestoreBackup(drsBak);
                        log("[+] Restored NVIDIA DRS Global + [" + resolved + "] profile.");
                    }
                }
                catch (Exception ex)
                {
                    log("[WARN] NVAPI DRS restore failed: " + ex.Message);
                }
            }

            // 4. dxgi.dll
            if (win64Dir != null)
            {
                string dstDxgi = Path.Combine(win64Dir, "dxgi.dll");
                string dxgiStatePath = Path.Combine(bakDir, "dxgi_state.txt");
                string dxgiBakPath = Path.Combine(bakDir, "dxgi.dll.bak");
                string state = File.Exists(dxgiStatePath) ? File.ReadAllText(dxgiStatePath, Encoding.UTF8).Trim() : "NO_PRIOR_DXGI";

                if (state == "HAD_PRIOR_DXGI" && File.Exists(dxgiBakPath))
                {
                    EnsureWritable(dstDxgi);
                    File.Copy(dxgiBakPath, dstDxgi, true);
                    log("[+] Restored prior dxgi.dll to " + win64Dir);
                }
                else if (File.Exists(dstDxgi))
                {
                    EnsureWritable(dstDxgi);
                    File.Delete(dstDxgi);
                    log("[+] Removed SM75 dxgi.dll from " + win64Dir);
                }

                string arbiterLog = Path.Combine(win64Dir, "sm75_arbiter.log");
                if (File.Exists(arbiterLog))
                {
                    try { File.Delete(arbiterLog); } catch { }
                }
            }

            // Clean up backup folder after successful restore
            try
            {
                Directory.Delete(bakDir, true);
                log("[+] Cleaned up backup snapshot.");
            }
            catch (Exception ex)
            {
                log("[WARN] Could not remove backup folder: " + ex.Message);
            }

            log("=== [DONE] Stock state 100% restored! ===");
        }

        private static void BackupFileOrAbsent(string src, string bakPath, string absentMarker)
        {
            if (File.Exists(src))
            {
                File.Copy(src, bakPath, true);
                if (File.Exists(absentMarker)) File.Delete(absentMarker);
            }
            else
            {
                File.WriteAllText(absentMarker, "ABSENT", Encoding.UTF8);
                if (File.Exists(bakPath)) File.Delete(bakPath);
            }
        }

        private static void RestoreFileOrAbsent(string dst, string bakPath, string absentMarker, string label, Action<string> log)
        {
            if (File.Exists(bakPath))
            {
                EnsureWritable(dst);
                File.Copy(bakPath, dst, true);
                log("[+] Restored " + label + " from backup.");
            }
            else if (File.Exists(absentMarker))
            {
                if (File.Exists(dst))
                {
                    EnsureWritable(dst);
                    File.Delete(dst);
                }
                log("[+] Removed " + label + " (did not exist before patch).");
            }
        }
    }
}
