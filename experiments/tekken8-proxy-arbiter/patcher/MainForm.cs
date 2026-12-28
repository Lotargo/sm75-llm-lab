using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Media;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

namespace Sm75Tekken8Patcher
{
    internal sealed class KeygenBannerPanel : Panel
    {
        private readonly Image _banner;
        private float _scrollX;
        private readonly string _marqueeText;
        private readonly Font _marqueeFont;
        private readonly Font _badgeFont;
        private float _marqueeWidth;

        public KeygenBannerPanel(Image banner, string marqueeText)
        {
            _banner = banner;
            _marqueeText = marqueeText;
            _marqueeFont = new Font("Consolas", 9.5f, FontStyle.Bold);
            _badgeFont = new Font("Consolas", 9.0f, FontStyle.Bold);
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer, true);
            _scrollX = 640f;
        }

        public void TickMarquee()
        {
            _scrollX -= 2.2f;
            if (_marqueeWidth > 0 && _scrollX < -_marqueeWidth - 40f)
                _scrollX = Width + 20f;
            Invalidate(new Rectangle(0, Height - 28, Width, 28));
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;

            if (_banner != null)
            {
                g.DrawImage(_banner, new Rectangle(0, 0, Width, Height));
            }
            else
            {
                g.Clear(Color.FromArgb(16, 18, 26));
            }

            // Top-left keygen tag badge
            string badge = "SM75 // TEKKEN 8 ARBITER PATCHER v2.8";
            SizeF bSize = g.MeasureString(badge, _badgeFont);
            Rectangle badgeRect = new Rectangle(8, 7, (int)bSize.Width + 14, 21);
            using (var bg = new SolidBrush(Color.FromArgb(190, 12, 14, 22)))
            using (var border = new Pen(Color.FromArgb(220, 0, 230, 255), 1f))
            {
                g.FillRectangle(bg, badgeRect);
                g.DrawRectangle(border, badgeRect);
            }
            using (var tb = new SolidBrush(Color.FromArgb(0, 240, 255)))
            {
                g.DrawString(badge, _badgeFont, tb, 14, 10);
            }

            // Bottom classic demoscene scroller bar
            Rectangle barRect = new Rectangle(0, Height - 26, Width, 26);
            using (var barBg = new SolidBrush(Color.FromArgb(215, 8, 10, 16)))
            using (var barLine = new Pen(Color.FromArgb(200, 255, 80, 180), 1f))
            {
                g.FillRectangle(barBg, barRect);
                g.DrawLine(barLine, 0, Height - 26, Width, Height - 26);
            }

            if (_marqueeWidth <= 0)
                _marqueeWidth = g.MeasureString(_marqueeText, _marqueeFont).Width;

            using (var shadow = new SolidBrush(Color.Black))
            using (var fg = new SolidBrush(Color.FromArgb(120, 255, 160)))
            {
                g.DrawString(_marqueeText, _marqueeFont, shadow, _scrollX + 1, Height - 21);
                g.DrawString(_marqueeText, _marqueeFont, fg, _scrollX, Height - 22);
            }
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _marqueeFont.Dispose();
                _badgeFont.Dispose();
                if (_banner != null) _banner.Dispose();
            }
            base.Dispose(disposing);
        }
    }

    public sealed class MainForm : Form
    {
        private readonly KeygenBannerPanel _bannerPanel;
        private readonly Timer _marqueeTimer;
        private readonly Label _lblHardware;
        private readonly Label _lblBackupStatus;
        private readonly TextBox _txtGameDir;
        private readonly Button _btnBrowse;
        private readonly CheckBox _chkEngineIni;
        private readonly CheckBox _chkNvapiDrs;
        private readonly CheckBox _chkGameUser4K;
        private readonly CheckBox _chkDxgiProxy;
        private readonly Button _btnPatch;
        private readonly Button _btnRestore;
        private readonly Button _btnVram;
        private readonly Button _btnMute;
        private readonly TextBox _txtLog;

        private readonly GpuInfo _gpu;
        private SoundPlayer _player;
        private MemoryStream _musicStream;
        private bool _isMuted;

        private static readonly Color BgDark = Color.FromArgb(16, 18, 26);
        private static readonly Color PanelDark = Color.FromArgb(24, 28, 40);
        private static readonly Color BorderNeon = Color.FromArgb(62, 74, 104);
        private static readonly Color TextLight = Color.FromArgb(232, 238, 248);
        private static readonly Color TextMuted = Color.FromArgb(156, 170, 196);

        public MainForm()
        {
            Text = "SM75 Tekken 8 Arbiter Patcher v2.8";
            ClientSize = new Size(640, 700);
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = BgDark;
            ForeColor = TextLight;
            Font = new Font("Segoe UI", 9f);

            _gpu = PatchEngine.DetectPrimaryGpu();

            // 1. Top Keygen Banner + Scroller
            Image bannerImg = LoadEmbeddedImage("banner.jpg");
            string marquee = "*** SM75 TEKKEN 8 ARBITER PATCHER v2.8 *** 4K ULTRA 60 FPS ON 8GB TURING *** ENGINE.INI + NVAPI DRS + DXGI PROXY *** SYNC BACKUP & 1-CLICK RESTORE *** PRESS MUTE IF DENDY CHIPTUNE MELTS YOUR BRAIN ***";
            _bannerPanel = new KeygenBannerPanel(bannerImg, marquee)
            {
                Location = new Point(0, 0),
                Size = new Size(640, 352)
            };
            Controls.Add(_bannerPanel);

            _marqueeTimer = new Timer { Interval = 28 };
            _marqueeTimer.Tick += (s, e) => _bannerPanel.TickMarquee();
            _marqueeTimer.Start();

            // 2. Hardware + Backup status strip
            int y = 360;
            _lblHardware = new Label
            {
                Location = new Point(12, y),
                Size = new Size(462, 20),
                Font = new Font("Consolas", 8.25f, FontStyle.Bold),
                ForeColor = Color.FromArgb(0, 235, 255),
                Text = string.Format("GPU: {0} ({1:F0} GiB) | Pool: {2} MiB", _gpu.Name, _gpu.VramMiB / 1024.0, PatchEngine.RecommendedPoolMb(_gpu.VramMiB))
            };
            Controls.Add(_lblHardware);

            _lblBackupStatus = new Label
            {
                Location = new Point(474, y),
                Size = new Size(154, 20),
                Font = new Font("Consolas", 8.25f, FontStyle.Bold),
                TextAlign = ContentAlignment.MiddleRight
            };
            Controls.Add(_lblBackupStatus);

            // 3. Game Path Selector + Browse Button (supports Steam & custom folders)
            y += 24;
            var lblPath = new Label
            {
                Location = new Point(12, y + 3),
                Size = new Size(118, 20),
                ForeColor = TextMuted,
                Text = "Папка Tekken 8:"
            };
            Controls.Add(lblPath);

            _txtGameDir = new TextBox
            {
                Location = new Point(130, y),
                Size = new Size(404, 24),
                BackColor = Color.FromArgb(10, 12, 18),
                ForeColor = Color.FromArgb(240, 245, 255),
                BorderStyle = BorderStyle.FixedSingle,
                Font = new Font("Consolas", 8.5f),
                Text = PatchEngine.AutoDetectGameDir()
            };
            Controls.Add(_txtGameDir);

            _btnBrowse = MakeRetroButton("Выбрать...", new Point(540, y - 1), new Size(88, 25), Color.FromArgb(42, 50, 72), TextLight);
            _btnBrowse.Click += OnBrowseClick;
            Controls.Add(_btnBrowse);

            // 4. Patch Options Group
            y += 32;
            var optPanel = new Panel
            {
                Location = new Point(12, y),
                Size = new Size(616, 108),
                BackColor = PanelDark,
                BorderStyle = BorderStyle.FixedSingle
            };
            Controls.Add(optPanel);

            _chkEngineIni = new CheckBox
            {
                Location = new Point(10, 8),
                Size = new Size(594, 22),
                Checked = true,
                ForeColor = TextLight,
                Text = "UE5 Engine.ini тюнинг (PSO кэш диска, пул текстур, чёткость DLSS, откл. Motion Blur)"
            };
            optPanel.Controls.Add(_chkEngineIni);

            _chkNvapiDrs = new CheckBox
            {
                Location = new Point(10, 32),
                Size = new Size(594, 22),
                Checked = _gpu.IsNvidia,
                ForeColor = TextLight,
                Text = "Профиль NVIDIA NVAPI DRS (Shader Cache Unlimited, Max Perf, Low Latency=1, DLSS Preset E)"
            };
            optPanel.Controls.Add(_chkNvapiDrs);

            _chkGameUser4K = new CheckBox
            {
                Location = new Point(10, 56),
                Size = new Size(594, 22),
                Checked = false,
                ForeColor = Color.FromArgb(200, 220, 255),
                Text = "GameUserSettings.ini: пресет 4K Ultra + DLSS Performance (50%) + 60 FPS VSync"
            };
            optPanel.Controls.Add(_chkGameUser4K);

            _chkDxgiProxy = new CheckBox
            {
                Location = new Point(10, 80),
                Size = new Size(594, 22),
                Checked = false,
                ForeColor = Color.FromArgb(255, 215, 115),
                Text = "SM75 DXGI Proxy Arbiter (dxgi.dll v2.8 - только локально/оффлайн, не для ранкеда!)"
            };
            optPanel.Controls.Add(_chkDxgiProxy);

            // 5. Classic Keygen Action Buttons
            y += 116;
            _btnPatch = MakeRetroButton("PATCH", new Point(12, y), new Size(176, 36), Color.FromArgb(18, 128, 72), Color.White);
            _btnPatch.Font = new Font("Consolas", 11.5f, FontStyle.Bold);
            _btnPatch.Click += OnPatchClick;
            Controls.Add(_btnPatch);

            _btnRestore = MakeRetroButton("RESTORE", new Point(196, y), new Size(156, 36), Color.FromArgb(156, 46, 56), Color.White);
            _btnRestore.Font = new Font("Consolas", 11.0f, FontStyle.Bold);
            _btnRestore.Click += OnRestoreClick;
            Controls.Add(_btnRestore);

            _btnVram = MakeRetroButton("VRAM CHECK", new Point(360, y), new Size(134, 36), Color.FromArgb(46, 58, 92), Color.FromArgb(180, 235, 255));
            _btnVram.Font = new Font("Consolas", 9.5f, FontStyle.Bold);
            _btnVram.Click += OnVramCheckClick;
            Controls.Add(_btnVram);

            _btnMute = MakeRetroButton("MUTE ♪", new Point(502, y), new Size(126, 36), Color.FromArgb(88, 42, 118), Color.FromArgb(255, 220, 255));
            _btnMute.Font = new Font("Consolas", 9.5f, FontStyle.Bold);
            _btnMute.Click += OnMuteClick;
            Controls.Add(_btnMute);

            // 6. Retro Monospace Console Log
            y += 44;
            _txtLog = new TextBox
            {
                Location = new Point(12, y),
                Size = new Size(616, 116),
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                BackColor = Color.FromArgb(8, 10, 14),
                ForeColor = Color.FromArgb(95, 255, 130),
                BorderStyle = BorderStyle.FixedSingle,
                Font = new Font("Consolas", 8.5f)
            };
            Controls.Add(_txtLog);

            RefreshBackupBadge();
            LogStartupInfo();
            StartChiptune();
        }

        private static Button MakeRetroButton(string text, Point loc, Size size, Color back, Color fore)
        {
            var btn = new Button
            {
                Text = text,
                Location = loc,
                Size = size,
                BackColor = back,
                ForeColor = fore,
                FlatStyle = FlatStyle.Flat,
                Cursor = Cursors.Hand
            };
            btn.FlatAppearance.BorderColor = BorderNeon;
            btn.FlatAppearance.BorderSize = 1;
            return btn;
        }

        private static Image LoadEmbeddedImage(string name)
        {
            try
            {
                using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream(name))
                {
                    if (s == null) return null;
                    using (var ms = new MemoryStream())
                    {
                        s.CopyTo(ms);
                        return Image.FromStream(new MemoryStream(ms.ToArray()));
                    }
                }
            }
            catch
            {
                return null;
            }
        }

        private void StartChiptune()
        {
            try
            {
                using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("keygen_music.wav"))
                {
                    if (s == null) return;
                    _musicStream = new MemoryStream();
                    s.CopyTo(_musicStream);
                    _musicStream.Position = 0;
                    _player = new SoundPlayer(_musicStream);
                    _player.PlayLooping();
                    _isMuted = false;
                }
            }
            catch (Exception ex)
            {
                AppendLog("[AUDIO] Chiptune unavailable: " + ex.Message);
            }
        }

        private void OnMuteClick(object sender, EventArgs e)
        {
            if (_player == null) return;
            if (_isMuted)
            {
                _musicStream.Position = 0;
                _player.PlayLooping();
                _isMuted = false;
                _btnMute.Text = "MUTE ♪";
            }
            else
            {
                _player.Stop();
                _isMuted = true;
                _btnMute.Text = "PLAY ♪";
            }
        }

        private void RefreshBackupBadge()
        {
            bool hasBak = PatchEngine.HasBackup();
            _lblBackupStatus.Text = hasBak ? "[BACKUP: READY]" : "[STOCK / NO BACKUP]";
            _lblBackupStatus.ForeColor = hasBak ? Color.FromArgb(110, 255, 140) : Color.FromArgb(255, 200, 95);
        }

        private void AppendLog(string msg)
        {
            if (_txtLog.TextLength > 0) _txtLog.AppendText(Environment.NewLine);
            _txtLog.AppendText(msg);
            _txtLog.SelectionStart = _txtLog.TextLength;
            _txtLog.ScrollToCaret();
            Application.DoEvents();
        }

        private void LogStartupInfo()
        {
            AppendLog("SM75 Tekken 8 Arbiter Patcher v2.8 initialized (strict sync mode).");
            AppendLog("Config dir: " + PatchEngine.GetConfigDir());
            if (string.IsNullOrWhiteSpace(_txtGameDir.Text))
                AppendLog("[INFO] Tekken 8 Steam folder not auto-detected. Click 'Выбрать...' if installing dxgi.dll.");
            else
                AppendLog("[OK] Auto-detected Tekken 8: " + _txtGameDir.Text);

            foreach (string warn in PatchEngine.CheckVramHogs())
                AppendLog(warn);
        }

        private void OnBrowseClick(object sender, EventArgs e)
        {
            using (var dlg = new FolderBrowserDialog())
            {
                dlg.Description = "Выберите папку установки TEKKEN 8 (корень игры или Polaris\\Binaries\\Win64)";
                if (!string.IsNullOrWhiteSpace(_txtGameDir.Text) && Directory.Exists(_txtGameDir.Text))
                    dlg.SelectedPath = _txtGameDir.Text;

                if (dlg.ShowDialog(this) == DialogResult.OK)
                {
                    _txtGameDir.Text = dlg.SelectedPath;
                    string resolved = PatchEngine.ResolveWin64Dir(dlg.SelectedPath);
                    if (resolved != null)
                        AppendLog("[OK] Found Polaris-Win64-Shipping.exe in: " + resolved);
                    else
                        AppendLog("[WARN] Polaris-Win64-Shipping.exe not found inside selected folder!");
                }
            }
        }

        private void SetButtonsEnabled(bool enabled)
        {
            _btnPatch.Enabled = enabled;
            _btnRestore.Enabled = enabled;
            _btnBrowse.Enabled = enabled;
            _btnVram.Enabled = enabled;
            Cursor = enabled ? Cursors.Default : Cursors.WaitCursor;
            Application.DoEvents();
        }

        private void OnPatchClick(object sender, EventArgs e)
        {
            if (!_chkEngineIni.Checked && !_chkNvapiDrs.Checked && !_chkGameUser4K.Checked && !_chkDxgiProxy.Checked)
            {
                MessageBox.Show(this, "Выберите хотя бы одну опцию для патча.", "SM75 Patcher", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }

            SetButtonsEnabled(false);
            try
            {
                var opts = new PatchOptions
                {
                    GamePath = _txtGameDir.Text,
                    PatchEngineIni = _chkEngineIni.Checked,
                    PatchNvapiDrs = _chkNvapiDrs.Checked,
                    PatchGameUserSettings4K = _chkGameUser4K.Checked,
                    DeployDxgiProxy = _chkDxgiProxy.Checked,
                    StreamingPoolMb = PatchEngine.RecommendedPoolMb(_gpu.VramMiB)
                };

                PatchEngine.ApplyPatchSync(opts, AppendLog);
                RefreshBackupBadge();
                MessageBox.Show(this, "Патч успешно применён!\nОригинальный бэкап сохранён. Для полного отката нажмите RESTORE.", "SM75 Patcher", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception ex)
            {
                AppendLog("[ERROR] " + ex.Message);
                MessageBox.Show(this, "Ошибка при применении патча:\n" + ex.Message, "SM75 Patcher", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            finally
            {
                SetButtonsEnabled(true);
            }
        }

        private void OnRestoreClick(object sender, EventArgs e)
        {
            DialogResult confirm = MessageBox.Show(
                this,
                "Откатить все изменения (Engine.ini, GameUserSettings.ini, профиль NVIDIA DRS и dxgi.dll) к исходному состоянию?",
                "SM75 Patcher - RESTORE",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Question);

            if (confirm != DialogResult.Yes) return;

            SetButtonsEnabled(false);
            try
            {
                PatchEngine.RestorePatchSync(_txtGameDir.Text, AppendLog);
                RefreshBackupBadge();
                MessageBox.Show(this, "Полный откат выполнен! Все файлы и настройки драйвера восстановлены.", "SM75 Patcher", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception ex)
            {
                AppendLog("[ERROR] " + ex.Message);
                MessageBox.Show(this, "Ошибка при откате:\n" + ex.Message, "SM75 Patcher", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            finally
            {
                SetButtonsEnabled(true);
            }
        }

        private void OnVramCheckClick(object sender, EventArgs e)
        {
            AppendLog("--- VRAM / Overlay Check ---");
            AppendLog(string.Format("Primary GPU: {0} ({1} MiB, NVIDIA={2}, Turing={3})", _gpu.Name, _gpu.VramMiB, _gpu.IsNvidia, _gpu.IsTuringSm75Likely));
            List<string> hogs = PatchEngine.CheckVramHogs();
            if (hogs.Count == 0)
                AppendLog("[OK] No heavy VRAM hogs or NVIDIA Overlay.exe detected.");
            else
                foreach (string h in hogs) AppendLog(h);

            if (_gpu.IsNvidia)
            {
                try
                {
                    using (var drs = new NvApiDrs())
                    {
                        AppendLog(drs.InspectSummary(NvApiDrs.DefaultExeName));
                    }
                }
                catch (Exception ex)
                {
                    AppendLog("[INFO] NVAPI DRS inspect: " + ex.Message);
                }
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            _marqueeTimer.Stop();
            if (_player != null)
            {
                try { _player.Stop(); _player.Dispose(); } catch { }
            }
            if (_musicStream != null)
            {
                try { _musicStream.Dispose(); } catch { }
            }
            base.OnFormClosing(e);
        }

        private static int RunSelfTest()
        {
            var sb = new StringBuilder();
            Action<string> log = s => sb.AppendLine(s);

            GpuInfo gpu = PatchEngine.DetectPrimaryGpu();
            log(string.Format("[TEST] GPU: {0} | VRAM={1} MiB | NV={2} | Turing={3} | RecPool={4}",
                gpu.Name, gpu.VramMiB, gpu.IsNvidia, gpu.IsTuringSm75Likely, PatchEngine.RecommendedPoolMb(gpu.VramMiB)));
            log("[TEST] AutoDetectGameDir: " + PatchEngine.AutoDetectGameDir());

            // Test NVAPI DRS read-only inspect (no writes!)
            if (gpu.IsNvidia)
            {
                using (var drs = new NvApiDrs())
                {
                    log("[TEST] " + drs.InspectSummary(NvApiDrs.DefaultExeName));
                }
            }

            // Test synchronous sandboxed Backup -> Patch -> Verify -> Restore (INI + embedded dxgi.dll)
            string tmpRoot = Path.Combine(Path.GetTempPath(), "sm75_patcher_selftest_" + Guid.NewGuid().ToString("N"));
            string tmpCfg = Path.Combine(tmpRoot, "cfg");
            string tmpWin64 = Path.Combine(tmpRoot, "game", "Polaris", "Binaries", "Win64");
            Directory.CreateDirectory(tmpCfg);
            Directory.CreateDirectory(tmpWin64);
            File.WriteAllText(Path.Combine(tmpWin64, PatchEngine.ShippingExe), "DUMMY");
            string origEngine = "[Core.System]\r\nPaths=../../../Engine/Content\r\n";
            File.WriteAllText(Path.Combine(tmpCfg, "Engine.ini"), origEngine, new UTF8Encoding(false));

            try
            {
                var opts = new PatchOptions
                {
                    GamePath = Path.Combine(tmpRoot, "game"),
                    PatchEngineIni = true,
                    PatchNvapiDrs = false, // don't mutate real driver in self-test
                    PatchGameUserSettings4K = true,
                    DeployDxgiProxy = true,
                    StreamingPoolMb = 3072
                };
                PatchEngine.ApplyPatchSync(opts, log, tmpCfg);

                string patchedEngine = File.ReadAllText(Path.Combine(tmpCfg, "Engine.ini"));
                if (!patchedEngine.Contains("r.Streaming.PoolSize=3072") || !patchedEngine.Contains("[Core.System]"))
                    throw new Exception("Engine.ini merge verification failed!");
                if (!File.Exists(Path.Combine(tmpWin64, "dxgi.dll")))
                    throw new Exception("dxgi.dll deployment failed!");

                PatchEngine.RestorePatchSync(opts.GamePath, log, tmpCfg);

                string restoredEngine = File.ReadAllText(Path.Combine(tmpCfg, "Engine.ini"));
                if (restoredEngine != origEngine)
                    throw new Exception("Engine.ini restore mismatch!");
                if (File.Exists(Path.Combine(tmpWin64, "dxgi.dll")))
                    throw new Exception("dxgi.dll was not removed on restore!");
                if (File.Exists(Path.Combine(tmpCfg, "GameUserSettings.ini")))
                    throw new Exception("GameUserSettings.ini absent-marker restore failed!");

                log("[TEST] ALL SELF-TESTS PASSED 100%!");
                File.WriteAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "selftest_result.txt"), sb.ToString(), Encoding.UTF8);
                return 0;
            }
            catch (Exception ex)
            {
                log("[TEST FAIL] " + ex);
                File.WriteAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "selftest_result.txt"), sb.ToString(), Encoding.UTF8);
                return 1;
            }
            finally
            {
                try { Directory.Delete(tmpRoot, true); } catch { }
            }
        }

        [STAThread]
        public static int Main(string[] args)
        {
            if (args != null && args.Length > 0)
            {
                if (string.Equals(args[0], "--self-test", StringComparison.OrdinalIgnoreCase))
                    return RunSelfTest();

                if (string.Equals(args[0], "--cli-patch", StringComparison.OrdinalIgnoreCase))
                {
                    string gdir = args.Length >= 2 ? args[1] : PatchEngine.AutoDetectGameDir();
                    string logOut = args.Length >= 3 ? args[2] : Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "cli_patch.log");
                    var sb = new StringBuilder();
                    try
                    {
                        GpuInfo gpu = PatchEngine.DetectPrimaryGpu();
                        var opts = new PatchOptions
                        {
                            GamePath = gdir,
                            PatchEngineIni = true,
                            PatchNvapiDrs = gpu.IsNvidia,
                            PatchGameUserSettings4K = true,
                            DeployDxgiProxy = !string.IsNullOrWhiteSpace(PatchEngine.ResolveWin64Dir(gdir)),
                            StreamingPoolMb = PatchEngine.RecommendedPoolMb(gpu.VramMiB)
                        };
                        PatchEngine.ApplyPatchSync(opts, s => sb.AppendLine(s));
                        File.WriteAllText(logOut, sb.ToString(), Encoding.UTF8);
                        return 0;
                    }
                    catch (Exception ex)
                    {
                        sb.AppendLine("[ERROR] " + ex);
                        File.WriteAllText(logOut, sb.ToString(), Encoding.UTF8);
                        return 1;
                    }
                }

                if (string.Equals(args[0], "--cli-restore", StringComparison.OrdinalIgnoreCase))
                {
                    string gdir = args.Length >= 2 ? args[1] : PatchEngine.AutoDetectGameDir();
                    string logOut = args.Length >= 3 ? args[2] : Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "cli_restore.log");
                    var sb = new StringBuilder();
                    try
                    {
                        PatchEngine.RestorePatchSync(gdir, s => sb.AppendLine(s));
                        File.WriteAllText(logOut, sb.ToString(), Encoding.UTF8);
                        return 0;
                    }
                    catch (Exception ex)
                    {
                        sb.AppendLine("[ERROR] " + ex);
                        File.WriteAllText(logOut, sb.ToString(), Encoding.UTF8);
                        return 1;
                    }
                }
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            if (args != null && args.Length >= 2 && string.Equals(args[0], "--screenshot", StringComparison.OrdinalIgnoreCase))
            {
                using (var form = new MainForm())
                {
                    if (form._player != null) { try { form._player.Stop(); } catch { } }
                    form.StartPosition = FormStartPosition.Manual;
                    form.Location = new Point(-2000, -2000);
                    form.Show();
                    // Advance scroller to a nice visible position
                    for (int i = 0; i < 220; i++) form._bannerPanel.TickMarquee();
                    Application.DoEvents();
                    using (var bmp = new Bitmap(form.Width, form.Height))
                    {
                        form.DrawToBitmap(bmp, new Rectangle(0, 0, form.Width, form.Height));
                        bmp.Save(args[1], System.Drawing.Imaging.ImageFormat.Png);
                    }
                    form.Close();
                }
                return 0;
            }

            Application.Run(new MainForm());
            return 0;
        }
    }
}
