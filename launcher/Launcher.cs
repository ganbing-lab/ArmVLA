using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: AssemblyTitle("SymArm 灵臂共生")]
[assembly: AssemblyProduct("SymArm Launcher")]
[assembly: AssemblyVersion("1.0.0.0")]

internal sealed class Launcher : Form
{
    static readonly Color Ink = Color.FromArgb(20, 43, 64);
    static readonly Color Teal = Color.FromArgb(8, 123, 114);
    readonly Label title = new Label(), detail = new Label(), percent = new Label();
    readonly Panel track = new Panel(), fill = new Panel();
    readonly Button action = new Button();
    readonly Bootstrap boot;
    bool busy, closing, opening;

    public Launcher(Bootstrap bootstrap)
    {
        boot = bootstrap;
        Text = boot.Source ? "SymArm 启动器 · 本地项目" : "SymArm 启动器 · 独立安装";
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(504, 260);
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        BackColor = Color.White;
        ForeColor = Ink;
        Font = new Font("Microsoft YaHei UI", 10);
        var band = new Panel { Dock = DockStyle.Top, Height = 76, BackColor = Ink };
        band.Paint += DrawMark;
        band.Controls.Add(new Label { Text = "SymArm", Font = new Font("Segoe UI", 21, FontStyle.Bold),
            ForeColor = Color.White, AutoSize = true, Location = new Point(78, 15) });
        band.Controls.Add(new Label { Text = "灵臂共生   /   工作台", Font = Font, AutoSize = true,
            ForeColor = Color.FromArgb(154, 219, 212), Location = new Point(291, 29) });
        title.SetBounds(26, 98, 395, 30);
        title.Font = new Font(Font.FontFamily, 13, FontStyle.Bold);
        detail.SetBounds(27, 132, 450, 24);
        detail.ForeColor = Color.FromArgb(65, 89, 108);
        detail.AutoEllipsis = true;
        percent.SetBounds(414, 100, 63, 25);
        percent.TextAlign = ContentAlignment.MiddleRight;
        percent.ForeColor = Teal;
        track.SetBounds(30, 168, 444, 6);
        track.BackColor = Color.FromArgb(225, 237, 240);
        fill.BackColor = Teal;
        fill.Dock = DockStyle.Left;
        fill.Width = 0;
        track.Controls.Add(fill);
        var log = new LinkLabel { Text = "查看日志", AutoSize = true, LinkColor = Teal,
            VisitedLinkColor = Teal, LinkBehavior = LinkBehavior.HoverUnderline, Location = new Point(27, 210) };
        log.LinkClicked += delegate {
            if (File.Exists(boot.LogPath)) Process.Start(Path.Combine(Environment.SystemDirectory, "notepad.exe"),
                                                         "\"" + boot.LogPath + "\"");
        };
        var folder = new LinkLabel { Text = boot.Source ? "项目目录" : "安装目录", AutoSize = true, LinkColor = Teal,
            VisitedLinkColor = Teal, LinkBehavior = LinkBehavior.HoverUnderline, Location = new Point(113, 210) };
        folder.LinkClicked += delegate { Process.Start(AppDomain.CurrentDomain.BaseDirectory); };
        action.SetBounds(384, 201, 90, 36);
        action.FlatStyle = FlatStyle.Flat;
        action.FlatAppearance.BorderSize = 0;
        action.BackColor = Teal;
        action.ForeColor = Color.White;
        action.Cursor = Cursors.Hand;
        action.Click += delegate {
            if (busy) Close();
            else { boot.Repair = true; Begin(); }
        };
        Controls.AddRange(new Control[] { band, title, detail, percent, track, log, folder, action });
        boot.Progress = (n, text, note) => BeginInvoke(new Action(() => ShowStep(n, text, note)));
        boot.Download = name => BeginInvoke(new Action(() => {
            if (!closing && !opening) detail.Text = "正在下载  ·  " + name;
        }));
        Shown += delegate { Begin(); };
        FormClosing += delegate(object sender, FormClosingEventArgs e) {
            if (!busy || e.CloseReason != CloseReason.UserClosing) return;
            e.Cancel = true;
            if (closing || opening) return;
            closing = true;
            action.Enabled = false;
            title.Text = "正在安全退出";
            detail.Text = "当前安装步骤结束后将自动关闭";
            boot.Cancel();
        };
    }

    static void DrawMark(object sender, PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        var points = new[] { new Point(30, 51), new Point(46, 23), new Point(62, 37) };
        using (var stroke = new Pen(Color.FromArgb(108, 225, 208), 4))
        using (var inner = new SolidBrush(Ink))
        {
            g.DrawLines(stroke, points);
            foreach (var point in points)
            {
                var bounds = new Rectangle(point.X - 5, point.Y - 5, 10, 10);
                g.FillEllipse(inner, bounds);
                g.DrawEllipse(stroke, bounds);
            }
        }
    }

    void ShowStep(int n, string text, string note)
    {
        if (closing) return;
        title.Text = text;
        detail.Text = note;
        percent.Text = n + "%";
        fill.Width = track.Width * n / 100;
        opening = n >= 97;
        action.Enabled = !opening;
        if (n == 100) Hide();
    }

    async void Begin()
    {
        busy = true;
        opening = false;
        action.Enabled = true;
        action.Text = "取消";
        string error = "请检查网络和磁盘空间，或查看日志了解详情。";
        int code = 1;
        try { code = await Task.Run(() => boot.Start()); }
        catch (OperationCanceledException) { code = 0; }
        catch (Exception ex) { boot.Log(ex.ToString()); error = ex.Message; }
        busy = false;
        Environment.ExitCode = code;
        if (code == 0 || closing) { Close(); return; }
        ShowStep(0, "启动未完成", error);
        percent.Text = "";
        action.Text = "修复重试";
        Show();
        Activate();
    }

    [STAThread]
    static int Main(string[] args)
    {
        bool check = args.Contains("--check");
        try
        {
            // Always use the executable's own directory, even when started from a shortcut.
            string root = AppDomain.CurrentDomain.BaseDirectory;
            if (String.Equals(Path.GetPathRoot(root), @"C:\", StringComparison.OrdinalIgnoreCase))
                throw new IOException("请将 SymArm.exe 或整个项目移至非 C 盘的可写目录后再启动。");
            bool source = File.Exists(Path.Combine(root, @"collect\ui\workbench.py")) ||
                          File.Exists(Path.Combine(root, @"launcher\update.py"));
            if (source && (!File.Exists(Path.Combine(root, @"collect\ui\workbench.py")) ||
                           !File.Exists(Path.Combine(root, "pyproject.toml")) ||
                           !File.Exists(Path.Combine(root, "uv.lock"))))
                throw new IOException("本地项目文件不完整，请检查工作台源码、pyproject.toml 和 uv.lock。");
            string home = Path.Combine(root, ".symarm");
            if ((Directory.CreateDirectory(home).Attributes & FileAttributes.ReparsePoint) != 0)
                throw new IOException("运行目录 .symarm 不能是链接。");
            FileStream gate;
            try { gate = File.Open(Path.Combine(home, "launcher.lock"), FileMode.OpenOrCreate,
                                   FileAccess.ReadWrite, FileShare.None); }
            catch (IOException ex)
            {
                if ((ex.HResult & 0xffff) != 32 && (ex.HResult & 0xffff) != 33) throw;
                if (!check) MessageBox.Show("工作台或启动器已在运行。请先关闭已有窗口。", "SymArm");
                return 2;
            }
            using (gate)
            {
                var boot = new Bootstrap(home, source, args.Contains("--offline"), check) { Repair = args.Contains("--repair") };
                if (check)
                {
                    try { return boot.Start(); }
                    catch (Exception ex) { boot.Log(ex.ToString()); return 1; }
                }
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new Launcher(boot));
                return Environment.ExitCode;
            }
        }
        catch (Exception ex)
        {
            if (!check) MessageBox.Show(ex.Message, "SymArm 启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
