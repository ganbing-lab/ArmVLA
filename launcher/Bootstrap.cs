using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

// Keep this part independent of Python, Git, PowerShell and any machine-wide uv.
internal sealed class Bootstrap
{
    const string Url = "https://github.com/astral-sh/uv/releases/download/0.12.0/uv-x86_64-pc-windows-msvc.zip";
    const string ZipHash = "68200E25DE594DF92387186BBFB9D9DF606EC1D87EFAA0AE0C7F690970E53DB6";
    const string UvHash = "268CD62B99395EB53825795518E067E4B27EC4B445175DF343824689F307C807";
    readonly string home;
    readonly string uv;
    readonly string python;
    public readonly bool Source;
    readonly bool offline;
    readonly bool check;
    readonly object logLock = new object();
    public readonly string LogPath;
    public bool Repair;
    public Action<string> Download = delegate { };
    public Action<int, string, string> Progress = delegate { };

    public Bootstrap(string folder, bool source, bool offlineMode, bool verify)
    {
        home = folder;
        Source = source;
        offline = offlineMode;
        check = verify;
        uv = Path.Combine(home, @"tools\uv.exe");
        string project = Path.Combine(Directory.GetParent(home).FullName, @".venv\Scripts\python.exe");
        // A moved project's venv can still point to the previous folder.
        string bundled = Path.Combine(home, @"python\cpython-3.11.15-windows-x86_64-none\python.exe");
        python = source && !File.Exists(bundled) && File.Exists(project) ? project : bundled;
        LogPath = Path.Combine(home, "launcher.log");
    }

    public void Log(string message)
    {
        lock (logLock)
        {
            try { File.AppendAllText(LogPath, DateTime.Now.ToString("HH:mm:ss ") + message + Environment.NewLine); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    public void Cancel()
    {
        File.WriteAllText(Path.Combine(home, "cancel"), "");
    }

    static string Hash(Stream stream)
    {
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "");
    }

    void InstallUv()
    {
        if (File.Exists(uv))
        {
            using (var file = File.OpenRead(uv))
                if (Hash(file) == UvHash) return;
        }
        if (offline && !File.Exists(uv) && File.Exists(python)) return;
        if (offline) throw new IOException("未找到完整的 uv，请联网启动一次。");
        Progress(6, "正在下载环境管理器", "uv 0.12.0  ·  首次安装需要联网");
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        var request = (HttpWebRequest)WebRequest.Create(Url);
        request.UserAgent = "SymArm-Launcher";
        request.Timeout = 30000;
        request.ReadWriteTimeout = 30000;
        using (var data = new MemoryStream())
        {
            using (var response = request.GetResponse())
            using (var input = response.GetResponseStream())
            {
                var buffer = new byte[65536];
                int count;
                long next = 0;
                while ((count = input.Read(buffer, 0, buffer.Length)) > 0)
                {
                    if (File.Exists(Path.Combine(home, "cancel"))) throw new OperationCanceledException();
                    data.Write(buffer, 0, count);
                    if (data.Length > 32 * 1024 * 1024) throw new InvalidDataException("uv 下载包过大");
                    if (data.Length >= next && response.ContentLength > 0)
                    {
                        next = data.Length + 262144;
                        Progress(6 + (int)(14 * data.Length / response.ContentLength),
                                 "正在下载环境管理器", String.Format("uv 0.12.0  ·  {0:F1} MB", data.Length / 1048576.0));
                    }
                }
            }
            data.Position = 0;
            if (Hash(data) != ZipHash) throw new InvalidDataException("uv 下载校验失败，请重试。");
            data.Position = 0;
            using (var zip = new ZipArchive(data, ZipArchiveMode.Read))
            using (var input = zip.GetEntry("uv.exe").Open())
            using (var file = File.Create(uv + ".tmp"))
            {
                input.CopyTo(file);
                file.Position = 0;
                if (Hash(file) != UvHash) throw new InvalidDataException("uv 文件校验失败。");
            }
        }
        if (File.Exists(uv)) File.Replace(uv + ".tmp", uv, null);
        else File.Move(uv + ".tmp", uv);
    }

    void Output(object sender, DataReceivedEventArgs line)
    {
        if (line.Data == null) return;
        Log(line.Data);
        if (line.Data.StartsWith("Downloading "))
            Download(line.Data.Substring("Downloading ".Length));
        if (!line.Data.StartsWith("@")) return;
        string[] fields = line.Data.Substring(1).Split(new[] { '|' }, 3);
        int percent;
        if (fields.Length == 3 && Int32.TryParse(fields[0], out percent) && percent >= 0 && percent <= 100)
            Progress(percent, fields[1], fields[2]);
    }

    int Run(string file, string args, bool script)
    {
        var start = new ProcessStartInfo(file, args) {
            WorkingDirectory = home, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true, RedirectStandardInput = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        var env = start.EnvironmentVariables;
        foreach (string key in env.Keys.Cast<string>().ToArray())
            if (key.StartsWith("UV_", StringComparison.OrdinalIgnoreCase) ||
                key.StartsWith("PYTHON", StringComparison.OrdinalIgnoreCase) ||
                key == "VIRTUAL_ENV" || key == "TCL_LIBRARY" || key == "TK_LIBRARY")
                env.Remove(key);
        env["UV_CACHE_DIR"] = Path.Combine(home, "cache");
        env["UV_PYTHON_INSTALL_DIR"] = Path.Combine(home, "python");
        string temp = Directory.CreateDirectory(Path.Combine(home, "tmp")).FullName;
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = temp;
        env["UV_PYTHON_BIN_DIR"] = Path.GetDirectoryName(uv);
        env["UV_HTTP_TIMEOUT"] = "45";
        if (script) env["SYMARM_LAUNCHER"] = Assembly.GetExecutingAssembly().Location;
        env["PYTHONUTF8"] = "1";
        env["PYTHONNOUSERSITE"] = "1";
        env["PYTHONDONTWRITEBYTECODE"] = "1";
        env["PATH"] = Path.GetDirectoryName(uv) + ";" + env["PATH"];
        using (var process = new Process { StartInfo = start })
        {
            process.OutputDataReceived += Output;
            process.ErrorDataReceived += Output;
            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            if (script)
                using (var data = Assembly.GetExecutingAssembly().GetManifestResourceStream("update.py"))
                    data.CopyTo(process.StandardInput.BaseStream);
            process.StandardInput.Close();
            process.WaitForExit();
            return process.ExitCode;
        }
    }

    public int Start()
    {
        var cancel = Path.Combine(home, "cancel");
        File.Delete(cancel);
        if (File.Exists(LogPath) && new FileInfo(LogPath).Length > 1024 * 1024)
            File.WriteAllText(LogPath, "");
        Log(DateTime.Now.ToString("yyyy-MM-dd") + "  SymArm" + (offline ? " offline" : "") + (check ? " check" : ""));
        Directory.CreateDirectory(Path.GetDirectoryName(uv));
        Progress(3, "正在检查运行环境", "首次启动将自动安装 Python 和依赖");
        Log((Source ? "Source: " : "Portable: ") + home);
        bool useOffline = offline;
        try { InstallUv(); }
        catch (WebException)
        {
            if (File.Exists(uv) || !File.Exists(python)) throw;
            Log("uv 暂时无法下载，尝试启动已安装的本地版本。");
            useOffline = true;
        }
        if (File.Exists(cancel)) return 0;
        if (!File.Exists(python))
        {
            if (offline) throw new IOException("尚未安装 Python，请联网启动一次。");
            Progress(23, "正在安装 Python", "Python 3.11  ·  仅供 SymArm 使用");
            if (Run(uv, "python install --no-config --no-bin --no-registry 3.11.15", false) != 0 || !File.Exists(python))
                throw new IOException("Python 安装失败，请检查网络和剩余磁盘空间。");
        }
        if (File.Exists(cancel)) return 0;
        var args = "-I -S -B -u -X utf8 -" + (Source ? " --source" : "")
            + (useOffline ? " --offline" : Repair ? " --repair" : "")
            + (check ? " --check" : "");
        int code = Run(python, args, true);
        Log("Exit " + code);
        return code;
    }
}
