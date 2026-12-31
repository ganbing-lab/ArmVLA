param([switch]$IfNeeded)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'output\launcher'
$localExe = Join-Path $root 'SymArm.exe'
if ($IfNeeded -and (Test-Path -LiteralPath $localExe -PathType Leaf)) {
    $built = (Get-Item -LiteralPath $localExe).LastWriteTimeUtc
    $sources = 'Bootstrap.cs', 'Launcher.cs', 'update.py', 'build.ps1' | ForEach-Object {
        Get-Item -LiteralPath (Join-Path $PSScriptRoot $_)
    }
    if (!($sources | Where-Object { $_.LastWriteTimeUtc -gt $built })) { return }
}
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
New-Item -ItemType Directory -Path $out -Force | Out-Null
$exe = Join-Path $out 'SymArm.exe'
& $compiler /nologo /target:winexe /platform:x64 /optimize+ /warnaserror+ /codepage:65001 `
    /reference:System.Windows.Forms.dll /reference:System.Drawing.dll /reference:System.IO.Compression.dll `
    "/resource:$PSScriptRoot\update.py,update.py" "/out:$exe" "$PSScriptRoot\Bootstrap.cs" "$PSScriptRoot\Launcher.cs"
if ($LASTEXITCODE -ne 0) { throw 'Launcher build failed.' }
Copy-Item -LiteralPath $exe -Destination $localExe -Force
if (!$IfNeeded) { Get-FileHash -LiteralPath $localExe, $exe }
