param([switch]$IfNeeded)
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\build.cmd"
if ($LASTEXITCODE) { throw 'Launcher build failed.' }
if (!$IfNeeded) {
    $root = Split-Path -Parent $PSScriptRoot
    Get-FileHash -LiteralPath "$root\SymArm.exe", "$root\output\launcher\SymArm.exe"
}
