@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\MSBuild.exe" launcher\SymArm.proj /nologo /verbosity:quiet
exit /b %errorlevel%
