# RVAU Windows bootstrap. Do NOT paste this file into a console line by line;
# run it as a file (or just double-click setup_windows.cmd in the RVAU folder):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -InstallPrereqs
# Installed automatically when missing:
#   * Python 3.12 (Python install manager "py install 3.12", or winget)
#   * FFmpeg *shared* build (winget Gyan.FFmpeg.Shared), added to your user PATH
# -InstallPrereqs also installs Git with winget.
param(
    [switch]$InstallPrereqs,
    [ValidateSet("auto", "cuda", "cpu")][string]$Accelerator = "auto",
    [switch]$Dev
)
# "Continue", not "Stop": Windows PowerShell 5.1 turns anything a program
# prints on stderr into an error record, and "Stop" would abort on harmless
# messages (that is what broke on "py -3.12" before). Exit codes are checked
# explicitly instead.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHON_MANAGER_CONFIRM = "false"   # Python install manager: no y/n prompts

# winget refuses to touch per-user packages (like FFmpeg) from an elevated
# window, and per-user installs made as Administrator end up in the wrong place.
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
           ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($isAdmin) {
    Write-Host "Note: this window is running as Administrator. That is not needed, and winget" -ForegroundColor Yellow
    Write-Host "cannot install per-user packages from here. If anything fails below, close this" -ForegroundColor Yellow
    Write-Host "window and double-click setup_windows.cmd normally (not 'Run as administrator')." -ForegroundColor Yellow
}

function Test-Cmd($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}

# True if "py -<ver>" starts a 64-bit Python. Never throws, prints nothing.
function Test-PyVersion($ver) {
    if (-not (Test-Cmd py)) { return $false }
    try {
        & py "-$ver" -c "import sys; sys.exit(0 if sys.maxsize > 2**32 else 3)" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

# True if "python" on PATH is a 64-bit 3.11-3.13 (not the Microsoft Store stub).
function Test-PathPython {
    if (-not (Test-Cmd python)) { return $false }
    try {
        & python -c "import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) and sys.maxsize > 2**32 else 3)" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

# Returns the command to run Python as a string array, e.g. "py","-3.12".
# The leading comma stops PowerShell from unrolling a one-element array.
function Find-Python {
    foreach ($v in @("3.12", "3.11", "3.13")) {
        if (Test-PyVersion $v) { return ,@("py", "-$v") }
    }
    if (Test-PathPython) { return ,@("python") }
    return $null
}

if ($InstallPrereqs) {
    if (-not (Test-Cmd winget)) { throw "winget not found. Install 'App Installer' from the Microsoft Store." }
    winget install --id Git.Git -e --accept-source-agreements --accept-package-agreements
    Refresh-Path
}

$py = Find-Python
if (-not $py -and (Test-Cmd py)) {
    # New Python install manager: "py install 3.12". (The old launcher does not
    # know this command; it just fails and we fall through to winget.)
    Write-Host "Python 3.12 is not installed. Installing it with 'py install 3.12'..." -ForegroundColor Cyan
    & py install 3.12
    Refresh-Path
    $py = Find-Python
}
if (-not $py -and (Test-Cmd winget)) {
    Write-Host "Installing Python 3.12 with winget..." -ForegroundColor Cyan
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
    Refresh-Path
    $py = Find-Python
}
if (-not $py) {
    Write-Host ""
    Write-Host "Could not find or install 64-bit Python 3.12." -ForegroundColor Red
    Write-Host "Install it from https://www.python.org/downloads/ (or run: py install 3.12)," -ForegroundColor Red
    Write-Host "then double-click setup_windows.cmd again." -ForegroundColor Red
    exit 1
}
Write-Host ("Using Python: " + ($py -join " ")) -ForegroundColor Green

# ---------------------------------------------------------------- FFmpeg (shared)
# A folder counts only if it has ffmpeg.exe AND the avcodec-*.dll libraries
# (the common "essentials" build has no DLLs, and torchcodec/pyannote need them).
function Test-FFmpegSharedDir($d) {
    if (-not $d) { return $false }
    if (-not (Test-Path (Join-Path $d "ffmpeg.exe"))) { return $false }
    return [bool](Get-ChildItem -Path $d -Filter "avcodec-*.dll" -ErrorAction SilentlyContinue)
}

function Find-FFmpegShared {
    $dirs = @()
    $cmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($cmd) { $dirs += (Split-Path -Parent $cmd.Source) }
    $pkgs = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    if (Test-Path $pkgs) {
        Get-ChildItem -Path $pkgs -Directory -Filter "Gyan.FFmpeg.Shared_*" -ErrorAction SilentlyContinue |
            ForEach-Object { Get-ChildItem -Path $_.FullName -Directory -ErrorAction SilentlyContinue } |
            ForEach-Object { $dirs += (Join-Path $_.FullName "bin") }
    }
    foreach ($d in $dirs) {
        if (Test-FFmpegSharedDir $d) { return $d }
    }
    return $null
}

function Add-UserPath($dir) {
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $user) { $user = "" }
    $parts = $user.Split(";") | Where-Object { $_ -ne "" }
    if ($parts -notcontains $dir) {
        [Environment]::SetEnvironmentVariable("Path", (@($dir) + $parts) -join ";", "User")
        Write-Host "Added $dir to your PATH." -ForegroundColor Green
    }
    $env:Path = "$dir;$env:Path"
}

$ff = Find-FFmpegShared
if (-not $ff) {
    if (Test-Cmd winget) {
        Write-Host "Installing FFmpeg (shared build) with winget..." -ForegroundColor Cyan
        winget install --id Gyan.FFmpeg.Shared -e --accept-source-agreements --accept-package-agreements
        Refresh-Path
        $ff = Find-FFmpegShared
        if (-not $ff -and $isAdmin) {
            Write-Host "winget could not install FFmpeg from an Administrator window." -ForegroundColor Yellow
        }
    } else {
        Write-Host "winget not found, so FFmpeg cannot be installed automatically." -ForegroundColor Yellow
    }
}
if ($ff) {
    Add-UserPath $ff
    Write-Host "Using FFmpeg: $ff" -ForegroundColor Green
} else {
    Write-Host "FFmpeg (shared build) is still missing. Install it with:" -ForegroundColor Yellow
    Write-Host "  winget install --id Gyan.FFmpeg.Shared -e" -ForegroundColor Yellow
}

$argsList = @("setup_env.py", "--accelerator", $Accelerator)
if ($Dev) { $argsList += "--dev" }
$exe = $py[0]
$fullArgs = @()
if ($py.Length -gt 1) { $fullArgs += $py[1..($py.Length - 1)] }
$fullArgs += $argsList
& $exe @fullArgs
$code = $LASTEXITCODE
switch ($code) {
    0 { Write-Host "`nRVAU environment ready. Double-click RVAU.cmd to start." -ForegroundColor Green }
    2 { Write-Host "`nRVAU environment installed with warnings (see above). Double-click RVAU.cmd to start." -ForegroundColor Yellow }
    default { Write-Host "`nSetup reported blocking problems (exit $code)." -ForegroundColor Red }
}
Write-Host "Re-run the check any time with: .\.venv\Scripts\python -m rvau.system.doctor --latency-test"
exit $code
