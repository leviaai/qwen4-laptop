# qwen4 installer for Windows 10 (1903 or newer) and 11, x64. In PowerShell:
#
#   irm https://raw.githubusercontent.com/leviaai/qwen4-laptop/main/install.ps1 | iex
#
# 1. checks the CPU (AVX2 + FMA + F16C, via the engine's own doctor), RAM (8 GB+), free disk and
#    whether the model drive is an SSD
# 2. downloads the engine and the repack tools from GitHub Releases, SHA-256 checked
# 3. downloads the Unsloth UD-Q4_K_M GGUF (~36 GB, resumable: run the installer again after a stop) and
#    repacks it for the engine with tools/repack.py (needs Python 3)
# 4. runs `qwen4 doctor`, adds qwen4 to your PATH and prints the command to start chatting
#
# The download can go to another drive, such as a USB disk, with -DownloadDir (or QWEN4_DOWNLOAD):
# only the 35 GB model has to be on the SSD.
#
# Options when run as a file (powershell -ExecutionPolicy Bypass -File install.ps1 -KeepGguf), or the same
# settings as environment variables when piped into iex:
#   -InstallDir DIR    QWEN4_HOME      install folder (default %LOCALAPPDATA%\qwen4): bin\qwen4.exe, model\
#   -DownloadDir DIR   QWEN4_DOWNLOAD  where the GGUF is downloaded (default INSTALLDIR\gguf)
#   -Version TAG       QWEN4_VERSION   release tag (default below)
#   -Bin FILE          QWEN4_BIN       use this local qwen4.exe instead of downloading one
#   -KeepGguf          QWEN4_KEEP_GGUF=1  keep the GGUF after a successful repack
[CmdletBinding()]
param(
    [string]$InstallDir = $env:QWEN4_HOME,
    [string]$DownloadDir = $env:QWEN4_DOWNLOAD,
    [string]$Version = $env:QWEN4_VERSION,
    [string]$Bin = $env:QWEN4_BIN,
    [switch]$KeepGguf
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with the progress bar

$Repo = if ($env:QWEN4_REPO) { $env:QWEN4_REPO } else { 'leviaai/qwen4-laptop' }
if (-not $Version) { $Version = 'v0.10.0-rc2' }
if (-not $InstallDir) { $InstallDir = Join-Path $env:LOCALAPPDATA 'qwen4' }
if (-not $DownloadDir) { $DownloadDir = Join-Path $InstallDir 'gguf' }
if ($env:QWEN4_KEEP_GGUF -eq '1') { $KeepGguf = $true }

$GgufRepo = 'unsloth/Qwen4-35B-A3B-GGUF'
# the Hugging Face commit the checksums below belong to: downloading from it instead of main keeps
# installs working when Unsloth re-uploads the files
$GgufRev = '3260a77d6f04ad2a5b227b1915b6a1d148140fad'
$GgufDir = 'UD-Q4_K_M'
$Gguf = @(
    @{ Name = 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'; Sha = 'd37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433' },
    @{ Name = 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'; Sha = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' }
)
$GgufBytes = 36.0e9
$ModelBytes = 35.0e9

function Say($m) { Write-Host $m -ForegroundColor Cyan }
function Warn($m) { Write-Host "warning: $m" -ForegroundColor Yellow }
# stops the install: caught at the end, so piping into iex does not close the window
function Die($m) { throw [System.InvalidOperationException]::new($m) }

# free bytes on the drive that holds $path (or would: the folder may not exist yet)
function FreeBytes($path) {
    $root = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($path))
    return (New-Object System.IO.DriveInfo($root)).AvailableFreeSpace
}

function DriveRoot($path) { return [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($path)).ToUpper() }

# 'SSD', 'HDD' or 'Unspecified' for the physical disk under a drive letter ('' if it cannot be told)
function MediaType($path) {
    try {
        $letter = (DriveRoot $path).Substring(0, 1)
        $disk = Get-Partition -DriveLetter $letter -ErrorAction Stop | Get-Disk -ErrorAction Stop
        $pd = Get-PhysicalDisk -ErrorAction Stop | Where-Object { $_.DeviceId -eq "$($disk.Number)" } | Select-Object -First 1
        if ($pd) { return "$($pd.MediaType)" }
    } catch { }
    return ''
}

function Sha256($file) { return (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower() }

# curl.exe ships with Windows 10 1803+; -C - resumes a partial download
function Download($url, $dest) {
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    if (-not (Test-Path $curl)) { Die "curl.exe not found (Windows 10 1803 or newer has it)" }
    & $curl -fL -C - --retry 10 --retry-delay 5 -o "$dest.part" $url
    if ($LASTEXITCODE -ne 0) {
        Die "download stopped (curl exit $LASTEXITCODE). Check the connection and free space, then run the installer again: it continues where it stopped."
    }
    Move-Item -Force -LiteralPath "$dest.part" -Destination $dest
}

# a real Python 3: not the Microsoft Store placeholder that only opens the Store
function FindPython {
    foreach ($c in @(@('py', '-3'), @('python'), @('python3'))) {
        $exe = Get-Command $c[0] -ErrorAction SilentlyContinue
        if (-not $exe) { continue }
        $rest = @($c | Select-Object -Skip 1)
        try {
            $v = & $exe.Source @rest -c "import sys; print(sys.version_info[0])" 2>$null
            if ("$v".Trim() -eq '3') { return , (@($exe.Source) + $rest) }
        } catch { }
    }
    return $null
}

function Install-Qwen4 {
# ------------------------------------------------------------------ 1. machine checks
Say "Checking this machine"
if (-not [Environment]::Is64BitOperatingSystem) { Die "qwen4 needs 64-bit Windows" }
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { Die "qwen4 needs an x86-64 CPU (this is $env:PROCESSOR_ARCHITECTURE)" }
$build = [Environment]::OSVersion.Version.Build
if ($build -lt 18362) { Die "qwen4 needs Windows 10 version 1903 or newer (this is build $build)" }

$ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
Write-Host ("  RAM   {0:N1} GB" -f ($ram / 1e9))
if ($ram -lt 7.5 * 1GB) { Die "qwen4 needs at least 8 GB of RAM" }

$BinDir = Join-Path $InstallDir 'bin'
$Model = Join-Path $InstallDir 'model'
$SrcDir = Join-Path $InstallDir 'src'
New-Item -ItemType Directory -Force -Path $BinDir, $SrcDir | Out-Null
$haveModel = Test-Path (Join-Path $Model 'manifest.json')

if (-not $haveModel) {
    # peak use: the GGUF (36 GB) and the packed model (35 GB) exist together until the GGUF is deleted
    $sameDrive = (DriveRoot $InstallDir) -eq (DriveRoot $DownloadDir)
    $freeI = FreeBytes $InstallDir
    Write-Host ("  Disk  {0:N0} GB free on {1} (model)" -f ($freeI / 1e9), (DriveRoot $InstallDir))
    if ($sameDrive) {
        if ($freeI -lt $GgufBytes + $ModelBytes + 2e9) {
            Die (("need ~75 GB free on {0}: the 36 GB download plus the 35 GB model (the download is deleted afterwards). " +
                  "Free some space, or put the download on another drive with -DownloadDir (QWEN4_DOWNLOAD).") -f (DriveRoot $InstallDir))
        }
    } else {
        $freeD = FreeBytes $DownloadDir
        Write-Host ("  Disk  {0:N0} GB free on {1} (download)" -f ($freeD / 1e9), (DriveRoot $DownloadDir))
        if ($freeI -lt $ModelBytes + 2e9) { Die ("need ~37 GB free on {0} for the model" -f (DriveRoot $InstallDir)) }
        if ($freeD -lt $GgufBytes + 1e9) { Die ("need ~37 GB free on {0} for the download" -f (DriveRoot $DownloadDir)) }
    }
}

switch (MediaType $InstallDir) {
    'HDD' { Die "$InstallDir is on a hard disk. qwen4 streams the model from storage and needs an SSD: choose another drive with -InstallDir (QWEN4_HOME)" }
    'SSD' { Write-Host "  SSD   yes" }
    default { Warn "could not tell whether $(DriveRoot $InstallDir) is an SSD; qwen4 doctor measures its speed at the end" }
}

# ------------------------------------------------------------------ 2. engine and repack tools
$Exe = Join-Path $BinDir 'qwen4.exe'
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("qwen4-install-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    Say "Downloading qwen4 $Version"
    $base = "https://github.com/$Repo/releases/download/$Version"
    $assets = @('repack.py', 'gguflib.py', 'SHA256SUMS')
    if (-not $Bin) { $assets = @('qwen4-windows-x64.exe') + $assets }
    try {
        foreach ($a in $assets) { Invoke-WebRequest -UseBasicParsing -Uri "$base/$a" -OutFile (Join-Path $tmp $a) }
    } catch {
        Die "could not download qwen4 $Version from $base ($($_.Exception.Message))"
    }
    $sums = @{}
    foreach ($line in Get-Content (Join-Path $tmp 'SHA256SUMS')) {
        $p = $line -split '\s+', 2
        if ($p.Count -eq 2) { $sums[$p[1].TrimStart('*')] = $p[0].ToLower() }
    }
    foreach ($a in $assets) {
        if ($a -eq 'SHA256SUMS') { continue }
        if (-not $sums.ContainsKey($a)) { Die "$a is not in SHA256SUMS" }
        if ((Sha256 (Join-Path $tmp $a)) -ne $sums[$a]) { Die "download checksum mismatch: $a" }
    }
    Copy-Item -Force (Join-Path $tmp 'repack.py'), (Join-Path $tmp 'gguflib.py') $SrcDir
    if ($Bin) { Copy-Item -Force -LiteralPath $Bin -Destination $Exe }
    else { Copy-Item -Force (Join-Path $tmp 'qwen4-windows-x64.exe') $Exe }
} finally {
    Remove-Item -Recurse -Force -LiteralPath $tmp -ErrorAction SilentlyContinue
}
Write-Host "  installed $Exe"

# the engine checks the CPU itself (AVX2 + FMA + F16C) before anything large is downloaded
$report = & $Exe doctor -m $Model 2>&1 | Out-String
if ($report -notmatch 'AVX2\+FMA\+F16C\s+yes') {
    Write-Host $report
    Die "this CPU lacks AVX2 + FMA. qwen4 needs Intel Haswell (2013) or newer, or AMD Zen (2017) or newer"
}
Write-Host ("  CPU   " + (($report -split "`n")[0] -replace '^CPU\s+', '').Trim())

# ------------------------------------------------------------------ 3. model
if ($haveModel) {
    Say "Model already installed at $Model"
} else {
    $py = FindPython
    if (-not $py) {
        Die "Python 3 is needed to repack the model. Install it with:  winget install Python.Python.3.12  then open a new PowerShell and run the installer again"
    }
    New-Item -ItemType Directory -Force -Path $DownloadDir | Out-Null
    Say "Downloading Qwen4-35B-A3B $GgufDir from $GgufRepo to $DownloadDir (~36 GB, resumable)"
    foreach ($g in $Gguf) {
        $f = Join-Path $DownloadDir $g.Name
        if (-not (Test-Path -LiteralPath $f)) {
            Download "https://huggingface.co/$GgufRepo/resolve/$GgufRev/$GgufDir/$($g.Name)" $f
        }
        Write-Host "  checking $($g.Name) (a few minutes)"
        if ((Sha256 $f) -ne $g.Sha) {
            Remove-Item -Force -LiteralPath $f
            Die "$($g.Name) is corrupt and was deleted; run the installer again"
        }
    }
    Say "Repacking for qwen4 (15 minutes or more: ~35 GB is read, written and hashed)"
    $tmpModel = "$Model.tmp"
    if (Test-Path -LiteralPath $tmpModel) { Remove-Item -Recurse -Force -LiteralPath $tmpModel }
    $pyExe = $py[0]
    $pyArgs = @($py | Select-Object -Skip 1) + @((Join-Path $SrcDir 'repack.py'), (Join-Path $DownloadDir $Gguf[0].Name),
                                                   (Join-Path $DownloadDir $Gguf[1].Name), $tmpModel)
    & $pyExe @pyArgs
    if ($LASTEXITCODE -ne 0) { Die "repack failed; the download is kept in $DownloadDir" }
    if (Test-Path -LiteralPath $Model) { Remove-Item -Recurse -Force -LiteralPath $Model }
    Move-Item -LiteralPath $tmpModel -Destination $Model
    # only after the checksums and the repack succeeded
    if ($KeepGguf) { Write-Host "  kept the download in $DownloadDir" }
    else {
        foreach ($g in $Gguf) { Remove-Item -Force -LiteralPath (Join-Path $DownloadDir $g.Name) -ErrorAction SilentlyContinue }
        Write-Host "  deleted the downloaded GGUF"
    }
}

# ------------------------------------------------------------------ 4. check and finish
Say "Checking the installation"
& $Exe doctor -m $Model
if ($LASTEXITCODE -ne 0) { Die "qwen4 doctor reported a problem (see above)" }

# the engine finds its model through QWEN4_HOME when it is not in the default place
$default = Join-Path $env:LOCALAPPDATA 'qwen4'
if ([System.IO.Path]::GetFullPath($InstallDir).TrimEnd('\') -ne [System.IO.Path]::GetFullPath($default).TrimEnd('\')) {
    [Environment]::SetEnvironmentVariable('QWEN4_HOME', $InstallDir, 'User')
    Write-Host "  set QWEN4_HOME=$InstallDir for your account"
}
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not $userPath) { $userPath = '' }
if (($userPath -split ';') -notcontains $BinDir) {
    [Environment]::SetEnvironmentVariable('Path', ($userPath.TrimEnd(';') + ';' + $BinDir).TrimStart(';'), 'User')
    Write-Host "  added $BinDir to your PATH (new terminals will have it)"
}

Write-Host ""
Write-Host "Windows Defender scans large files on their first read, which slows the first answers. To exclude the"
Write-Host "model folder, run this once in an administrator PowerShell:"
Write-Host "  Add-MpPreference -ExclusionPath '$Model'"
Write-Host ""
Say "Done. Open a new terminal and start chatting with:"
Write-Host "  qwen4 chat"
}

try {
    Install-Qwen4
} catch {
    Write-Host "error: $($_.Exception.Message)" -ForegroundColor Red
    if ($_.Exception -isnot [System.InvalidOperationException]) { Write-Host $_.ScriptStackTrace }
    if ($MyInvocation.MyCommand.Path) { exit 1 }   # run as a file; under iex, exit would close the window
}
