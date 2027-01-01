param(
    [switch]$UpdateDeps,
    [switch]$SkipFrontend,
    [switch]$SkipPull,
    [string]$Branch = "main",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

if (-not $SkipPull) {
    Write-Host "==> [1/5] Actualizando codigo desde origin ($Branch)..." -ForegroundColor Cyan
    $prevPrompt = $env:GIT_TERMINAL_PROMPT
    $env:GIT_TERMINAL_PROMPT = "0"
    try {
        if ($env:SONIC_GIT_BASIC_AUTH) {
            git -c "http.extraHeader=Authorization: Basic $($env:SONIC_GIT_BASIC_AUTH)" pull --ff-only origin $Branch
        } else {
            git pull --ff-only origin $Branch
        }
        if ($LASTEXITCODE -ne 0) {
            throw "git pull --ff-only fallo con codigo $LASTEXITCODE"
        }
    } finally {
        $env:GIT_TERMINAL_PROMPT = $prevPrompt
    }
} else {
    Write-Host "==> [1/5] git pull omitido (-SkipPull)." -ForegroundColor Yellow
}

$VenvPython = Join-Path $RepoRoot "backend\.venv\Scripts\python.exe"
$ReqFile = Join-Path $RepoRoot "backend\requirements.txt"

Write-Host "==> [2/5] Comprobando entorno virtual Python..." -ForegroundColor Cyan
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creando backend\.venv..."
    python -m venv (Join-Path $RepoRoot "backend\.venv")
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r $ReqFile
} elseif ($UpdateDeps) {
    Write-Host "Actualizando dependencias Python..."
    & $VenvPython -m pip install -r $ReqFile
}

if (-not $SkipFrontend) {
    $PkgJson = Join-Path $RepoRoot "frontend\package.json"
    $NpmCmd = Get-Command npm -ErrorAction SilentlyContinue
    if ((Test-Path $PkgJson) -and $NpmCmd) {
        Write-Host "==> [3/5] Compilando frontend/dist..." -ForegroundColor Cyan
        Push-Location (Join-Path $RepoRoot "frontend")
        try {
            if (-not (Test-Path "node_modules")) {
                npm ci
            }
            npm run build
            if ($LASTEXITCODE -ne 0) {
                throw "npm run build fallo con codigo $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "==> [3/5] Omitiendo build de frontend (npm no disponible o sin package.json)." -ForegroundColor Yellow
    }
} else {
    Write-Host "==> [3/5] Build de frontend omitido (-SkipFrontend)." -ForegroundColor Yellow
}

Write-Host "==> [4/5] Deteniendo instancia previa de Sonic Anima..." -ForegroundColor Cyan
$EscapedRoot = [regex]::Escape($RepoRoot)
$TargetPids = New-Object System.Collections.Generic.HashSet[int]

$Procs = Get-CimInstance Win32_Process | Where-Object {
    $cmd = $_.CommandLine
    $exe = $_.ExecutablePath
    ($_.ProcessId -ne $PID) -and (
        ($exe -and $exe -match $EscapedRoot) -or
        ($cmd -and $cmd -match $EscapedRoot -and ($cmd -match "tray_service\.py|main\.py|uvicorn|compute_worker\.py|SonicAnima\.exe"))
    )
}
foreach ($p in $Procs) {
    [void]$TargetPids.Add([int]$p.ProcessId)
}

# Tambien incluir el proceso real que este escuchando en el puerto (p.ej. python.exe hijo del venv stub)
$PortOwners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique
foreach ($ownerPid in $PortOwners) {
    if ($ownerPid -gt 0 -and $ownerPid -ne $PID) {
        [void]$TargetPids.Add([int]$ownerPid)
    }
}

# Incluir hijos directos (p.ej. compute_worker.py o python.exe del venv) de los PIDs detectados
$AllProcs = Get-CimInstance Win32_Process
foreach ($p in $AllProcs) {
    if ($TargetPids.Contains([int]$p.ParentProcessId) -and [int]$p.ProcessId -ne $PID) {
        [void]$TargetPids.Add([int]$p.ProcessId)
    }
}

foreach ($targetPid in $TargetPids) {
    try {
        $procObj = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
        if ($procObj) {
            Write-Host "Deteniendo PID $targetPid ($($procObj.ProcessName))..."
            Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue
        }
    } catch {
        # Ignorar si ya salio
    }
}
Start-Sleep -Seconds 2

Write-Host "==> [5/5] Arrancando Sonic Anima en puerto $Port..." -ForegroundColor Cyan
$ExePath = Join-Path $RepoRoot "SonicAnima.exe"
$LauncherSrc = Join-Path $RepoRoot "Launcher.cs"
$BuildLauncherBat = Join-Path $RepoRoot "build_launcher.bat"
if ((Test-Path $LauncherSrc) -and (Test-Path $BuildLauncherBat)) {
    $NeedsLauncherBuild = (-not (Test-Path $ExePath)) -or ((Get-Item $LauncherSrc).LastWriteTime -gt (Get-Item $ExePath).LastWriteTime)
    if ($NeedsLauncherBuild) {
        Write-Host "Compilando SonicAnima.exe con build_launcher.bat..." -ForegroundColor Cyan
        cmd /c "`"$BuildLauncherBat`""
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "No se pudo compilar SonicAnima.exe (codigo $LASTEXITCODE). Se intentara arrancar uvicorn directo."
        }
    }
}
$BackendDir = Join-Path $RepoRoot "backend"
$StdoutLog = Join-Path $BackendDir "server_stdout.log"
$StderrLog = Join-Path $BackendDir "server_stderr.log"
$IsInteractiveDesktop = ([Environment]::UserInteractive) -and ((Get-Process -Id $PID).SessionId -gt 0)
$HasDesktopSession = $null -ne (Get-Process explorer -ErrorAction SilentlyContinue | Where-Object { $_.SessionId -gt 0 } | Select-Object -First 1)

if ((Test-Path $ExePath) -and $IsInteractiveDesktop) {
    Start-Process -FilePath $ExePath -WorkingDirectory $RepoRoot
} elseif ((Test-Path $ExePath) -and $HasDesktopSession) {
    # En sesiones SSH, usar Task Scheduler (/IT) lanza SonicAnima.exe en la sesion de escritorio del usuario y fuera del Job Object de sshd
    $TaskName = "SonicAnima_AutoDeploy_Launch"
    schtasks /Create /TN $TaskName /TR "`"$ExePath`"" /SC ONCE /ST 00:00 /IT /F | Out-Null
    schtasks /Run /TN $TaskName | Out-Null
    Start-Sleep -Seconds 2
    schtasks /Delete /TN $TaskName /F 2>$null | Out-Null
} else {
    # Sin sesion grafica activa: arrancar uvicorn via WMI (desacoplado del Job Object de sshd)
    $CmdLine = "`"$VenvPython`" -m uvicorn main:app --host 0.0.0.0 --port $Port"
    $wmiRes = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine      = $CmdLine
        CurrentDirectory = $BackendDir
    }
    if ($wmiRes.ReturnValue -ne 0) {
        Start-Process -FilePath $VenvPython `
            -ArgumentList "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "$Port" `
            -WorkingDirectory $BackendDir `
            -WindowStyle Hidden `
            -RedirectStandardOutput $StdoutLog `
            -RedirectStandardError $StderrLog
    }
}

$HealthUrl = "http://127.0.0.1:$Port/api/health"
$Ready = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        $resp = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 2 -UseBasicParsing
        if ($resp.StatusCode -eq 200) {
            $Ready = $true
            Write-Host "Sonic Anima operativo en :$Port -> $($resp.Content)" -ForegroundColor Green
            break
        }
    } catch {
        # Todavia arrancando
    }
}

if (-not $Ready) {
    Write-Warning "El servidor no respondio a $HealthUrl tras 30s. Revisa $StderrLog o $BackendDir\backend.log"
    exit 1
}
