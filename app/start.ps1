<#
.SYNOPSIS
    Starts the GTA VI Review Reader FastAPI backend (port 8000) and Vite frontend (port 5173).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\app\start.ps1
#>

[CmdletBinding()]
param(
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$FrontendDir = Join-Path $RepoRoot 'app\frontend'

function Assert-PortFree {
    param([int]$Port)
    $existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($existing) {
        $procId = ($existing | Select-Object -First 1 -ExpandProperty OwningProcess)
        throw "Port $Port is already in use by PID $procId. Stop that process before starting Review Reader."
    }
}

Assert-PortFree -Port 8000
Assert-PortFree -Port 5173

$npmCmd = (Get-Command npm.cmd -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
if (-not $npmCmd) {
    $npmCmd = (Get-Command npm -ErrorAction Stop | Select-Object -First 1 -ExpandProperty Source)
}

$uvCmd = (Get-Command uv -ErrorAction Stop | Select-Object -First 1 -ExpandProperty Source)

$backendProc = $null
$frontendProc = $null

try {
    Write-Host 'Starting FastAPI backend on http://127.0.0.1:8000 ...'
    $backendProc = Start-Process -FilePath $uvCmd `
        -ArgumentList 'run', '--group', 'app', 'uvicorn', 'app.api.main:app', '--host', '127.0.0.1', '--port', '8000' `
        -WorkingDirectory $RepoRoot `
        -PassThru

    $healthy = $false
    for ($i = 0; $i -lt 240; $i++) {
        if ($backendProc.HasExited) {
            throw "Backend exited early with code $($backendProc.ExitCode)."
        }
        try {
            $res = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2
            if ($res.status) {
                $healthy = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    if (-not $healthy) {
        throw 'Timed out waiting for http://127.0.0.1:8000/health'
    }

    Write-Host "Backend ready (status: $($res.status)). Starting Vite dev server on http://localhost:5173 ..."
    $frontendProc = Start-Process -FilePath $npmCmd `
        -ArgumentList 'run', 'dev' `
        -WorkingDirectory $FrontendDir `
        -PassThru

    if ($OpenBrowser) {
        Start-Sleep -Seconds 2
        Start-Process 'http://localhost:5173'
    }

    Write-Host ''
    Write-Host 'Review Reader is running:'
    Write-Host '  Frontend: http://localhost:5173'
    Write-Host '  Backend:  http://127.0.0.1:8000'
    Write-Host 'Press Ctrl+C to stop both processes.'

    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        Start-Sleep -Seconds 1
    }
} finally {
    if ($frontendProc -and -not $frontendProc.HasExited) {
        Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host 'Stopped backend and frontend.'
}
