<#
.SYNOPSIS
    Run an encrypted local (+ optional offsite) snapshot backup for project-spark.

.DESCRIPTION
    Reads the backup passphrase from $env:COMPANION_BACKUP_PASSPHRASE (or loads it
    from .env if absent in the current shell), runs `manage.py backup_snapshot`
    with SQLite `.backup()` consistency and an isolated `--verify-restore` drill,
    and prunes snapshots beyond -Keep. Never prints or logs the passphrase.

.EXAMPLE
    .\scripts\run_backup_snapshot.ps1 -OutputDir "E:\companion-backups" -OffsiteDir "G:\My Drive\project-spark-vault"

.NOTES
    Optional Windows Task Scheduler registration (run once in an elevated PowerShell):
      $action = New-ScheduledTaskAction `
        -Execute "powershell.exe" `
        -Argument '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "D:\dev\project-spark\scripts\run_backup_snapshot.ps1" -OutputDir "D:\dev\project-spark\data\backups\snapshots"'
      $trigger = New-ScheduledTaskTrigger -Daily -At 03:30AM
      Register-ScheduledTask -TaskName "Companion-Nightly-Encrypted-Backup" -Action $action -Trigger $trigger
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$OutputDir = "",
    [string]$OffsiteDir = "",
    [string]$PassphraseEnv = "COMPANION_BACKUP_PASSPHRASE",
    [int]$Keep = 14,
    [switch]$SkipVerifyRestore
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$pythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$managePy = Join-Path $RepoRoot "manage.py"
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Repo virtual environment Python not found at $pythonExe"
}
if (-not (Test-Path -LiteralPath $managePy)) {
    throw "manage.py not found at $managePy"
}

# Load passphrase from .env ONLY if not already set in process environment (never echo value).
$currentVal = [Environment]::GetEnvironmentVariable($PassphraseEnv, "Process")
if ([string]::IsNullOrWhiteSpace($currentVal)) {
    $envPath = Join-Path $RepoRoot ".env"
    if (Test-Path -LiteralPath $envPath) {
        foreach ($line in Get-Content -LiteralPath $envPath -Encoding UTF8) {
            $trimmed = $line.Trim()
            if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
            $eqIdx = $trimmed.IndexOf("=")
            if ($eqIdx -lt 1) { continue }
            $k = $trimmed.Substring(0, $eqIdx).Trim()
            if ($k -eq $PassphraseEnv) {
                $v = $trimmed.Substring($eqIdx + 1).Trim().Trim('"').Trim("'")
                [Environment]::SetEnvironmentVariable($PassphraseEnv, $v, "Process")
                $currentVal = $v
                break
            }
        }
    }
}

if ([string]::IsNullOrWhiteSpace($currentVal)) {
    throw "Environment variable '$PassphraseEnv' is unset or empty. Set it before running backups."
}

$cmdArgs = @(
    $managePy,
    "backup_snapshot",
    "--passphrase-env", $PassphraseEnv,
    "--keep", "$Keep"
)

if (-not [string]::IsNullOrWhiteSpace($OutputDir)) {
    $cmdArgs += @("--output-dir", $OutputDir)
}
if (-not [string]::IsNullOrWhiteSpace($OffsiteDir)) {
    $cmdArgs += @("--offsite-dir", $OffsiteDir)
}
if (-not $SkipVerifyRestore) {
    $cmdArgs += "--verify-restore"
}

Push-Location -LiteralPath $RepoRoot
try {
    & $pythonExe @cmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "backup_snapshot failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
