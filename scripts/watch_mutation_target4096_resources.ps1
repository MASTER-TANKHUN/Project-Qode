param(
    [Parameter(Mandatory = $false)]
    [string]$TargetRoot = "D:\PQode\M2Data\mutation_gold_v2\target4096",

    [Parameter(Mandatory = $false)]
    [double]$MinFreeRamGB = 2.0,

    [Parameter(Mandatory = $false)]
    [double]$MinFreeDriveGB = 150.0,

    [Parameter(Mandatory = $false)]
    [int]$PollSeconds = 2,

    [Parameter(Mandatory = $false)]
    [int]$IdlePollsBeforeExit = 12
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$targetRootResolved = [System.IO.Path]::GetFullPath($TargetRoot)
$logPath = Join-Path $targetRootResolved "resource_guard.jsonl"
$driveName = ([System.IO.Path]::GetPathRoot($targetRootResolved)).TrimEnd('\')

function Write-GuardEvent {
    param(
        [Parameter(Mandatory = $true)][string]$Status,
        [Parameter(Mandatory = $true)][double]$FreeRamGB,
        [Parameter(Mandatory = $true)][double]$FreeDriveGB,
        [Parameter(Mandatory = $false)][hashtable]$Details = @{}
    )

    $entry = [ordered]@{
        timestamp_utc = [DateTime]::UtcNow.ToString("o")
        status = $Status
        free_ram_gb = [Math]::Round($FreeRamGB, 3)
        free_drive_gb = [Math]::Round($FreeDriveGB, 3)
        min_free_ram_gb = $MinFreeRamGB
        min_free_drive_gb = $MinFreeDriveGB
        details = $Details
    }
    ($entry | ConvertTo-Json -Compress -Depth 5) | Add-Content -LiteralPath $logPath -Encoding UTF8
}

function Get-TargetRunnerProcesses {
    $targetNeedle = $targetRootResolved.ToLowerInvariant()
    @(Get-CimInstance Win32_Process | Where-Object {
        $name = if ($_.Name) { $_.Name.ToLowerInvariant() } else { "" }
        $cmd = if ($_.CommandLine) { $_.CommandLine.ToLowerInvariant() } else { "" }
        ($name -in @("python.exe", "python3.exe", "py.exe")) -and
        $cmd.Contains("run_coqtok_v7_mutation_v2.py") -and
        $cmd.Contains($targetNeedle)
    })
}

function Get-TargetContainers {
    $rows = @(& docker ps --format "{{.ID}}|{{.Names}}" 2>$null)
    @($rows | ForEach-Object {
        $parts = $_ -split '\|', 2
        if ($parts.Count -eq 2 -and $parts[1] -like "pqode-mutv2-*") {
            [pscustomobject]@{ Id = $parts[0]; Name = $parts[1] }
        }
    })
}

function Stop-TargetWork {
    param(
        [Parameter(Mandatory = $true)][array]$Runners,
        [Parameter(Mandatory = $true)][array]$Containers
    )

    foreach ($container in $Containers) {
        try { & docker stop --time 2 $container.Id *> $null } catch { }
    }
    foreach ($runner in $Runners) {
        try { Stop-Process -Id $runner.ProcessId -Force -ErrorAction Stop } catch { }
    }
}

$idlePolls = 0
while ($true) {
    $os = Get-CimInstance Win32_OperatingSystem
    $drive = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$driveName'"
    $freeRamGB = [double]$os.FreePhysicalMemory / 1MB
    $freeDriveGB = [double]$drive.FreeSpace / 1GB
    $runners = @(Get-TargetRunnerProcesses)
    $containers = @(Get-TargetContainers)

    if ($freeRamGB -lt $MinFreeRamGB -or $freeDriveGB -lt $MinFreeDriveGB) {
        $reason = if ($freeRamGB -lt $MinFreeRamGB) { "LOW_RAM" } else { "LOW_DRIVE_SPACE" }
        Write-GuardEvent -Status "TRIPPED_$reason" -FreeRamGB $freeRamGB -FreeDriveGB $freeDriveGB -Details @{
            runner_pids = @($runners | ForEach-Object { $_.ProcessId })
            containers = @($containers | ForEach-Object { $_.Name })
        }
        Stop-TargetWork -Runners $runners -Containers $containers
        exit 2
    }

    if ($runners.Count -eq 0 -and $containers.Count -eq 0) {
        $idlePolls += 1
    } else {
        $idlePolls = 0
    }

    if ($idlePolls -ge $IdlePollsBeforeExit) {
        Write-GuardEvent -Status "COMPLETE_NO_TARGETS" -FreeRamGB $freeRamGB -FreeDriveGB $freeDriveGB
        exit 0
    }

    Start-Sleep -Seconds $PollSeconds
}
