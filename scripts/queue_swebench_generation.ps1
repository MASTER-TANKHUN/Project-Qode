param(
    [int]$WaitForPid = 18840,
    [string]$Python = 'D:\PQode\M2Data\eval_envs\codebench\Scripts\python.exe',
    [string]$OutputRoot = 'D:\PQode\M2Data\code_benchmark_results'
)

$ErrorActionPreference = 'Stop'
$log = Join-Path $OutputRoot 'generation_swe.stdout.log'
$err = Join-Path $OutputRoot 'generation_swe.stderr.log'

while (Get-Process -Id $WaitForPid -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 30
}

$arguments = @(
    'scripts/run_code_benchmarks.py',
    '--models', 'EleutherAI__pythia-70m', 'l_mod', 'c_qtok',
    '--benchmarks', 'swebench_verified',
    '--output-root', $OutputRoot,
    '--receipt-name', 'generation_swe_receipt.json'
)
$process = Start-Process -FilePath $Python -ArgumentList $arguments `
    -WorkingDirectory $PSScriptRoot\.. `
    -RedirectStandardOutput $log -RedirectStandardError $err `
    -WindowStyle Hidden -PassThru
$process.WaitForExit()
exit $process.ExitCode
