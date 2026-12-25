# Tabular Q-learning / SARSA experiments on Windows (PowerShell).
#
#   .\run_tabular.ps1                     # main comparison: Q-learning and SARSA, seeds 0-4
#   .\run_tabular.ps1 -Part ablation      # discretisation ablation: 4 and 8 bins per variable (Q-learning)
#   .\run_tabular.ps1 -Part lambda        # improved agents: Q(lambda) and SARSA(lambda), seeds 0-4
#   .\run_tabular.ps1 -Part approx        # approximate Q(lambda) / SARSA(lambda) with tile coding, seeds 0-4
#   .\run_tabular.ps1 -Part all -Jobs 3   # everything, 3 runs in parallel
#   .\run_tabular.ps1 -Seeds 0            # quick check with one seed
#
# Finished runs are skipped, so it is safe to run again after an interruption.
# Logs: logs\<method>_<tag>_seed<k>.log   Results: results\<tag>\<method>\   Figures/tables: figures\
param(
    [ValidateSet("main", "ablation", "lambda", "approx", "all")] [string]$Part = "main",
    [int[]]$Seeds = @(0, 1, 2, 3, 4),
    [int]$Jobs = 2
)

# Improved setting: eligibility traces lambda=0.9, alpha=0.05, 10M steps (~15 min per run)
$LambdaSet = "lam=0.9,alpha=0.05,total_steps=10000000"
# Approximate Q-learning / SARSA with tile coding: 8 tilings x 6 bins, lambda=0.9, alpha=0.1, 6M steps, fixed beforehand
$ApproxSet = "total_steps=6000000"
$py = (Get-Command python).Source
New-Item -ItemType Directory -Force logs | Out-Null

$runs = @()
foreach ($s in $Seeds) {
    if ($Part -in "main", "all") {
        $runs += [pscustomobject]@{ Method = "qlearning"; Tag = "main";  Set = "";                   Seed = $s }
        $runs += [pscustomobject]@{ Method = "sarsa";     Tag = "main";  Set = "";                   Seed = $s }
    }
    if ($Part -in "ablation", "all") {
        $runs += [pscustomobject]@{ Method = "qlearning"; Tag = "bins4"; Set = "bins=[4,4,4,4,4,4]"; Seed = $s }
        $runs += [pscustomobject]@{ Method = "qlearning"; Tag = "bins8"; Set = "bins=[8,8,8,8,8,8]"; Seed = $s }
    }
    if ($Part -in "lambda", "all") {
        $runs += [pscustomobject]@{ Method = "qlearning"; Tag = "lambda"; Set = $LambdaSet; Seed = $s }
        $runs += [pscustomobject]@{ Method = "sarsa";     Tag = "lambda"; Set = $LambdaSet; Seed = $s }
    }
    if ($Part -in "approx", "all") {
        $runs += [pscustomobject]@{ Method = "approxq";     Tag = "approx"; Set = $ApproxSet; Seed = $s }
        $runs += [pscustomobject]@{ Method = "approxsarsa"; Tag = "approx"; Set = $ApproxSet; Seed = $s }
    }
}

$procs = @()
foreach ($r in $runs) {
    $argList = @("train.py", "--method", $r.Method, "--seed", $r.Seed, "--tag", $r.Tag)
    if ($r.Set) { $argList += @("--set", $r.Set) }
    while (@($procs | Where-Object { -not $_.HasExited }).Count -ge $Jobs) { Start-Sleep -Seconds 2 }
    $log = "logs\$($r.Method)_$($r.Tag)_seed$($r.Seed)"
    Write-Host "start: $($r.Method) $($r.Tag) seed $($r.Seed)   (log: $log.log)"
    $procs += Start-Process -FilePath $py -ArgumentList $argList -NoNewWindow -PassThru `
        -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err.log"
}
if ($procs) { $procs | Wait-Process }

$failed = @($runs | Where-Object { -not (Test-Path "results\$($_.Tag)\$($_.Method)\seed$($_.Seed)_final.json") })
foreach ($r in $failed) { Write-Host "FAILED: $($r.Method) $($r.Tag) seed $($r.Seed) - see logs\$($r.Method)_$($r.Tag)_seed$($r.Seed).err.log" -ForegroundColor Red }

if ($Part -in "main", "all") { & $py analyze.py --tag main --methods qlearning sarsa }
if ($Part -in "ablation", "all") { & $py analyze.py --tag main bins4 bins8 --methods qlearning }
if ($Part -in "lambda", "all") { & $py analyze.py --tag main lambda --methods qlearning sarsa }
if ($Part -in "approx", "all") { & $py analyze.py --tag approx --methods approxq approxsarsa }
Write-Host "done. Tables and learning curves are in figures\" -ForegroundColor Green
