param(
    [ValidateSet('run','collect','test','recommend','train-a','score-a','export-table','evaluate-short','train-a-executable','cycle','refresh-a','optimize-a')][string]$Command = 'run',
    [int]$Limit = 0,
    [string]$Model,
    [string]$News,
    [string]$StrategyAModel,
    [string]$SourceRun,
    [string]$Output,
    [ValidateSet('prepare','prefetch','develop','freeze','evaluate','collect','pool','extra','cache-train','cache-validation','train','test','forward','report')][string]$Stage = 'prepare',
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$taskPython = 'D:/PythonEnvs/ashare-news-event/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    throw "Python environment missing: $taskPython. See README.md."
}
$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
$env:PYTHONIOENCODING = 'utf-8'
if ($Command -eq 'test') {
    & $taskPython -m unittest discover -s (Join-Path $PSScriptRoot 'tests') -v
} elseif ($Command -eq 'optimize-a') {
    if ($Stage -eq 'prepare') { $Stage = 'report' }
    & $taskPython -m ashare_event.v4_pipeline $Stage
} elseif ($Command -eq 'cycle') {
    $taskArguments = @('-m','ashare_event.incremental_cycle',$Stage)
    if ($Output) { $taskArguments += @('--output',$Output) }
    & $taskPython @taskArguments
} else {
    $taskArguments = @('-m','ashare_event',$Command)
    if ($Limit -gt 0) { $taskArguments += @('--limit',"$Limit") }
    if ($Model) { $taskArguments += @('--model',$Model) }
    if ($News) { $taskArguments += @('--news',$News) }
    if ($StrategyAModel) { $taskArguments += @('--strategy-a-model',$StrategyAModel) }
    if ($SourceRun) { $taskArguments += @('--source-run',$SourceRun) }
    if ($Output) { $taskArguments += @('--output',$Output) }
    if ($Smoke) { $taskArguments += '--smoke' }
    & $taskPython @taskArguments
}
exit $LASTEXITCODE
