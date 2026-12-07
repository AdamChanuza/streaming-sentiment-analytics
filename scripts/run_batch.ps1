param([ValidateSet('amanda','dl','all')][string]$Model='all',[string]$InputPath='',[ValidateSet('auto','cpu','cuda')][string]$Device='auto',[switch]$SkipAggregate)
$ErrorActionPreference='Stop'
$Root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PythonExe=if($env:PYTHON_EXE){$env:PYTHON_EXE}else{'python'}
$env:PYTHONPATH=@((Join-Path $Root 'src'),(Join-Path $Root 'src\ml\amanda'),(Join-Path $Root 'src\dl\final_model'),(Join-Path $Root 'src\pipeline'),(Join-Path $Root 'src\streaming'),(Join-Path $Root 'src\utils')) -join [IO.Path]::PathSeparator
if([string]::IsNullOrWhiteSpace($InputPath)){$InputPath=Join-Path $Root 'examples\comments.jsonl'}elseif(-not [IO.Path]::IsPathRooted($InputPath)){$InputPath=Join-Path $Root ($InputPath -replace '^[.][/\\]+','')}
$InputPath=(Resolve-Path $InputPath).Path
$Out=Join-Path $Root 'outputs\runtime\batch'
New-Item -ItemType Directory -Force -Path $Out | Out-Null
function RunPy([string[]]$A){& $PythonExe @A; if($LASTEXITCODE -ne 0){throw "Python command failed: $($A -join ' ')"}}
if($Model -in @('amanda','all')){$a=@((Join-Path $Root 'src\pipeline\run_amanda_batch.py'),'--input',$InputPath,'--predictions-output',(Join-Path $Out 'amanda_predictions.csv'),'--daily-output',(Join-Path $Out 'amanda_daily_sentiment.csv')); if($SkipAggregate){$a+='--skip-aggregate'}; RunPy $a}
if($Model -in @('dl','all')){$d=@((Join-Path $Root 'src\pipeline\run_dl_batch.py'),'--input',$InputPath,'--predictions-output',(Join-Path $Out 'dl_predictions.csv'),'--daily-output',(Join-Path $Out 'dl_daily_sentiment.csv'),'--device',$Device,'--local-files-only'); if($SkipAggregate){$d+='--skip-aggregate'}; RunPy $d}
Write-Host "[OK] Batch outputs: $Out"
