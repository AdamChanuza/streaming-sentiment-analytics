param([ValidateSet('amanda','dl','both')][string]$Model='amanda',[ValidateSet('auto','cpu','cuda')][string]$Device='auto',[ValidateSet('partitioned','driver_safe')][string]$DlInferenceMode='driver_safe',[string]$InputDir='',[string]$OutputDir='',[string]$CheckpointDir='',[string]$TriggerInterval='5 seconds',[string]$AggregationsTriggerInterval='10 seconds',[int]$MaxFilesPerTrigger=1,[int]$AggregationsMaxFilesPerTrigger=20,[int]$BatchSize=16,[int]$MaxLength=256,[string]$TextCol='text',[string]$Master='',[switch]$SkipAggregations,[switch]$AvailableNow,[string]$RunId='',[int]$NumPartitions=0)
$ErrorActionPreference='Stop'
$Root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PythonExe=if($env:PYTHON_EXE){$env:PYTHON_EXE}else{'python'}
$env:PYTHONPATH=@((Join-Path $Root 'src'),(Join-Path $Root 'src\ml\amanda'),(Join-Path $Root 'src\dl\final_model'),(Join-Path $Root 'src\pipeline'),(Join-Path $Root 'src\streaming'),(Join-Path $Root 'src\utils')) -join [IO.Path]::PathSeparator
if(-not $InputDir){$InputDir=Join-Path $Root 'outputs\runtime\input'}elseif(-not [IO.Path]::IsPathRooted($InputDir)){$InputDir=Join-Path $Root ($InputDir -replace '^[.][/\\]+','')}
if(-not $OutputDir){$OutputDir=Join-Path $Root 'outputs\runtime\streaming'}elseif(-not [IO.Path]::IsPathRooted($OutputDir)){$OutputDir=Join-Path $Root ($OutputDir -replace '^[.][/\\]+','')}
if(-not $CheckpointDir){$CheckpointDir=Join-Path $Root 'outputs\runtime\checkpoints'}elseif(-not [IO.Path]::IsPathRooted($CheckpointDir)){$CheckpointDir=Join-Path $Root ($CheckpointDir -replace '^[.][/\\]+','')}
New-Item -ItemType Directory -Force -Path $InputDir,$OutputDir,$CheckpointDir | Out-Null
$a=@((Join-Path $Root 'src\streaming\run_streaming_pipeline.py'),'--model',$Model,'--input-dir',$InputDir,'--output-dir',$OutputDir,'--checkpoint-dir',$CheckpointDir,'--metrics-path',(Join-Path $OutputDir '_metrics\streaming_runtime_metrics.csv'),'--trigger-interval',$TriggerInterval,'--aggregations-trigger-interval',$AggregationsTriggerInterval,'--max-files-per-trigger',$MaxFilesPerTrigger,'--aggregations-max-files-per-trigger',$AggregationsMaxFilesPerTrigger,'--device',$Device,'--dl-inference-mode',$DlInferenceMode,'--batch-size',$BatchSize,'--max-length',$MaxLength,'--text-col',$TextCol)
if($Master){$a+=@('--master',$Master)}; if($SkipAggregations){$a+='--skip-aggregations'}
if($AvailableNow){$a+='--available-now'}
if($RunId){$a+=@('--run-id',$RunId)}
if($NumPartitions -gt 0){$a+=@('--num-partitions',"$NumPartitions")}
& $PythonExe @a
if($LASTEXITCODE -ne 0){throw "Streaming failed ($LASTEXITCODE)."}
