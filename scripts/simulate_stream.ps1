param([string]$InputFile='',[string]$OutputDir='',[int]$ChunkSize=25,[double]$SleepSec=0,[int]$MaxRecords=100)
$ErrorActionPreference='Stop'
$Root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PythonExe=if($env:PYTHON_EXE){$env:PYTHON_EXE}else{'python'}
$env:PYTHONPATH=@((Join-Path $Root 'src'),(Join-Path $Root 'src\streaming')) -join [IO.Path]::PathSeparator
if(-not $InputFile){$InputFile=Join-Path $Root 'examples\comments.jsonl'}elseif(-not [IO.Path]::IsPathRooted($InputFile)){$InputFile=Join-Path $Root ($InputFile -replace '^[.][/\\]+','')}
if(-not $OutputDir){$OutputDir=Join-Path $Root 'outputs\runtime\input'}elseif(-not [IO.Path]::IsPathRooted($OutputDir)){$OutputDir=Join-Path $Root ($OutputDir -replace '^[.][/\\]+','')}
& $PythonExe (Join-Path $Root 'src\streaming\simulate_stream_input.py') --input-file (Resolve-Path $InputFile).Path --output-dir $OutputDir --chunk-size $ChunkSize --sleep-sec $SleepSec --max-records $MaxRecords
if($LASTEXITCODE -ne 0){throw 'Streaming input simulation failed.'}
