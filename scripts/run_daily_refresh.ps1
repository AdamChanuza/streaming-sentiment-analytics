[CmdletBinding(DefaultParameterSetName = 'SingleDay')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'SingleDay')]
    [ValidatePattern('^\d{4}-\d{2}-\d{2}$')]
    [string]$Date,

    [Parameter(Mandatory = $true, ParameterSetName = 'DateRange')]
    [ValidatePattern('^\d{4}-\d{2}-\d{2}$')]
    [string]$StartDate,

    [Parameter(Mandatory = $true, ParameterSetName = 'DateRange')]
    [ValidatePattern('^\d{4}-\d{2}-\d{2}$')]
    [string]$EndDate,

    [Parameter(Mandatory = $true, ParameterSetName = 'InputOnly')]
    [string]$InputPath,

    [string]$Query = '',
    [string]$Topic = 'iphone_17',
    [int]$MaxComments = 500,
    [int]$VideosPerQuery = 25,
    [int]$PerVideoCap = 200,
    [Nullable[int]]$DaysBack,
    [Nullable[int]]$DaysForward,
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto',
    [switch]$NoOpenReport
)

function Resolve-RepoPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$PathValue
    )

    if ([IO.Path]::IsPathRooted($PathValue)) {
        return [IO.Path]::GetFullPath($PathValue)
    }

    return [IO.Path]::GetFullPath((Join-Path $Root $PathValue))
}

function Get-EnvValueFromFile {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $true)]
        [string]$KeyName
    )

    if (-not (Test-Path $FilePath)) {
        return $null
    }

    foreach ($line in Get-Content $FilePath) {
        if ($line -match "^\s*(?:export\s+)?$([Regex]::Escape($KeyName))\s*=\s*(.+?)\s*$") {
            $value = $Matches[1].Trim()
            if ((($value.StartsWith('"')) -and $value.EndsWith('"')) -or (($value.StartsWith("'")) -and $value.EndsWith("'"))) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            if (-not [string]::IsNullOrWhiteSpace($value)) {
                return $value
            }
        }
    }

    return $null
}

function Convert-SecureStringToPlainText {
    param(
        [Parameter(Mandatory = $true)]
        [Security.SecureString]$SecureValue
    )

    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($SecureValue)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

function Resolve-WindowFromInputFile {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath
    )

    $baseName = [IO.Path]::GetFileNameWithoutExtension($FilePath)
    if ($baseName -match '^comments_(\d{4}-\d{2}-\d{2})$') {
        return @{
            Mode = 'SingleDay'
            Date = $Matches[1]
            Label = $Matches[1]
            DisplayRange = $Matches[1]
        }
    }

    if ($baseName -match '^comments_(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})$') {
        $startDate = $Matches[1]
        $endDate = $Matches[2]
        return @{
            Mode = 'DateRange'
            StartDate = $startDate
            EndDate = $endDate
            Label = "${startDate}_to_${endDate}"
            DisplayRange = "$startDate to $endDate"
        }
    }

    $dates = New-Object System.Collections.Generic.List[string]
    foreach ($line in Get-Content $FilePath) {
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        try {
            $row = $line | ConvertFrom-Json
        }
        catch {
            continue
        }

        $publishedAt = $row.published_at
        if ($publishedAt -is [datetime]) {
            $publishedAt = $publishedAt.ToUniversalTime().ToString('yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
        } elseif ($publishedAt -is [datetimeoffset]) {
            $publishedAt = $publishedAt.UtcDateTime.ToString('yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
        }
        $publishedAt = [string]$publishedAt
        if ($publishedAt.Length -ge 10) {
            $datePart = $publishedAt.Substring(0, 10)
            if ($datePart -match '^\d{4}-\d{2}-\d{2}$') {
                $dates.Add($datePart)
            }
        }
    }

    if ($dates.Count -le 0) {
        throw "Cannot infer date or range from InputPath: $FilePath. Use a file named comments_YYYY-MM-DD.jsonl or comments_YYYY-MM-DD_to_YYYY-MM-DD.jsonl, or ensure rows contain published_at."
    }

    $sortedDates = $dates | Sort-Object -Unique
    $minDate = $sortedDates[0]
    $maxDate = $sortedDates[-1]

    if ($minDate -eq $maxDate) {
        return @{
            Mode = 'SingleDay'
            Date = $minDate
            Label = $minDate
            DisplayRange = $minDate
        }
    }

    return @{
        Mode = 'DateRange'
        StartDate = $minDate
        EndDate = $maxDate
        Label = "${minDate}_to_${maxDate}"
        DisplayRange = "$minDate to $maxDate"
    }
}

function Ensure-YoutubeApiKey {
    $current = $env:YOUTUBE_API_KEY
    if (-not [string]::IsNullOrWhiteSpace($current)) {
        return @{
            Value = $current
            Source = 'environment variable'
        }
    }

    $rootDotEnv = Join-Path $Root '.env'
    $configsDotEnv = Join-Path $Root 'configs\.env'

    foreach ($candidate in @($rootDotEnv, $configsDotEnv)) {
        $fileValue = Get-EnvValueFromFile -FilePath $candidate -KeyName 'YOUTUBE_API_KEY'
        if (-not [string]::IsNullOrWhiteSpace($fileValue)) {
            return @{
                Value = $fileValue
                Source = $candidate
            }
        }
    }

    Write-Host '[INFO] YOUTUBE_API_KEY was not found in the environment or local .env files.'
    $secureKey = Read-Host 'Paste YOUTUBE_API_KEY for this run only' -AsSecureString
    $plainKey = Convert-SecureStringToPlainText -SecureValue $secureKey
    if ([string]::IsNullOrWhiteSpace($plainKey)) {
        throw 'YOUTUBE_API_KEY cannot be empty.'
    }

    return @{
        Value = $plainKey
        Source = 'interactive prompt'
    }
}

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PythonExe = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { 'python' }
$OriginalPythonPath = $env:PYTHONPATH
$OriginalYoutubeApiKey = $env:YOUTUBE_API_KEY
$env:PYTHONPATH = @(
    (Join-Path $Root 'src\data_collection'),
    (Join-Path $Root 'src\ml\amanda'),
    (Join-Path $Root 'src\dl\final_model'),
    (Join-Path $Root 'src\pipeline'),
    (Join-Path $Root 'src\reporting'),
    (Join-Path $Root 'src\utils')
) -join [IO.Path]::PathSeparator
$Mode = $PSCmdlet.ParameterSetName

if ($Mode -eq 'DateRange') {
    $start = [datetime]::ParseExact($StartDate, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
    $end = [datetime]::ParseExact($EndDate, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
    if ($start -gt $end) {
        throw 'StartDate must be earlier than or equal to EndDate.'
    }
}

if ($Mode -eq 'InputOnly') {
    $DailyInput = Resolve-RepoPath -PathValue $InputPath
    if (-not (Test-Path $DailyInput)) {
        throw "InputPath does not exist: $DailyInput"
    }
    $window = Resolve-WindowFromInputFile -FilePath $DailyInput
    $Label = $window.Label
    $DisplayRange = $window.DisplayRange
    $WindowMode = $window.Mode
}
else {
    $Label = if ($Mode -eq 'SingleDay') { $Date } else { "${StartDate}_to_${EndDate}" }
    $DisplayRange = if ($Mode -eq 'SingleDay') { $Date } else { "$StartDate to $EndDate" }
    $WindowMode = $Mode
    $DailyInput = Join-Path $Root (".local\data\daily\comments_{0}.jsonl" -f $Label)
}

$AmandaPred = Join-Path $Root ("outputs\runtime\daily\amanda_predictions_{0}.csv" -f $Label)
$DlPred = Join-Path $Root ("outputs\runtime\daily\dl_predictions_{0}.csv" -f $Label)
$AmandaAgg = Join-Path $Root ("outputs\runtime\daily\amanda_daily_{0}.csv" -f $Label)
$DlAgg = Join-Path $Root ("outputs\runtime\daily\dl_daily_{0}.csv" -f $Label)
$HtmlReport = Join-Path $Root ("outputs\runtime\daily\sentiment_report_{0}.html" -f $Label)

$null = New-Item -ItemType Directory -Force -Path (Split-Path $DailyInput)
$null = New-Item -ItemType Directory -Force -Path (Split-Path $AmandaPred)
$null = New-Item -ItemType Directory -Force -Path (Split-Path $AmandaAgg)

Push-Location $Root
try {
    Write-Host "[INFO] Daily refresh target: $DisplayRange"

    if ($Mode -ne 'InputOnly') {
        $apiKey = Ensure-YoutubeApiKey
        $env:YOUTUBE_API_KEY = $apiKey.Value
        Write-Host "[INFO] Using YOUTUBE_API_KEY from $($apiKey.Source)."

        $FetchArgs = @((Join-Path $Root 'src\data_collection\fetch_daily_comments.py'))
        if ($Mode -eq 'SingleDay') {
            $FetchArgs += @('--date', $Date)
        }
        else {
            $FetchArgs += @('--start-date', $StartDate, '--end-date', $EndDate)
        }
        $FetchArgs += @(
            '--output', $DailyInput,
            '--topic', $Topic,
            '--max-comments', "$MaxComments",
            '--videos-per-query', "$VideosPerQuery",
            '--per-video-cap', "$PerVideoCap"
        )
        if (-not [string]::IsNullOrWhiteSpace($Query)) {
            $FetchArgs += @('--query', $Query)
        }
        if ($DaysBack -ne $null) {
            $FetchArgs += @('--days-back', "$DaysBack")
        }
        if ($DaysForward -ne $null) {
            $FetchArgs += @('--days-forward', "$DaysForward")
        }

        Write-Host '[INFO] Step 1/4: Fetch daily comments...'
        & $PythonExe @FetchArgs
        if ($LASTEXITCODE -ne 0) { throw 'Daily fetch step failed.' }
    }
    else {
        Write-Host "[INFO] InputPath mode: skipping YouTube fetch and using existing input $DailyInput"
    }

    $CommentCount = @(Get-Content $DailyInput | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }).Count
    if ($CommentCount -le 0) {
        throw "Daily input contains 0 comments for $DisplayRange."
    }

    if ($CommentCount -lt 25) {
        Write-Warning "Daily fetch returned only $CommentCount comments for $DisplayRange. If you expect a larger sample, rerun with higher -VideosPerQuery, a wider -DaysBack window, or a more specific -Query."
    }

    Write-Host '[INFO] Step 2/4: AmandaML inference and aggregation...'
    & $PythonExe (Join-Path $Root 'src\pipeline\run_amanda_batch.py') `
        --input $DailyInput `
        --predictions-output $AmandaPred `
        --daily-output $AmandaAgg
    if ($LASTEXITCODE -ne 0) { throw 'AmandaML daily inference failed.' }

    Write-Host '[INFO] Step 3/4: MorganaDL inference and aggregation...'
    & $PythonExe (Join-Path $Root 'src\pipeline\run_dl_batch.py') `
        --input $DailyInput `
        --predictions-output $DlPred `
        --daily-output $DlAgg `
        --device $Device `
        --local-files-only
    if ($LASTEXITCODE -ne 0) { throw 'MorganaDL daily inference failed.' }

    $ReportArgs = @(
        (Join-Path $Root 'src\reporting\generate_daily_sentiment_report.py'),
        '--input', $DailyInput,
        '--amanda-agg', $AmandaAgg,
        '--dl-agg', $DlAgg,
        '--output', $HtmlReport
    )
    if ($WindowMode -eq 'SingleDay') {
        $reportDate = if ($Mode -eq 'InputOnly') { $window.Date } else { $Date }
        $ReportArgs += @('--date', $reportDate)
    }
    else {
        $reportStart = if ($Mode -eq 'InputOnly') { $window.StartDate } else { $StartDate }
        $reportEnd = if ($Mode -eq 'InputOnly') { $window.EndDate } else { $EndDate }
        $ReportArgs += @('--start-date', $reportStart, '--end-date', $reportEnd)
    }

    Write-Host '[INFO] Step 4/4: Generate HTML report...'
    & $PythonExe @ReportArgs
    if ($LASTEXITCODE -ne 0) { throw 'Daily report generation failed.' }

    Write-Host '[OK] Daily refresh completed successfully.'
    Write-Host "[INFO] Comments processed: $CommentCount"
    Write-Host "[INFO] Daily input: $DailyInput"
    Write-Host "[INFO] AmandaML predictions: $AmandaPred"
    Write-Host "[INFO] MorganaDL predictions: $DlPred"
    Write-Host "[INFO] AmandaML aggregation: $AmandaAgg"
    Write-Host "[INFO] MorganaDL aggregation: $DlAgg"
    Write-Host "[INFO] HTML report: $HtmlReport"

    if ($NoOpenReport) {
        Write-Host '[INFO] HTML report auto-open skipped by flag -NoOpenReport.'
    }
    elseif (Test-Path $HtmlReport) {
        try {
            Start-Process $HtmlReport -ErrorAction Stop | Out-Null
            Write-Host '[INFO] HTML report opened in the default browser.'
        }
        catch {
            Write-Warning "HTML report was generated but could not be opened automatically: $($_.Exception.Message)"
        }
    }
}
finally {
    if ($null -eq $OriginalYoutubeApiKey) {
        Remove-Item Env:YOUTUBE_API_KEY -ErrorAction SilentlyContinue
    }
    else {
        $env:YOUTUBE_API_KEY = $OriginalYoutubeApiKey
    }

    if ($null -eq $OriginalPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    }
    else {
        $env:PYTHONPATH = $OriginalPythonPath
    }

    Pop-Location
}



