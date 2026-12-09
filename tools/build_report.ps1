param([string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$reportRoot = Join-Path $packageRoot 'report'
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $reportRoot 'rebuild' }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Choose a new output directory.' }
New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
$outputPath = (Resolve-Path -LiteralPath $OutputDirectory).Path
$env:TECTONIC_CACHE_DIR = Join-Path $outputPath 'cache'
Push-Location $reportRoot
try {
    & (Join-Path $packageRoot 'tools/report/tectonic.exe') --bundle '../tools/report/tex-bundle.zip' --outdir $outputPath main.tex
    if ($LASTEXITCODE -ne 0) { throw 'Report build failed.' }
} finally { Pop-Location }
