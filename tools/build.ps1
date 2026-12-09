param(
    [Parameter(Mandatory=$true)][string]$Build,
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$OutputRoot = '',
    [string]$VcVars = ''
)
$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$catalog = Get-Content -LiteralPath (Join-Path $packageRoot 'catalog.json') -Raw | ConvertFrom-Json
$selectedBuild = $catalog.builds.PSObject.Properties[$Build]
if (-not $selectedBuild) { throw "Unknown build. Choose a key in catalog.json builds." }
if (-not $CudaRoot) { throw 'Set CUDA_PATH or supply -CudaRoot for CUDA 12.6.' }
$nvccPath = Join-Path $CudaRoot 'bin/nvcc.exe'
if (-not (Test-Path -LiteralPath $nvccPath)) { throw "NVCC not found: $nvccPath" }
if (-not $VcVars) {
    $vswherePath = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswherePath)) { throw 'Supply -VcVars with vcvars64.bat.' }
    $vsInstall = & $vswherePath -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsInstall) { throw 'Visual Studio C++ Build Tools not found.' }
    $VcVars = Join-Path $vsInstall 'VC/Auxiliary/Build/vcvars64.bat'
}
if (-not $OutputRoot) { $OutputRoot = Join-Path $packageRoot 'rebuilt' }
$buildDir = [IO.Path]::GetFullPath((Join-Path $OutputRoot $Build))
$protectedDirs = @('experiments','report','software','manifests','tools')
foreach ($name in $protectedDirs) {
    $protectedPath = [IO.Path]::GetFullPath((Join-Path $packageRoot $name)).TrimEnd('\')
    if ($buildDir -eq $protectedPath -or $buildDir.StartsWith($protectedPath+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Build output cannot replace archived files.' }
}
if (Test-Path -LiteralPath $buildDir) { throw "Build directory already exists: $buildDir" }
New-Item -ItemType Directory -Path $buildDir | Out-Null
$tempDir = Join-Path $buildDir 'temp'
New-Item -ItemType Directory -Path $tempDir | Out-Null
$sourcePath = Join-Path $packageRoot $selectedBuild.Value.entry
$outputExe = Join-Path $buildDir 'solver.exe'
$commandPath = Join-Path $buildDir 'build.cmd'
$lines = @('@echo off', ('call "'+$VcVars+'"'), 'if errorlevel 1 exit /b 1', ('set "TEMP='+$tempDir+'"'), ('set "TMP='+$tempDir+'"'), ('"'+$nvccPath+'" -std=c++17 -arch=sm_89 --fmad=false -O2 "'+$sourcePath+'" -o "'+$outputExe+'"'), 'exit /b %errorlevel%')
Set-Content -LiteralPath $commandPath -Value $lines -Encoding Ascii
& cmd.exe /d /c $commandPath > (Join-Path $buildDir 'build.log') 2>&1
$code = $LASTEXITCODE
if ($code -ne 0) { throw "Build failed. See $buildDir/build.log" }
Write-Output $outputExe
