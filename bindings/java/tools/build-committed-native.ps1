param(
    [Parameter(Mandatory = $true)][string]$OutputDir,
    [string]$LibraryName = "tokenizers_jni"
)

$ErrorActionPreference = "Stop"

$bindings = Split-Path -Parent $PSScriptRoot
if (-not (Get-Command javac -ErrorAction SilentlyContinue)) {
    throw "javac not found; install a JDK and add it to PATH."
}
if (-not $env:JAVA_HOME -or -not (Test-Path (Join-Path $env:JAVA_HOME "include\jni.h"))) {
    $env:JAVA_HOME = Split-Path -Parent (Split-Path -Parent (Get-Command javac).Source)
}
if (-not (Test-Path (Join-Path $env:JAVA_HOME "include\jni.h"))) {
    throw "Invalid JAVA_HOME: $env:JAVA_HOME"
}

$out = [System.IO.Path]::GetFullPath($OutputDir)
$classifier = "windows-x86_64"
$nativeFile = "$LibraryName.dll"
$nativeDir = Join-Path $out "native\$classifier"
New-Item -ItemType Directory -Force -Path $nativeDir | Out-Null

$jniSource = Join-Path $bindings "native\gen\cpp\$LibraryName.cpp"
$headerDir = Join-Path $bindings "native\include"
$staticArchive = $env:TOKENIZERS_NATIVE_STATIC
if (-not $staticArchive) { $staticArchive = Join-Path $bindings "native\lib\$LibraryName.a" }
if (-not (Test-Path $jniSource)) { throw "Missing $jniSource" }
if (-not (Test-Path (Join-Path $headerDir "tokenizers_jni.h"))) { throw "Missing tokenizers_jni.h under $headerDir" }
if (-not (Test-Path $staticArchive)) { throw "Missing $staticArchive" }

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not $vswhere) { $vswhere = Join-Path $env:ProgramFiles "Microsoft Visual Studio\Installer\vswhere.exe" }
$vcvarsall = $null
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -property installationPath
    $candidate = Join-Path $vsInstall "VC\Auxiliary\Build\vcvarsall.bat"
    if (Test-Path $candidate) { $vcvarsall = $candidate }
}
if (-not $vcvarsall -and (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $clPath = (Get-Command cl.exe).Source
    $vsInstall = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $clPath))
    $candidate = Join-Path $vsInstall "VC\Auxiliary\Build\vcvarsall.bat"
    if (Test-Path $candidate) { $vcvarsall = $candidate }
}
if (-not $vcvarsall) {
    throw "Visual Studio Build Tools not found. Install VS 2022 C++ workload or run this script from a Developer PowerShell."
}

$buildBat = Join-Path $out "compile-jni-windows.bat"
$jvmLib = Join-Path $env:JAVA_HOME "lib\jvm.lib"
@"
@echo off
call "$vcvarsall" x64 || exit /b 1
cl /nologo /LD /O2 /EHsc /MD ^
  /I"$env:JAVA_HOME\include" /I"$env:JAVA_HOME\include\win32" /I"$headerDir" ^
  "$jniSource" "$staticArchive" "$jvmLib" ^
  /Fe:"$nativeDir\$nativeFile" || exit /b 1
"@ | Set-Content -Path $buildBat -Encoding ASCII
& cmd.exe /c $buildBat
if ($LASTEXITCODE -ne 0) { throw "MSVC JNI compilation failed with exit code $LASTEXITCODE" }

Copy-Item -Force (Join-Path $nativeDir $nativeFile) (Join-Path $out $nativeFile)
Set-Content -Path (Join-Path $out "native-classifier.txt") -Value $classifier -NoNewline -Encoding ASCII
Set-Content -Path (Join-Path $out "native-file.txt") -Value $nativeFile -NoNewline -Encoding ASCII

Write-Host "==> done: $out\$nativeFile (classifier=$classifier)"
