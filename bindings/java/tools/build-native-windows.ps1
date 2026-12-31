param(
    [Parameter(Mandatory = $true)][string]$Integration,
    [Parameter(Mandatory = $true)][string]$OutputDir,
    [string]$JavaPackage = "ai.huggingface.tokenizers",
    [string]$LibraryName = "tokenizers_jni",
    [string]$Features = "http"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$bindings = $root
$repoRoot = Split-Path -Parent (Split-Path -Parent $bindings)

function Write-Step($message) { Write-Host "==> $message" }

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    $cargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
    if (Test-Path $cargo) { $env:PATH = "$(Split-Path -Parent $cargo);$env:PATH" }
}
if (-not (Get-Command javac -ErrorAction SilentlyContinue)) {
    throw "javac not found; install a JDK and add it to PATH."
}
if (-not $env:JAVA_HOME -or -not (Test-Path (Join-Path $env:JAVA_HOME "include\jni.h"))) {
    $javac = (Get-Command javac).Source
    $javaBin = Split-Path -Parent $javac
    $env:JAVA_HOME = Split-Path -Parent $javaBin
}
if (-not (Test-Path (Join-Path $env:JAVA_HOME "include\jni.h"))) {
    throw "Invalid JAVA_HOME: $env:JAVA_HOME"
}

$src = Join-Path $repoRoot "tokenizers\src"
$scanner = Join-Path $bindings "tools\rust-api-scanner\target\release\rust-api-scanner.exe"
$generatorClasses = Join-Path $bindings "tools\generator\target\classes"
$out = [System.IO.Path]::GetFullPath($OutputDir)
New-Item -ItemType Directory -Force -Path $out | Out-Null

if (-not (Test-Path $scanner)) {
    Write-Step "build Rust API scanner"
    cargo build --release --manifest-path (Join-Path $bindings "tools\rust-api-scanner\Cargo.toml")
    if ($LASTEXITCODE -ne 0) { throw "rust-api-scanner build failed with exit code $LASTEXITCODE" }
}
if (-not (Test-Path $generatorClasses)) {
    Write-Step "build Java generator"
    mvn -q -f (Join-Path $bindings "tools\generator\pom.xml") package
    if ($LASTEXITCODE -ne 0) { throw "generator build failed with exit code $LASTEXITCODE" }
}

Write-Step "scan + emit C ABI"
& $scanner pipeline $src $Integration $out $JavaPackage $LibraryName $Features
if ($LASTEXITCODE -ne 0) { throw "rust-api-scanner failed with exit code $LASTEXITCODE" }

Write-Step "build Rust shim cdylib"
Push-Location (Join-Path $bindings "rust\shim")
try {
    cargo build --release --features enabled
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }

Write-Step "generate JNI + Java bindings"
if (Test-Path (Join-Path $out "gen")) { Remove-Item -Recurse -Force (Join-Path $out "gen") }
$gson = Get-ChildItem -Path (Join-Path $env:USERPROFILE ".m2\repository\com\google\code\gson\gson") -Filter "gson-*.jar" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $gson) { throw "Gson jar not found; run mvn -f tools/generator/pom.xml package first." }
$generatorCp = "$generatorClasses;$($gson.FullName)"
java -cp $generatorCp ai.huggingface.bindings.gen.GeneratorCli (Join-Path $out "abi.json") (Join-Path $out "gen")
if ($LASTEXITCODE -ne 0) { throw "GeneratorCli failed with exit code $LASTEXITCODE" }

Write-Step "compile Java"
$classes = Join-Path $out "classes"
if (Test-Path $classes) { Remove-Item -Recurse -Force $classes }
New-Item -ItemType Directory -Force -Path $classes | Out-Null
$javaSources = Get-ChildItem -Path (Join-Path $out "gen\java") -Filter "*.java" -Recurse | ForEach-Object { $_.FullName }
& javac -d $classes @javaSources
if ($LASTEXITCODE -ne 0) { throw "javac failed with exit code $LASTEXITCODE" }

Write-Step "compile JNI DLL for windows-x86_64"
$classifier = "windows-x86_64"
$nativeFile = "$LibraryName.dll"
$nativeDir = Join-Path $out "native\$classifier"
New-Item -ItemType Directory -Force -Path $nativeDir | Out-Null

$jniSource = Join-Path $out "gen\cpp\$LibraryName.cpp"
$rustStatic = $env:TOKENIZERS_NATIVE_STATIC
if (-not $rustStatic) { $rustStatic = Join-Path $bindings "rust\shim\target\release\libnb_tokenizers.a" }
if (-not (Test-Path $jniSource)) { throw "Missing $jniSource" }
if (-not (Test-Path $rustStatic)) { throw "Missing $rustStatic; run cargo build --release in rust/shim first." }

$programFilesX86 = ${env:ProgramFiles(x86)}
if (-not $programFilesX86) { $programFilesX86 = ${env:ProgramFiles} }
$vswhere = Join-Path $programFilesX86 "Microsoft Visual Studio\Installer\vswhere.exe"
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
  /I"$env:JAVA_HOME\include" /I"$env:JAVA_HOME\include\win32" /I"$out\include" ^
  "$jniSource" "$rustStatic" "$jvmLib" ^
  /Fe:"$nativeDir\$nativeFile" || exit /b 1
"@ | Set-Content -Path $buildBat -Encoding ASCII
& cmd.exe /c $buildBat
if ($LASTEXITCODE -ne 0) { throw "MSVC JNI compilation failed with exit code $LASTEXITCODE" }

Copy-Item -Force (Join-Path $nativeDir $nativeFile) (Join-Path $out $nativeFile)
Set-Content -Path (Join-Path $out "native-classifier.txt") -Value $classifier -NoNewline -Encoding ASCII
Set-Content -Path (Join-Path $out "native-file.txt") -Value $nativeFile -NoNewline -Encoding ASCII

Write-Step "install Java binding into Maven local repository"
mvn -q -DskipTests `
  "-Dtokenizers.native.classifier=$classifier" `
  "-Dtokenizers.native.file=$nativeFile" `
  "-Dtokenizers.stage.dir=$out" `
  -f (Join-Path $bindings "java\pom.xml") install
if ($LASTEXITCODE -ne 0) { throw "mvn install failed with exit code $LASTEXITCODE" }

Write-Host "==> done: $out\$nativeFile (classifier=$classifier)"
