# Measure a Windows PC with an NVIDIA GPU for the AI Energy hardware library.
#
# Paste this into PowerShell as one line:
#
#   irm https://raw.githubusercontent.com/ClydeLartey97/AI-Data/main/optimisation-software/scripts/measure_pc.ps1 | iex
#
# It needs only Windows, PowerShell and the normal NVIDIA display driver. It
# brings its own Python and PyTorch in a temporary folder, runs for about 35
# minutes, saves one JSON file to the Desktop and deletes everything else.
# No administrator rights are needed: nvidia-smi reads board power without
# them.
#
# Settings, set before the line above:
#   $env:QUICK = "1"              speed tests only, one run, a few minutes
#   $env:NO_MODEL = "1"           leave out the language-model test
#   $env:SUSTAINED_MINUTES = "5"  length of the long test (default 15)

& {
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072

$RawCollector = "https://raw.githubusercontent.com/ClydeLartey97/AI-Data/main/optimisation-software/scripts/measure_this_pc.py"
$UvInstaller = "https://astral.sh/uv/0.12.9/install.ps1"
$Transformers = "transformers==5.27.1"
# Short folder names: PyTorch has deep paths and Windows limits a path to
# 260 characters unless long paths are switched on.
$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("aie-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
$Desktop = [Environment]::GetFolderPath("Desktop")

if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
    $Graphics = @(Get-CimInstance Win32_VideoController | ForEach-Object {
        [ordered]@{
            name = $_.Name
            driver_version = $_.DriverVersion
            video_processor = $_.VideoProcessor
        }
    })
    $Processor = Get-CimInstance Win32_Processor | Select-Object -First 1
    $Inventory = [ordered]@{
        schema = "ai-energy-hardware-measurement-v1"
        collector_version = "3.0"
        measurement_id = [guid]::NewGuid().ToString()
        status = "rejected"
        platform = "windows-inventory-only"
        captured_at = [DateTime]::UtcNow.ToString("o")
        host = [ordered]@{
            os = (Get-CimInstance Win32_OperatingSystem).Caption
            cpu = $Processor.Name
            logical_cores = $Processor.NumberOfLogicalProcessors
            graphics = $Graphics
        }
        validation = [ordered]@{
            accepted = $false
            stage = "preflight"
            blockers = @("nvidia-smi was not found; no supported NVIDIA measurement path is available")
            cautions = @("Install the normal NVIDIA display driver if this computer has an NVIDIA GPU")
            eligible_metrics = [ordered]@{ throughput = $false; energy = $false }
        }
        summary = [ordered]@{}
        runs = @()
    }
    $Stamp = [DateTime]::UtcNow.ToString("yyyyMMdd-HHmmss")
    $InventoryPath = Join-Path $Desktop ("measurement-windows-inventory-" + $Stamp + ".json")
    $InventoryJson = $Inventory | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText(
        $InventoryPath, $InventoryJson, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "No NVIDIA driver was found, so the GPU cannot be measured."
    Write-Host "A list of this computer's hardware was saved instead. Send back this file:"
    Write-Host "  $InventoryPath"
    return
}

New-Item -ItemType Directory -Path $WorkDir | Out-Null
try {
    $Collector = $null
    if ($PSScriptRoot) {
        $Local = Join-Path $PSScriptRoot "measure_this_pc.py"
        if (Test-Path $Local) { $Collector = $Local }
    }
    if (-not $Collector) {
        $Collector = Join-Path $WorkDir "measure_this_pc.py"
        Invoke-WebRequest -UseBasicParsing -Uri $RawCollector -OutFile $Collector
    }

    Write-Host "Getting a temporary Python. Nothing is installed on this PC."
    $Installer = Join-Path $WorkDir "install-uv.ps1"
    Invoke-WebRequest -UseBasicParsing -Uri $UvInstaller -OutFile $Installer
    $env:UV_UNMANAGED_INSTALL = Join-Path $WorkDir "u"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Installer | Out-Null
    $Uv = Join-Path $env:UV_UNMANAGED_INSTALL "uv.exe"
    if (-not (Test-Path $Uv)) { throw "The temporary Python could not be installed." }

    $env:UV_CACHE_DIR = Join-Path $WorkDir "c"
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $WorkDir "p"
    $env:UV_NO_CONFIG = "1"
    $env:HF_HOME = Join-Path $WorkDir "hf"
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
    $env:PYTHONUTF8 = "1"
    $env:AI_ENERGY_BENCH_VENV = "zero-setup-launcher"
    $Venv = Join-Path $WorkDir "v"
    $Py = Join-Path $Venv "Scripts\python.exe"
    & $Uv venv --quiet --python 3.12 $Venv
    if ($LASTEXITCODE -ne 0) { throw "The temporary Python could not be set up." }
    & $Uv pip install --quiet --python $Py psutil
    if ($LASTEXITCODE -ne 0) { throw "The temporary Python could not be set up." }

    Write-Host "Checking the PC is quiet enough to measure..."
    & $Py $Collector --check-only --output $Desktop
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "Nothing was measured and nothing large was downloaded."
        Write-Host "Follow the message above, then paste the same line again."
        return
    }

    $Extra = @()
    if ($env:QUICK -eq "1") { $Extra += "--quick" }
    if ($env:NO_MODEL -eq "1") { $Extra += "--no-model" }
    if ($env:SUSTAINED_MINUTES) { $Extra += @("--sustained-minutes", $env:SUSTAINED_MINUTES) }

    Write-Host ""
    Write-Host "Downloading PyTorch for this driver (about 3 GB). This takes a few minutes."
    & $Uv pip install --quiet --python $Py --torch-backend auto torch $Transformers
    if ($LASTEXITCODE -ne 0) {
        Write-Host "The model library would not install with this driver's PyTorch."
        Write-Host "Carrying on without the model test."
        & $Uv pip install --quiet --python $Py --torch-backend auto torch
        if ($LASTEXITCODE -ne 0) { throw "PyTorch could not be installed." }
        $Extra += "--no-model"
    }

    Write-Host ""
    Write-Host "Measuring. This takes about 35 minutes. Leave the PC plugged in"
    Write-Host "and close other programs. It will not go to sleep while this runs."
    $PathFile = Join-Path $WorkDir "result-path.txt"
    & $Py $Collector --output $Desktop --result-path-file $PathFile @Extra
    Write-Host ""
    if (Test-Path $PathFile) {
        $Result = (Get-Content -Raw $PathFile).Trim()
        Write-Host "Done. Send back this file:"
        Write-Host "  $Result"
    } else {
        Write-Host "The measurement stopped before saving a result. Send back the text above."
    }
}
catch {
    Write-Host "The measurement could not run: $($_.Exception.Message)"
}
finally {
    Set-Location $env:USERPROFILE
    if (Test-Path $WorkDir) {
        Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
}
