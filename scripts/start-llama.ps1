$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RootDir

try {
    $EnvFile = Join-Path $RootDir ".env"
    if (-not (Test-Path $EnvFile)) {
        $EnvFile = Join-Path $RootDir ".env.example"
        Write-Warning ".env not found; falling back to .env.example"
    }

    $cfg = @{}
    foreach ($line in Get-Content $EnvFile) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#")) { continue }
        $idx = $trimmed.IndexOf("=")
        if ($idx -gt 0) {
            $k = $trimmed.Substring(0, $idx).Trim()
            $v = $trimmed.Substring($idx + 1).Trim()
            $cfg[$k] = $v
        }
    }

    $LlamaBin = $cfg["LLAMA_BIN"]
    $ModelPath = $cfg["MODEL_PATH"]

    if (-not (Test-Path $LlamaBin)) {
        throw "llama-server binary not found: $LlamaBin (place llama.cpp Windows CUDA build into .\bin\llama-cpp\)"
    }
    if (-not (Test-Path $ModelPath)) {
        throw "Model GGUF not found: $ModelPath"
    }

    $argsList = @(
        "-m", $ModelPath,
        "--host", $cfg["LLAMA_HOST"],
        "--port", $cfg["LLAMA_PORT"],
        "-ngl", "999",
        "-fa", "on",
        "-cb",
        "-np", $cfg["PARALLEL_SLOTS"],
        "-c", $cfg["CTX_SIZE"],
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--temp", $cfg["TEMP"],
        "--top-p", $cfg["TOP_P"],
        "--top-k", $cfg["TOP_K"]
    )

    if ($cfg["REASONING_EFFORT"]) {
        $argsList += @("--reasoning-effort", $cfg["REASONING_EFFORT"])
    }

    if ($cfg["ENABLE_LORA"] -eq "true") {
        $LoraPath = $cfg["LORA_PATH"]
        $LoraScale = $cfg["LORA_SCALE"]
        if (-not (Test-Path $LoraPath)) {
            throw "LoRA GGUF not found: $LoraPath"
        }
        if ($LoraPath -match "^[A-Za-z]:") {
            throw "LORA_PATH must be a relative path on Windows because --lora-scaled splits on ':'."
        }
        $argsList += @("--lora-scaled", "${LoraPath}:${LoraScale}")
    }

    if ($cfg["ENABLE_DRAFTER"] -eq "true") {
        $DrafterPath = $cfg["DRAFTER_PATH"]
        if (-not (Test-Path $DrafterPath)) {
            throw "Drafter GGUF not found: $DrafterPath"
        }
        $argsList += @(
            "-md", $DrafterPath,
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", $cfg["DRAFT_N_MAX"],
            "-ngld", "999"
        )
    }

    Write-Host "Starting llama-server on http://$($cfg['LLAMA_HOST']):$($cfg['LLAMA_PORT']) ..."
    Write-Host "$LlamaBin $($argsList -join ' ')"
    & $LlamaBin @argsList
}
finally {
    Pop-Location
}
