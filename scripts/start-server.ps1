param(
    [string]$BindHost = "",
    [int]$Port = 0,
    [switch]$NoAutoLoad
)

$ErrorActionPreference = "Stop"
$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$GatewayDir = Join-Path $RootDir "gateway"

Push-Location $GatewayDir
try {
    if ($BindHost) { $env:GATEWAY_HOST = $BindHost }
    if ($Port -gt 0) { $env:GATEWAY_PORT = "$Port" }
    if ($NoAutoLoad) { $env:AUTO_LOAD_DEFAULT_MODEL = "false" }

    # Read .env for display if not overridden
    $effectiveHost = if ($env:GATEWAY_HOST) { $env:GATEWAY_HOST } else { "0.0.0.0" }
    $effectivePort = if ($env:GATEWAY_PORT) { $env:GATEWAY_PORT } else { "8000" }
    $envFile = Join-Path $RootDir ".env"
    if (Test-Path $envFile) {
        foreach ($line in Get-Content $envFile) {
            $t = $line.Trim()
            if ($t -match "^GATEWAY_HOST=(.+)$" -and -not $env:GATEWAY_HOST) { $effectiveHost = $Matches[1].Trim() }
            if ($t -match "^GATEWAY_PORT=(.+)$" -and -not $env:GATEWAY_PORT) { $effectivePort = $Matches[1].Trim() }
        }
    }

    Write-Host "=================================================================" -ForegroundColor Cyan
    Write-Host " LocalLLMEngine (llama.cpp OpenAI Server & Model Dashboard)" -ForegroundColor Cyan
    Write-Host " Dashboard : http://127.0.0.1:$effectivePort" -ForegroundColor Green
    Write-Host " OpenAI API: http://127.0.0.1:$effectivePort/v1" -ForegroundColor Green
    Write-Host " Bind      : ${effectiveHost}:${effectivePort}" -ForegroundColor DarkGray
    Write-Host "=================================================================" -ForegroundColor Cyan

    & uv run uvicorn app.main:app --host $effectiveHost --port $effectivePort --no-access-log --ws-ping-interval 20 --ws-ping-timeout 20
}
finally {
    Pop-Location
}
