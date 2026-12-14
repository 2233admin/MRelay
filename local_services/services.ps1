# Local-only Windows service helper. No installation, elevation, firewall or profile edits.
[CmdletBinding()]
param(
    [ValidateSet('Status','Start','Stop','Register')]
    [string]$Action = 'Status',
    [ValidateSet('All','Llama','Comfy')]
    [string]$Service = 'All',
    [ValidateRange(0,2147483647)][int]$ProcessId = 0,
    [string]$StateDir = (Join-Path $env:LOCALAPPDATA 'MRelay\services'),
    [string]$LlamaExe = 'F:\models\llama\llama-server.exe',
    [string]$Model = 'D:\models\Qwen3.8-4B-Distill\Qwen3.8-4B-Q4_K_M.gguf',
    [string]$ComfyRoot = 'F:\AI\ComfyUI_windows_portable',
    [ValidateRange(1,65535)][int]$LlamaPort = 8917,
    [ValidateRange(1,65535)][int]$ComfyPort = 8192
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($Action -eq 'Register' -and ($Service -eq 'All' -or $ProcessId -lt 1)) {
    throw 'Register requires -Service Llama or Comfy and -ProcessId <PID>.'
}
if ($Action -ne 'Register' -and $ProcessId) { throw 'Only Register accepts a PID.' }
if ($LlamaPort -eq $ComfyPort) { throw 'The ports must be different.' }
$StateDir = [IO.Path]::GetFullPath($StateDir)
$ComfyRoot = [IO.Path]::GetFullPath($ComfyRoot)
$LlamaExe = [IO.Path]::GetFullPath($LlamaExe)
$Model = [IO.Path]::GetFullPath($Model)

function Get-LocalListeners([int]$Port) {
    [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object { $_.Port -eq $Port }
}

function Get-CommandHash([string]$CommandLine) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        return [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($CommandLine)))
    } finally { $sha.Dispose() }
}

function Get-ServiceIdentity([System.Diagnostics.Process]$Process, [string]$Name, [string]$Exe, [int]$Port) {
    # Hold a handle throughout validation and termination, preventing PID reuse.
    $null = $Process.Handle
    $info = Get-CimInstance -ClassName Win32_Process -Filter "ProcessId = $($Process.Id)"
    if (!$info -or !$info.ExecutablePath -or !$info.CommandLine -or $Process.HasExited) {
        throw "Cannot verify live $Name process."
    }
    if ([IO.Path]::GetFullPath($info.ExecutablePath) -ne $Exe) {
        throw "$Name executable mismatch. No action taken."
    }
    $cmd = $info.CommandLine.Replace('"', '').Replace('\','/')
    $hostFlag = if ($Name -eq 'Llama') { '--host' } else { '--listen' }
    if ($cmd -notmatch "(?:^|\s)$hostFlag\s+127\.0\.0\.1(?:\s|$)" -or
        $cmd -notmatch "(?:^|\s)--port\s+$Port(?:\s|$)") {
        throw "$Name loopback address or port mismatch."
    }
    if ($Name -eq 'Llama') {
        $modelPattern = [regex]::Escape($Model.Replace('\','/'))
        if ($cmd -notmatch "(?:^|\s)-m\s+$modelPattern(?:\s|$)" -or
            $cmd -notmatch '(?:^|\s)--offline(?:\s|$)' -or
            $cmd -notmatch '(?:^|\s)--alias\s+mrelay-local(?:\s|$)') {
            throw 'Llama model, alias or offline flag mismatch.'
        }
    } else {
        if ($cmd -notmatch '(?:\s|/)ComfyUI/main\.py(?:\s|$)' -or
            $cmd -notmatch '(?:^|\s)--disable-api-nodes(?:\s|$)' -or
            $cmd -notmatch '(?:^|\s)--disable-all-custom-nodes(?:\s|$)') {
            throw 'Comfy entry point or isolation flags mismatch.'
        }
    }
    [pscustomobject]@{
        name = $Name
        pid = $Process.Id
        created = $Process.StartTime.ToUniversalTime().ToString('o')
        executable = $Exe
        port = $Port
        commandHash = Get-CommandHash $info.CommandLine
    }
}

function Save-Registration($Record, [string]$File) {
    $bytes = [Text.Encoding]::UTF8.GetBytes(($Record | ConvertTo-Json -Compress))
    $stream = [IO.File]::Open($File, 'CreateNew', 'Write', 'None')
    try { $stream.Write($bytes, 0, $bytes.Length) } finally { $stream.Dispose() }
}

function Start-LocalProcess([string]$Name, [string]$Exe, [int]$Port) {
    if (!(Test-Path -LiteralPath $Exe -PathType Leaf)) { throw "Missing $Exe" }
    if ($Name -eq 'Llama') {
        if (!(Test-Path -LiteralPath $Model -PathType Leaf)) { throw "Missing $Model" }
        $cwd = Split-Path -LiteralPath $Exe
        $arguments = @('-m', ('"' + $Model + '"'), '--host','127.0.0.1','--port',$Port,
            '--offline','--no-webui','--reasoning','off','--parallel','2','-c','8192','--alias','mrelay-local')
    } else {
        $cwd = $ComfyRoot
        if (!(Test-Path -LiteralPath (Join-Path $cwd 'ComfyUI\main.py') -PathType Leaf)) {
            throw "Missing ComfyUI/main.py in $cwd"
        }
        $arguments = @('-s','ComfyUI/main.py','--listen','127.0.0.1','--port',$Port,
            '--disable-auto-launch','--disable-api-nodes','--disable-all-custom-nodes','--database-url','sqlite:///:memory:')
        foreach ($kind in 'output','input','temp') {
            $dir = Join-Path $StateDir "comfy\$kind"
            $null = [IO.Directory]::CreateDirectory($dir)
            $arguments += @("--$kind-directory", ('"' + $dir + '"'))
        }
    }
    $prefix = Join-Path $StateDir ("$Name-" + [guid]::NewGuid().ToString('N'))
    $previousHub = $env:HF_HUB_OFFLINE
    $previousTransformers = $env:TRANSFORMERS_OFFLINE
    try {
        $env:HF_HUB_OFFLINE = '1'
        $env:TRANSFORMERS_OFFLINE = '1'
        Start-Process -FilePath $Exe -ArgumentList $arguments -WorkingDirectory $cwd -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "$prefix.out.log" -RedirectStandardError "$prefix.err.log"
    } finally {
        $env:HF_HUB_OFFLINE = $previousHub
        $env:TRANSFORMERS_OFFLINE = $previousTransformers
    }
}

function Invoke-LocalService([string]$Name, [string]$Exe, [int]$Port) {
    $file = Join-Path $StateDir "$Name.json"
    $occupied = @(Get-LocalListeners $Port).Count -gt 0
    if ($Action -eq 'Start' -and $occupied) {
        Write-Output "$Name port $Port occupied. Skipped."
        return
    }
    $proc = $null
    $lock = $null
    try {
        if ($Action -ne 'Status') {
            $null = [IO.Directory]::CreateDirectory($StateDir)
            $lock = [IO.File]::Open("$file.lock", 'OpenOrCreate','ReadWrite','None')
        }
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            $saved = Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json
            # PowerShell 7 parses ISO timestamps as DateTime, whereas 5.1 keeps strings.
            if ($saved.created -is [datetime]) {
                $saved.created = $saved.created.ToUniversalTime().ToString('o')
            }
            if ($saved.name -ne $Name -or $saved.executable -ne $Exe -or $saved.port -ne $Port) {
                throw "$Name settings differ from registration. Supply the original paths and ports."
            }
            $proc = Get-Process -Id ([int]$saved.pid) -ErrorAction SilentlyContinue
            if ($proc -and $proc.StartTime.ToUniversalTime().ToString('o') -eq $saved.created) {
                $identity = Get-ServiceIdentity $proc $Name $Exe $Port
                if ($identity.commandHash -ne $saved.commandHash -or $identity.created -ne $saved.created) {
                    throw "$Name process changed. No action taken."
                }
                if ($Action -eq 'Stop') {
                    $proc.Kill()
                    if (!$proc.WaitForExit(10000)) { throw "$Name did not exit. Registration retained." }
                    Remove-Item -LiteralPath $file
                    Write-Output "$Name stopped PID $($saved.pid)."
                } elseif ($Action -eq 'Register' -and $ProcessId -ne $proc.Id) {
                    throw "$Name already tracks a different PID."
                } else {
                    Write-Output "$Name registered PID $($proc.Id), port $Port occupied=$occupied."
                }
                return
            }
            Write-Output "$Name stale registration; no process stopped."
            if ($Action -eq 'Status') { return }
            Remove-Item -LiteralPath $file
            if ($proc) { $proc.Dispose(); $proc = $null }
        }
        if ($Action -in 'Status','Stop') {
            Write-Output "$Name unregistered, port $Port occupied=$occupied. No action."
            return
        }
        if ($Action -eq 'Register') {
            $proc = Get-Process -Id $ProcessId
            $listeners = @(Get-NetTCPConnection -State Listen -LocalPort $Port -OwningProcess $ProcessId)
            if (!$listeners.Count -or @($listeners | Where-Object { $_.LocalAddress -ne '127.0.0.1' }).Count) {
                throw "$Name PID $ProcessId is not listening exclusively on 127.0.0.1:$Port."
            }
        } else {
            if (@(Get-LocalListeners $Port).Count) { Write-Output "$Name port $Port occupied. Skipped."; return }
            $proc = Start-LocalProcess $Name $Exe $Port
        }
        Write-Output "$Name $Action PID $($proc.Id), 127.0.0.1:$Port."
        $record = Get-ServiceIdentity $proc $Name $Exe $Port
        Save-Registration $record $file
        Write-Output "$Name PID $($proc.Id) recorded. Use Status to check port state."
    } finally {
        if ($proc) { $proc.Dispose() }
        if ($lock) { $lock.Dispose() }
    }
}

$failed = $false
foreach ($name in 'Llama','Comfy') {
    if ($Service -notin @('All',$name)) { continue }
    try {
        if ($name -eq 'Llama') {
            Invoke-LocalService $name $LlamaExe $LlamaPort
        } else {
            Invoke-LocalService $name (Join-Path $ComfyRoot 'python_embeded\python.exe') $ComfyPort
        }
    } catch {
        $failed = $true
        Write-Warning "$name $Action failed. $($_.Exception.Message)"
    }
}
if ($failed) { throw 'One or more operations failed. See warning above.' }
