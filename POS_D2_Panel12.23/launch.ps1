param(
    [switch]$Demo,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Continue'
$PanelDir = $PSScriptRoot
$RepoDir = Split-Path -Parent $PanelDir

function Resolve-RepoPath($value) {
    if ([string]::IsNullOrWhiteSpace([string]$value)) { return $null }
    $text = ([string]$value).Trim().Trim('"')
    $text = [Environment]::ExpandEnvironmentVariables($text)
    if (-not [System.IO.Path]::IsPathRooted($text)) {
        $text = Join-Path $RepoDir $text
    }
    try { return [System.IO.Path]::GetFullPath($text) } catch { return $null }
}

$Settings = @{}
$settingsPath = Join-Path $RepoDir 'local_settings.json'
if (Test-Path -LiteralPath $settingsPath) {
    try {
        $raw = Get-Content -LiteralPath $settingsPath -Raw -Encoding UTF8
        if ($raw -and $raw.Trim()) {
            $obj = $raw | ConvertFrom-Json
            if ($obj -is [System.Management.Automation.PSCustomObject]) {
                foreach ($p in $obj.PSObject.Properties) { $Settings[$p.Name] = $p.Value }
            }
        }
    } catch {
        Write-Host "[POS_D2 Panel] Ignoring invalid local_settings.json: $($_.Exception.Message)"
    }
}

$Candidates = New-Object System.Collections.ArrayList
$Seen = @{}

function Add-Candidate {
    param([string]$Exe, [string[]]$Pre = @(), [string]$Source = '')
    if (-not $Exe) { return }
    if ($Exe -match '\\WindowsApps\\') { return }
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return }
    $key = ($Exe.ToLowerInvariant() + '|' + ($Pre -join ' '))
    if ($Seen.ContainsKey($key)) { return }
    $Seen[$key] = $true
    [void]$Candidates.Add([pscustomobject]@{ Exe = $Exe; Pre = $Pre; Source = $Source })
}

# 1. environment variable override, then local_settings.json
if ($env:POS_D2_PYTHON) {
    $envPython = Resolve-RepoPath $env:POS_D2_PYTHON
    if ($envPython) { Add-Candidate -Exe $envPython -Source 'POS_D2_PYTHON' }
}
$cfgPython = Resolve-RepoPath $Settings['python']
if ($cfgPython) { Add-Candidate -Exe $cfgPython -Source 'local_settings.json' }

# 2. environments inside the panel directory
foreach ($name in @('.venv', 'venv', 'env')) {
    $base = Join-Path $PanelDir $name
    Add-Candidate -Exe (Join-Path $base 'Scripts\python.exe') -Source $name
    Add-Candidate -Exe (Join-Path $base 'python.exe') -Source $name
}

# 3. active conda environment
if ($env:CONDA_PREFIX) {
    Add-Candidate -Exe (Join-Path $env:CONDA_PREFIX 'python.exe') -Source 'CONDA_PREFIX'
    Add-Candidate -Exe (Join-Path $env:CONDA_PREFIX 'Scripts\python.exe') -Source 'CONDA_PREFIX'
}

# 4. rppg_env layouts near the repository
$parents = @($PanelDir, $RepoDir, (Split-Path -Parent $RepoDir))
foreach ($base in $parents) {
    foreach ($rel in @('rppg_env\rppg_env\python.exe', 'rppg_env\python.exe', 'rppg_env\rppg_env\Scripts\python.exe', 'rppg_env\Scripts\python.exe')) {
        Add-Candidate -Exe (Join-Path $base $rel) -Source 'rppg_env'
    }
}

# 5. direct child directories of the repository that look like an environment
if (Test-Path -LiteralPath $RepoDir) {
    foreach ($dir in Get-ChildItem -LiteralPath $RepoDir -Directory -ErrorAction SilentlyContinue) {
        if ($dir.Name -eq 'POS_D2_Panel') { continue }
        Add-Candidate -Exe (Join-Path $dir.FullName 'python.exe') -Source $dir.Name
        Add-Candidate -Exe (Join-Path $dir.FullName 'Scripts\python.exe') -Source $dir.Name
    }
}

# 6. python on PATH and the py launcher
foreach ($cmd in @(Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue)) {
    Add-Candidate -Exe $cmd.Source -Source 'PATH'
}
$pyLauncher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
if ($pyLauncher) {
    Add-Candidate -Exe $pyLauncher.Source -Pre @('-3.11') -Source 'py -3.11'
    Add-Candidate -Exe $pyLauncher.Source -Pre @('-3') -Source 'py -3'
}

$CheckCode = 'import PIL, numpy, scipy, cv2, openpyxl, matplotlib, tkinter, mediapipe'
function Test-Candidate($candidate) {
    $arguments = @()
    if ($candidate.Pre) { $arguments += $candidate.Pre }
    $arguments += @('-B', '-c', $CheckCode)
    try {
        $null = & $candidate.Exe @arguments 2>&1
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

$Selected = $null
foreach ($candidate in $Candidates) {
    $ok = Test-Candidate $candidate
    if ($CheckOnly) {
        $state = 'FAIL'
        if ($ok) { $state = 'OK' }
        Write-Host ("[check] {0} {1} ({2})" -f $state, $candidate.Exe, $candidate.Source)
    }
    if ($ok -and -not $Selected) {
        $Selected = $candidate
        if (-not $CheckOnly) { break }
    }
}

if (-not $Selected) {
    Write-Host ''
    Write-Host '[POS_D2 Panel] No Python with the required packages was found.'
    Write-Host 'Please create a Python 3.11 environment (with Tcl/Tk) and run:'
    Write-Host '  python -m pip install -r requirements.txt'
    Write-Host 'Or set "python" in local_settings.json / POS_D2_PYTHON to your python.exe.'
    Write-Host 'See README.md for details.'
    exit 1
}

Write-Host ("[POS_D2 Panel] Python: {0} ({1})" -f $Selected.Exe, $Selected.Source)
if ($CheckOnly) {
    $cfgVideo = Resolve-RepoPath $Settings['video']
    if ($cfgVideo) { Write-Host "[check] configured video: $cfgVideo" }
    exit 0
}

$arguments = @()
if ($Selected.Pre) { $arguments += $Selected.Pre }
$arguments += @('-B', 'studio.py')
if ($Demo) { $arguments += '--demo' }
Set-Location -LiteralPath $PanelDir
& $Selected.Exe @arguments
exit $LASTEXITCODE
