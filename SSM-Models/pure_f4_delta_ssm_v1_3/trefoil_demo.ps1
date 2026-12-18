# Run a verified local export using the native SM75 WSL environment.
[CmdletBinding()]
param(
    [string]$Prompt = 'ROMEO:',
    [ValidateSet(3109, 3119, 3137)][int]$Seed = 3109,
    [ValidateRange(0, 65536)][int]$Length = 384,
    [double]$Temperature = 0.85,
    [switch]$Copy,
    [string]$Models = '/mnt/c/Users/HaydenLocal/Downloads/trefoil-sm75-2026-12-18/cohort',
    [string]$Python = '/home/local/.venvs/sm75-native-2026/bin/python'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
# Base64 keeps punctuation and quoted dialogue out of WSL shell parsing.
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Prompt))
$arguments = @(
    '-d', 'Ubuntu', '--cd', $repo, '--exec', 'env', 'PYTHONPATH=SSM-Models',
    'OMP_NUM_THREADS=4', $Python, '-m', 'pure_f4_delta_ssm_v1_3.trefoil_demo',
    $Models, '--seed', $Seed, '--length', $Length, '--prompt-base64', $encoded,
    '--temperature', $Temperature.ToString([Globalization.CultureInfo]::InvariantCulture)
)
if ($Copy) { $arguments += '--copy' }
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "Trefoil demo failed with exit code $LASTEXITCODE" }
