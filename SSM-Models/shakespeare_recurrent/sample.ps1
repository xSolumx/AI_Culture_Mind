# Use the exported weights with the native SM75 environment in WSL.
[CmdletBinding()]
param(
    [string]$Prompt = "ROMEO:`n",
    [ValidateSet(3109, 3119, 3137)][int]$Seed = 3109,
    [int]$SampleSeed = 41,
    [ValidateRange(0, 65536)][int]$Length = 384,
    [double]$Temperature = 0.85,
    [switch]$Copy,
    [string]$Models = '/mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19/light',
    [string]$Python = '/home/local/.venvs/sm75-native-2026/bin/python'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Prompt))
$arguments = @(
    '-d', 'Ubuntu', '--cd', $repo, '--exec', 'env', 'PYTHONPATH=SSM-Models',
    'OMP_NUM_THREADS=2', $Python, '-m', 'shakespeare_recurrent.sample',
    $Models, '--seed', $Seed, '--length', $Length, '--prompt-base64', $encoded,
    '--sample-seed', $SampleSeed,
    '--temperature', $Temperature.ToString([Globalization.CultureInfo]::InvariantCulture)
)
if ($Copy) { $arguments += '--copy' }
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "Sampling failed with exit code $LASTEXITCODE" }
