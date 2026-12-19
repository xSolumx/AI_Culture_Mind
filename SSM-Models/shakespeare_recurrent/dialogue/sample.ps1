# WSL, RTX 2070 SUPER. Use -Dialogue for the explicit turn policy and repetition guard.
[CmdletBinding()]
param(
    [string]$Prompt = "ROMEO:`nI pray thee, speak to me.`n`nJULIET:`n",
    [ValidateSet('exact','learned','error','trust')][string]$Mode = 'error',
    [ValidateSet(3109,3119,3137)][int]$Seed = 3109,
    [int]$SampleSeed = 41,
    [ValidateRange(0,65536)][int]$Length = 384,
    [double]$Temperature = 0.85,
    [switch]$Dialogue,
    [string]$Models = '/mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19',
    [string]$Python = '/home/local/.venvs/sm75-native-2026/bin/python'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Prompt))
$arguments = @(
    '-d', 'Ubuntu', '--cd', $repo, '--exec', 'env', 'PYTHONPATH=SSM-Models',
    'OMP_NUM_THREADS=2', $Python, '-m', 'shakespeare_recurrent.dialogue.sample',
    $Models, "$Models/dialogue", '--mode', $Mode, '--seed', $Seed,
    '--sample-seed', $SampleSeed, '--length', $Length, '--prompt-base64', $encoded,
    '--temperature', $Temperature.ToString([Globalization.CultureInfo]::InvariantCulture)
)
if ($Dialogue) { $arguments += '--dialogue' }
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "Dialogue generation failed with exit code $LASTEXITCODE" }
