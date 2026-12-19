# Two names and one opening turn are supplied. Later speeches are model-selected.
[CmdletBinding()]
param(
    [string]$Prompt = "JULIET:`nWilt thou be gone? it is not yet near day.`n`nROMEO:`n",
    [ValidateSet('anchor','neural','hybrid','restricted','word')][string]$Mode = 'anchor',
    [ValidateSet('jepa3','jepa1','byte3','byte1')][string]$Arm = 'jepa3',
    [ValidateSet(3109,3119,3137)][int]$Seed = 3109,
    [int]$SampleSeed = 41,
    [ValidateRange(1,32)][int]$Count = 4,
    [ValidateRange(8,1024)][int]$Batch = 384,
    [double]$Temperature = 0.77,
    [switch]$Sources,
    [string]$Models = '/mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19',
    [string]$Python = '/home/local/.venvs/sm75-native-2026/bin/python'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Prompt.Replace("`r`n", "`n")))
$arguments = @(
    '-d', 'Ubuntu', '--cd', $repo, '--exec', 'env', 'PYTHONPATH=SSM-Models',
    'OMP_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=1', $Python, '-m', 'shakespeare_recurrent.dialogue.plan.sample',
    $Models, "$Models/dialogue", "$Models/dialogue/plan", '--arm', $Arm, '--mode', $Mode, '--seed', $Seed,
    '--sample-seed', $SampleSeed, '--count', $Count, '--batch', $Batch, '--encoded', $encoded,
    '--temperature', $Temperature.ToString([Globalization.CultureInfo]::InvariantCulture)
)
if ($Sources) { $arguments += '--sources' }
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "Dialogue generation failed with exit code $LASTEXITCODE" }
