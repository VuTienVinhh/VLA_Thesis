param([switch]$Apply)
$ErrorActionPreference = 'Stop'
$dl = Join-Path $env:USERPROFILE 'Downloads'
$web = Join-Path $dl 'VLA_VELOCITY_STREAM_V1\vla_web_oneclick'
$py = Join-Path $dl 'LightNav_Local_PC_v1\.ai_venv\Scripts\python.exe'
$archive = Join-Path $env:USERPROFILE 'VLA_ARCHIVE_BEFORE_R22'
if (!(Test-Path -LiteralPath $py -PathType Leaf)) { throw "Python missing: $py" }
$opts = @('--web', $web, '--downloads', $dl, '--archive-root', $archive)
if ($Apply) { $opts += '--apply' }
& $py -X utf8 (Join-Path $PSScriptRoot 'restore.py') @opts
if ($LASTEXITCODE -ne 0) { throw 'R22 restore failed. Do not start robot.' }
