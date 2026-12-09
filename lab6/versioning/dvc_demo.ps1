# Isolated no-SCM DVC experiment; no changes to the parent Git repository.
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$run=Join-Path $root ('lab6\runtime\dvc-demo-' + [guid]::NewGuid().ToString('N').Substring(0,8))
$remote=Join-Path $run 'remote'
$repo=Join-Path $run 'repo'
$dvc=Join-Path $root 'lab6\runtime\version-env\Scripts\dvc.exe'
New-Item -ItemType Directory -Force $remote,$repo | Out-Null
Push-Location $repo
try {
  & $dvc init --no-scm --quiet
  if ($LASTEXITCODE -ne 0) { throw 'dvc init failed' }
  Get-Content (Join-Path $root 'lab5\flink\models\replay.jsonl') -TotalCount 100 | Set-Content -Encoding utf8 sample.jsonl
  $original=(Get-FileHash sample.jsonl -Algorithm SHA256).Hash
  & $dvc add sample.jsonl --quiet
  if ($LASTEXITCODE -ne 0) { throw 'dvc add failed' }
  & $dvc remote add -d local "$remote" --quiet
  if ($LASTEXITCODE -ne 0) { throw 'dvc remote failed' }
  & $dvc push --quiet
  if ($LASTEXITCODE -ne 0) { throw 'dvc push failed' }
  Move-Item sample.jsonl (Join-Path $run 'original.jsonl')
  Move-Item '.dvc\cache' (Join-Path $run 'original-cache')
  & $dvc pull --quiet
  if ($LASTEXITCODE -ne 0) { throw 'dvc pull failed' }
  $restored=(Get-FileHash sample.jsonl -Algorithm SHA256).Hash
  if ($original -ne $restored) { throw 'DVC restored file hash differs' }
  [ordered]@{records=100; sha256=$restored; restored=$true; scope='local no-SCM DVC repo and local remote'; dvc_version=(& $dvc --version)} | ConvertTo-Json
} finally { Pop-Location }
