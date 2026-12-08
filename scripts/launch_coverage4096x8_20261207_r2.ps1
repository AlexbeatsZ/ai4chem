param([switch]$Worker)
$ErrorActionPreference='Stop'
$project=Split-Path -Parent $PSScriptRoot
$runtime=Join-Path $project 'results\coordination\coverage4096x8-20261207-r2'
New-Item -ItemType Directory -Force -Path $runtime | Out-Null
$science=Join-Path $project 'results\coverage4096x8-20261207-r2\state.json'
if(-not $Worker){
  if(Test-Path $science){throw 'Existing scientific evidence: refuse duplicate dispatch or implicit restart.'}
  $active=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -like '*launch_coverage4096x8_20261207_r2.ps1*' -and $_.CommandLine -like '*-Worker*' })
  if($active.Count -gt 0){throw 'Dedicated WMI queue owner already exists.'}
  $gpuOutput=(& nvidia-smi.exe --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  if($LASTEXITCODE -ne 0){throw 'NVIDIA GPU unavailable.'}
  $memory=[int]($gpuOutput -split ',')[0].Trim()
  if($memory -gt 4096){throw "GPU in use: $memory MiB. Refusing competing job."}
  $powershell=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
  $cmd="`"$powershell`" -NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Worker"
  $startup=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
  $created=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd;CurrentDirectory=$project;ProcessStartupInformation=$startup}
  if($created.ReturnValue -ne 0){throw "WMI owner create failed $($created.ReturnValue)"}
  [ordered]@{host='OMEN';owner_pid=$created.ProcessId;study='coverage4096x8-20261207-r2';started_at_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json
  return
}
if(Test-Path $science){throw 'State already exists; not resuming.'}
$wslRoot=(& wsl.exe -d Ubuntu-24.04 -- wslpath -a $project.Replace('\','/')).Trim()
if($LASTEXITCODE -ne 0 -or -not $wslRoot.StartsWith('/')){throw 'WSL project path resolution failed.'}
$log=Join-Path $runtime 'owner.log'
$err=Join-Path $runtime 'owner.err'
if(Test-Path $log){throw 'Existing log; refusing to overwrite.'}
$proc=Start-Process -FilePath (Join-Path $env:WINDIR 'System32\wsl.exe') -ArgumentList @('-d','Ubuntu-24.04','--','bash',"$wslRoot/scripts/run_coverage4096x8_20261207_r2.sh") -WorkingDirectory $project -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $err -PassThru
$record=[ordered]@{host='OMEN';owner_pid=$PID;wsl_pid=$proc.Id;started_at_utc=[DateTime]::UtcNow.ToString('o');log=$log;error_log=$err;status='running'}
$record|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $runtime 'launch.json') -Encoding UTF8
$proc.WaitForExit()
$record['exit_code']=$proc.ExitCode
$record['finished_at_utc']=[DateTime]::UtcNow.ToString('o')
$record['status']=if($proc.ExitCode -eq 0){'terminal'}else{'failed'}
$record|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $runtime 'launch.json') -Encoding UTF8
