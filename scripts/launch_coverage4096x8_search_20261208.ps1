param([switch]$Worker)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$out=Join-Path $root 'results\coordination\coverage4096x8-search-20261208'
$state=Join-Path $out 'state.json'
if(-not (Test-Path $out)){throw 'Missing frozen search protocol or dispatch directory.'}
if(Test-Path $state){throw 'Existing scientific state: refuse restart.'}
if(-not $Worker){
  $owners=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -like '*launch_coverage4096x8_search_20261208.ps1*' -and $_.CommandLine -like '*-Worker*' })
  if($owners.Count -gt 0){throw 'Existing active scientific owner.'}
  $exe=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
  $command="`"$exe`" -NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Worker"
  $startup=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
  $created=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$command;CurrentDirectory=$root;ProcessStartupInformation=$startup}
  if($created.ReturnValue -ne 0){throw "WMI failed with $($created.ReturnValue)"}
  [ordered]@{host='OMEN';study='coverage4096x8-search-20261208';owner_pid=$created.ProcessId;status='queued_after_training';started_at_utc=[DateTime]::UtcNow.ToString('o')}|ConvertTo-Json
  return
}
$linux=(& wsl.exe -d Ubuntu-24.04 -- wslpath -a $root.Replace('\','/')).Trim()
if($LASTEXITCODE -ne 0 -or -not $linux.StartsWith('/')){throw 'WSL project path resolution failed.'}
$stdout=Join-Path $out 'owner.log'
$stderr=Join-Path $out 'owner.err'
if(Test-Path $stdout){throw 'Existing owner log: refuse duplicate.'}
$p=Start-Process -FilePath (Join-Path $env:WINDIR 'System32\wsl.exe') `
  -ArgumentList @('-d','Ubuntu-24.04','--','bash',"$linux/scripts/run_coverage4096x8_search_20261208.sh") `
  -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
$record=[ordered]@{host='OMEN';owner_pid=$PID;wsl_pid=$p.Id;started_at_utc=[DateTime]::UtcNow.ToString('o');status='waiting_after_training';stdout=$stdout;stderr=$stderr}
$receipt=Join-Path $out 'launch.json'
$record|ConvertTo-Json|Set-Content -LiteralPath $receipt -Encoding UTF8
$p.WaitForExit()
$record['exit_code']=$p.ExitCode
$record['finished_at_utc']=[DateTime]::UtcNow.ToString('o')
$record['status']=if($p.ExitCode -eq 0){'terminal'}else{'failed'}
$record|ConvertTo-Json|Set-Content -LiteralPath $receipt -Encoding UTF8
