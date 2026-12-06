param(
    [ValidateSet('Connect', 'Windows', 'Share')][string]$Mode = 'Connect',
    [ValidateSet('Arms', 'Cameras')][string]$Family = 'Arms'
)

$ErrorActionPreference = 'Stop'
$usb = Join-Path $env:ProgramFiles 'usbipd-win\usbipd.exe'
$devices = if ($Family -eq 'Cameras') {
    [ordered]@{
        Wrist = 'USB\VID_0C45&PID_6366\SN0001'
        Side = 'USB\VID_8086&PID_0AD3\310423022922'
        Top = 'USB\VID_8086&PID_0AD3\344223022162'
    }
} else {
    [ordered]@{
        Leader = 'USB\VID_1A86&PID_55D3\5C93150352'
        Follower = 'USB\VID_1A86&PID_55D3\5C94083107'
    }
}
if ($Family -eq 'Cameras') {
    # A D415 advertises its ASIC serial over USB and its camera serial in Studio.
    $studioSerials = @{ Wrist = 'SN0001'; Side = '409522061795'; Top = '243722064948' }
    $prefs = Join-Path $env:USERPROFILE '.duplo-capture.json'
    if ((Test-Path -LiteralPath $prefs) -and (Get-Content -Raw -LiteralPath $prefs | ConvertFrom-Json).swapped) {
        $devices['Side'], $devices['Top'] = $devices['Top'], $devices['Side']
        $studioSerials['Side'], $studioSerials['Top'] = $studioSerials['Top'], $studioSerials['Side']
    }
}
if (-not (Test-Path -LiteralPath $usb)) {
    throw 'Install usbipd-win with winget install --interactive --exact dorssel.usbipd-win.'
}

function Get-RigDevice([string]$Role) {
    $state = & $usb state
    if ($LASTEXITCODE -ne 0) { throw 'Could not read the USB sharing service.' }
    $instance = $devices[$Role]
    $device = ($state | ConvertFrom-Json).Devices | Where-Object { $_.InstanceId -eq $instance -and $_.BusId }
    if (-not $device -and $Family -eq 'Arms') { throw "Connect the $Role SO-101 controller ($instance) and retry." }
    return $device
}

$present = @($devices.Keys | Where-Object { Get-RigDevice $_ })
if (-not $present) { throw "Connect the $Family USB devices and retry." }

if ($Mode -eq 'Share') {
    foreach ($role in $present) {
        $device = Get-RigDevice $role
        if (-not $device.PersistedGuid) {
            & $usb bind --busid $device.BusId
            if ($LASTEXITCODE -ne 0) { throw "Could not share the $role USB device." }
        }
    }
    exit 0
}

if ($Mode -eq 'Connect') {
    $unshared = $present | ForEach-Object { Get-RigDevice $_ } | Where-Object { -not $_.PersistedGuid }
    if ($unshared) {
        $argsForAdmin = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $PSCommandPath + '"'), '-Mode', 'Share', '-Family', $Family)
        $sharing = Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -Wait -PassThru -ArgumentList $argsForAdmin
        if ($sharing.ExitCode -ne 0) { throw "Windows could not share the $Family USB devices." }
    }
}

foreach ($role in $present) {
    $device = Get-RigDevice $role
    if (-not $device) { throw "$role was unplugged. Reconnect and retry." }
    if ($Mode -eq 'Connect' -and -not $device.ClientIPAddress) {
        & $usb attach --wsl Ubuntu-24.04 --busid $device.BusId
        if ($LASTEXITCODE -ne 0) { throw "Could not attach $role to Ubuntu." }
    } elseif ($Mode -eq 'Windows' -and $device.ClientIPAddress) {
        & $usb detach --busid $device.BusId
        if ($LASTEXITCODE -ne 0) { throw "Could not return $role to Windows." }
    }
}

if ($Mode -eq 'Connect' -and $Family -eq 'Arms') {
    foreach ($role in $present) {
        $serial = $devices[$role].Split('\')[-1]
        $device = $null
        for ($attempt = 0; $attempt -lt 10 -and -not $device; $attempt++) {
            $ports = Invoke-RestMethod "http://localhost:7861/api/robots/catalog/SO101_$role/discover" -TimeoutSec 5
            $device = $ports | Where-Object { $_.serial_number -eq $serial }
            if (-not $device) { Start-Sleep -Milliseconds 400 }
        }
        if (-not $device) { throw "Studio could not discover $role ($serial). Check the Studio service and its USB permissions." }
        Write-Output "$role  $($device.serial_number)  $($device.connection_string)"
    }
} elseif ($Mode -eq 'Connect') {
    for ($attempt = 0; $attempt -lt 10; $attempt++) {
        $cameras = Invoke-RestMethod 'http://localhost:7861/api/hardware/cameras?all=true' -TimeoutSec 15
        $missing = @($present | Where-Object { $studioSerials[$_] -notin $cameras.fingerprint.serial })
        if (-not $missing) { break }
        Start-Sleep -Milliseconds 500
    }
    if ($missing) { throw "Attached over USB, but Studio cannot discover: $($missing -join ', ')." }
    foreach ($role in $present) { Write-Output "$role  $($studioSerials[$role])" }
} else {
    Write-Output "These devices are available to Windows: $($present -join ', ')."
}
