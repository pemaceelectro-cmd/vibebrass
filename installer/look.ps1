# Starts the standalone application, chooses the last ensemble of the list, and keeps pictures of the screen, to see the window without a computer.
#   installer\look.ps1 <VibeBrass.exe> <folder>
param([string]$exe, [string]$folder)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class Win {
  [StructLayout(LayoutKind.Sequential)] public struct Point { public int X, Y; }
  [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr w, ref Point p);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr w, IntPtr after, int x, int y, int cx, int cy, uint flags);
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern void mouse_event(uint flags, uint x, uint y, uint data, UIntPtr extra);
}
"@
New-Item -ItemType Directory -Force $folder | Out-Null
$folder = (Resolve-Path $folder).Path
function Picture($name) {
  $size = [System.Windows.Forms.SystemInformation]::PrimaryMonitorSize
  $image = New-Object System.Drawing.Bitmap $size.Width, $size.Height
  $draw = [System.Drawing.Graphics]::FromImage($image)
  $draw.CopyFromScreen(0, 0, 0, 0, $size)
  $image.Save("$folder\$name.png")
}
$app = Start-Process $exe -PassThru
Start-Sleep 8
if ($app.HasExited) { throw "the application stopped by itself, code $($app.ExitCode)" }
$app.Refresh()
$window = $app.MainWindowHandle
[void][Win]::SetWindowPos($window, [IntPtr](-1), 0, 0, 0, 0, 1)
Start-Sleep 1
Picture "1-start"
$corner = New-Object Win+Point
[void][Win]::ClientToScreen($window, [ref]$corner)
function Click($x, $y) {
  [void][Win]::SetCursorPos($corner.X + $x, $corner.Y + $y)
  Start-Sleep -Milliseconds 300
  [Win]::mouse_event(2, 0, 0, 0, [UIntPtr]::Zero)
  Start-Sleep -Milliseconds 100
  [Win]::mouse_event(4, 0, 0, 0, [UIntPtr]::Zero)
  Start-Sleep 1
}
Click 250 27
Picture "2-ensembles"
Click 250 160
Picture "3-chosen"
$app.Refresh()
if ($app.HasExited) { throw "the application stopped by itself, code $($app.ExitCode)" }
Stop-Process $app
