# Export every slide to PNG with PowerPoint, for visual checking.
param([Parameter(Mandatory)][string]$Deck, [Parameter(Mandatory)][string]$OutDir)

New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path   # PowerPoint needs an absolute path
$app = New-Object -ComObject PowerPoint.Application
$wasOpen = $app.Presentations.Count
try {
    $pres = $app.Presentations.Open((Resolve-Path $Deck).Path, $true, $false, $false)
    foreach ($slide in $pres.Slides) {
        $slide.Export((Join-Path $OutDir ("slide-{0:d2}.png" -f $slide.SlideIndex)), "PNG", 1280, 720)
    }
    "exported $($pres.Slides.Count) slides"
    $pres.Close()
}
finally {
    if ($wasOpen -eq 0) { $app.Quit() }
}

