param(
    [string]$Pptx = (Join-Path $PSScriptRoot "specdec-poster.pptx"),
    [string]$Pdf = (Join-Path $PSScriptRoot "specdec-poster.pdf"),
    [string]$Png = (Join-Path $PSScriptRoot "specdec-poster-preview.png")
)

$ErrorActionPreference = "Stop"
$Pptx = (Resolve-Path -LiteralPath $Pptx).Path
$Pdf = [System.IO.Path]::GetFullPath($Pdf)
$Png = [System.IO.Path]::GetFullPath($Png)

$powerpoint = New-Object -ComObject PowerPoint.Application
try {
    $presentation = $powerpoint.Presentations.Open($Pptx, $true, $false, $false)
    try {
        $presentation.SaveAs($Pdf, 32)
        $presentation.Slides[1].Export($Png, "PNG", 1680, 2376)
    }
    finally {
        $presentation.Close()
    }
}
finally {
    $powerpoint.Quit()
}

Write-Output "wrote $Pdf"
Write-Output "wrote $Png"
