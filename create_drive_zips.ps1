# create_drive_zips.ps1
# Google Drive'a yüklemek için UIEB ve EUVP veri setlerini zipliyor.
# Çalıştırma: proje kök dizininde sağ tık -> "PowerShell ile çalıştır"

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot

Write-Host "=== Dataset Zip Olusturucu ===" -ForegroundColor Cyan
Write-Host "Proje: $ProjectRoot"

# Çıktı klasörü
$OutDir = Join-Path $ProjectRoot "colab_upload"
New-Item -ItemType Directory -Force $OutDir | Out-Null

# ── UIEB zip ──────────────────────────────────────────────────────────────
$UiebRaw = Join-Path $ProjectRoot "data\UIEB\raw"
$UiebRef = Join-Path $ProjectRoot "data\UIEB\reference"
$UiebZip = Join-Path $OutDir "data_uieb.zip"

if (-not (Test-Path $UiebRaw)) {
    Write-Host "[UYARI] UIEB raw dizini bulunamadi: $UiebRaw" -ForegroundColor Yellow
} else {
    Write-Host "`nUIEB zip olusturuluyor..." -ForegroundColor Green
    $uiebCount = (Get-ChildItem $UiebRaw -File).Count + (Get-ChildItem $UiebRef -File).Count
    Write-Host "  $uiebCount goruntu dosyasi bulundu"

    if (Test-Path $UiebZip) { Remove-Item $UiebZip -Force }

    # Temp klasöre kopyala (zip yapısını düzenlemek için)
    $TempUieb = Join-Path $env:TEMP "uieb_temp"
    Remove-Item $TempUieb -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force "$TempUieb\UIEB\raw"       | Out-Null
    New-Item -ItemType Directory -Force "$TempUieb\UIEB\reference" | Out-Null
    Copy-Item "$UiebRaw\*"  "$TempUieb\UIEB\raw\"       -Recurse
    Copy-Item "$UiebRef\*"  "$TempUieb\UIEB\reference\" -Recurse

    Compress-Archive -Path "$TempUieb\UIEB" -DestinationPath $UiebZip -Force
    Remove-Item $TempUieb -Recurse -Force

    $sizeMB = [math]::Round((Get-Item $UiebZip).Length / 1MB, 1)
    Write-Host "  UIEB zip: $UiebZip ($sizeMB MB)" -ForegroundColor Green
}

# ── EUVP zip ──────────────────────────────────────────────────────────────
$EuvpInp = Join-Path $ProjectRoot "data\EUVP\test_samples\Inp"
$EuvpGtr = Join-Path $ProjectRoot "data\EUVP\test_samples\GTr"
$EuvpZip = Join-Path $OutDir "data_euvp.zip"

if (-not (Test-Path $EuvpInp)) {
    Write-Host "[UYARI] EUVP Inp dizini bulunamadi: $EuvpInp" -ForegroundColor Yellow
} else {
    Write-Host "`nEUVP zip olusturuluyor..." -ForegroundColor Green
    $euvpCount = (Get-ChildItem $EuvpInp -File).Count + (Get-ChildItem $EuvpGtr -File).Count
    Write-Host "  $euvpCount goruntu dosyasi bulundu"

    if (Test-Path $EuvpZip) { Remove-Item $EuvpZip -Force }

    $TempEuvp = Join-Path $env:TEMP "euvp_temp"
    Remove-Item $TempEuvp -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force "$TempEuvp\EUVP\test_samples\Inp" | Out-Null
    New-Item -ItemType Directory -Force "$TempEuvp\EUVP\test_samples\GTr" | Out-Null
    Copy-Item "$EuvpInp\*" "$TempEuvp\EUVP\test_samples\Inp\" -Recurse
    Copy-Item "$EuvpGtr\*" "$TempEuvp\EUVP\test_samples\GTr\" -Recurse

    Compress-Archive -Path "$TempEuvp\EUVP" -DestinationPath $EuvpZip -Force
    Remove-Item $TempEuvp -Recurse -Force

    $sizeMB = [math]::Round((Get-Item $EuvpZip).Length / 1MB, 1)
    Write-Host "  EUVP zip: $EuvpZip ($sizeMB MB)" -ForegroundColor Green
}

Write-Host "`n=== TAMAMLANDI ===" -ForegroundColor Cyan
Write-Host "Yukleme dizini: $OutDir"
Write-Host ""
Write-Host "Sonraki adimlar:" -ForegroundColor Yellow
Write-Host "  1. $OutDir icindeki data_uieb.zip ve data_euvp.zip dosyalarini"
Write-Host "     Google Drive > MyDrive > underwater_thesis klasorune yukleyin."
Write-Host "  2. colab_gpu_validation.ipynb dosyasini da ayni klasore yukleyin."
Write-Host "  3. Colab'da notebook'u acin: Runtime > Change runtime type > GPU (T4)"
Write-Host "  4. Hücreleri sirayla calistirin."
Write-Host ""
Write-Host "Beklenen sure: ~15-25 dakika (T4 GPU)" -ForegroundColor Green
