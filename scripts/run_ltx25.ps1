param(
    [Parameter(Mandatory=$true)][string]$SdRocmDir,
    [Parameter(Mandatory=$true)][string]$RocmSdkBin,
    [Parameter(Mandatory=$true)][string]$DiffusionModel,
    [Parameter(Mandatory=$true)][string]$LlmModel,
    [Parameter(Mandatory=$true)][string]$VaeModel,
    [Parameter(Mandatory=$true)][string]$AudioVaeModel,
    [Parameter(Mandatory=$true)][string]$Prompt,
    [string]$InputImage = "",
    [string]$OutAvi = "ltx25_output.avi",
    [string]$OutMp4 = "",
    [string]$Backend = "te=rocm1,vae=rocm0,diffusion=rocm0",
    [string]$HipVisibleDevices = "0,1",
    [int]$Width = 1280,
    [int]$Height = 720,
    [int]$Frames = 121,
    [int]$Fps = 24,
    [int]$Steps = 8,
    [double]$Cfg = 1.0,
    [int]$Seed = 42,
    [string]$TileSize = "512x512"
)

$env:PATH = "$SdRocmDir;$RocmSdkBin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = $HipVisibleDevices

$args = @(
    "-M", "vid_gen",
    "--backend", $Backend,
    "--attn-type", "sage",
    "--linear-type", "i8",
    "--vae-tiling",
    "--vae-tile-size", $TileSize,
    "--diffusion-model", $DiffusionModel,
    "--llm", $LlmModel,
    "--vae", $VaeModel,
    "--audio-vae", $AudioVaeModel,
    "-W", "$Width", "-H", "$Height",
    "--video-frames", "$Frames", "--fps", "$Fps",
    "--steps", "$Steps", "--cfg-scale", "$Cfg",
    "--sampling-method", "euler",
    "-s", "$Seed", "-p", $Prompt, "-o", $OutAvi
)
if ($InputImage -ne "") { $args += @("-i", $InputImage) }

& "$SdRocmDir\sd-cli.exe" @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($OutMp4 -ne "") {
    ffmpeg -y -i $OutAvi -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a aac -movflags +faststart $OutMp4
}
