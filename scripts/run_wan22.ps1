param(
    [Parameter(Mandatory=$true)][string]$SdRocmDir,
    [Parameter(Mandatory=$true)][string]$RocmSdkBin,
    [Parameter(Mandatory=$true)][string]$DiffusionModel,
    [Parameter(Mandatory=$true)][string]$T5Model,
    [Parameter(Mandatory=$true)][string]$VaeModel,
    [Parameter(Mandatory=$true)][string]$Prompt,
    [string]$InputImage = "",
    [string]$OutAvi = "output.avi",
    [int]$Width = 832,
    [int]$Height = 480,
    [int]$Frames = 49,
    [int]$Steps = 16,
    [double]$Cfg = 4.0,
    [int]$Seed = 42
)

$env:PATH = "$SdRocmDir;$RocmSdkBin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "0"

$args = @(
    "-M", "vid_gen",
    "--backend", "te=rocm0,vae=rocm0,diffusion=rocm0",
    "--attn-type", "sage",
    "--linear-type", "i8",
    "--cache-mode", "spectrum",
    "--cache-option", "warmup=4,stop=0.90",
    "--diffusion-model", $DiffusionModel,
    "--t5xxl", $T5Model,
    "--vae", $VaeModel,
    "-W", "$Width", "-H", "$Height",
    "--video-frames", "$Frames", "--fps", "16",
    "--steps", "$Steps", "--cfg-scale", "$Cfg",
    "--flow-shift", "5.0", "--sampling-method", "euler",
    "--seed", "$Seed", "-p", $Prompt, "-o", $OutAvi
)
if ($InputImage -ne "") { $args += @("-i", $InputImage) }

& "$SdRocmDir\sd-cli.exe" @args
