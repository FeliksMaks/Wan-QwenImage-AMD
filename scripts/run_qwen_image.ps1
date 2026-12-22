param(
    [Parameter(Mandatory=$true)][string]$SdRocmDir,
    [Parameter(Mandatory=$true)][string]$RocmSdkBin,
    [Parameter(Mandatory=$true)][string]$QwenImageRoot,
    [Parameter(Mandatory=$true)][string]$Prompt,
    [string]$OutPng = "output.png",
    [int]$Width = 1024,
    [int]$Height = 1024,
    [int]$Steps = 12,
    [double]$Cfg = 3.5,
    [int]$Seed = 42
)

$env:PATH = "$SdRocmDir;$RocmSdkBin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "0"

& "$SdRocmDir\sd-cli.exe" `
    -M img_gen `
    --diffusion-model "$QwenImageRoot\transformer\diffusion_pytorch_model.safetensors.index.json" `
    --llm "$QwenImageRoot\text_encoder\model.safetensors.index.json" `
    --vae "$QwenImageRoot\vae\diffusion_pytorch_model.safetensors" `
    --auto-fit on `
    --attn-type sage `
    --linear-type i8 `
    --cache-mode spectrum `
    --cache-option "warmup=3,stop=0.95" `
    -W $Width -H $Height `
    --steps $Steps --cfg-scale $Cfg --seed $Seed `
    -p $Prompt -o $OutPng
