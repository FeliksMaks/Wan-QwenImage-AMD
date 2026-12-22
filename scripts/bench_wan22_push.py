#!/usr/bin/env python3
"""Push Wan2.2-TI2V-5B speed on RX 7900 XT ROCm 10.1.0 (bb0f1a6): linear-type, attn-type, conv-direct, Spectrum, batched-cfg."""
import os
import re
import subprocess
import time

ROCM_DIR = r"D:\Local LLM\experiments\sd-rocm-bb0f1a6"
ROCM_EXE = os.path.join(ROCM_DIR, "sd-cli.exe")
ROCM_SDK_BIN = r"D:\Local LLM\experiments\project-maya\project-maya-1.1.86\.venv\Lib\site-packages\_rocm_sdk_devel\bin"

DIFF = r"C:\Users\Agent\.cache\huggingface\hub\models--unsloth--Wan2.2-TI2V-5B-GGUF\snapshots\b5c2a3816e7056e57e200f6be726fb36ce523b49\Wan2.2-TI2V-5B-Q8_0.gguf"
T5 = r"C:\Users\Agent\.cache\huggingface\hub\models--unsloth--Wan2.2-TI2V-5B-FP8\snapshots\78dce9f849d0bda6fd9c5f174240a76cb295fa09\Wan2.2-TI2V-5B-text_encoder-FP8.safetensors"
VAE = r"C:\Users\Agent\.unsloth\models\wan2.2_vae.safetensors"
OUT_DIR = r"D:\Local LLM\experiments\wan-bench"
PROMPT = "Bright classic cartoon illustration style, cheerful sunlit sky with fluffy white clouds, God as a kindly bearded cartoon figure gently reaching a glowing fingertip toward an outstretched cartoon Adam floating on a green hillside, Michelangelo Creation of Adam parody, vibrant clean outlines, smooth gentle animation."

def run_case(tag, extra_args, steps=12, timeout=240):
    env = os.environ.copy()
    env["PATH"] = f"{ROCM_DIR};{ROCM_SDK_BIN};" + env.get("PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "0"
    out_p = os.path.join(OUT_DIR, f"push_{tag}.avi")
    cmd = [
        ROCM_EXE, "-M", "vid_gen",
        "--backend", "te=rocm0,vae=rocm0,diffusion=rocm0",
        "--diffusion-model", DIFF, "--t5xxl", T5, "--vae", VAE,
        "-W", "832", "-H", "480", "--video-frames", "49", "--fps", "16",
        "--steps", str(steps), "--cfg-scale", "4.0", "--flow-shift", "5.0",
        "--sampling-method", "euler", "--seed", "7", "-p", PROMPT, "-o", out_p,
    ] + extra_args
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        wall = time.monotonic() - t0
        txt = r.stdout + "\n" + r.stderr
    except subprocess.TimeoutExpired:
        print(f"[{tag:24s}] TIMEOUT {timeout}s", flush=True)
        return
    samp = re.search(r"sample completed in ([\d.]+) s", txt)
    vae_t = re.search(r"vae_decode completed in ([\d.]+) s", txt)
    tot = re.search(r"DGL execution completed in ([\d.]+) s", txt)
    reused = re.search(r"Spectrum reused (\d+/\d+)", txt)
    its = re.findall(r"(\d+\.\d+s/it)", txt)
    step_last = its[-1] if its else "?"
    print(
        f"[{tag:24s}] rc={r.returncode} wall={wall:.1f}s dgl={tot.group(1) if tot else '?'}s "
        f"samp={samp.group(1) if samp else '?'}s vae={vae_t.group(1) if vae_t else '?'}s "
        f"it={step_last} reused={reused.group(1) if reused else '-'}",
        flush=True,
    )
    if r.returncode != 0:
        for l in txt.splitlines()[-6:]:
            print("  ERR:", l, flush=True)

def main():
    cases = [
        ("base_flash_spec", ["--attn-type", "flash", "--cache-mode", "spectrum"]),
        ("lin_i8_flash_spec", ["--attn-type", "flash", "--linear-type", "dit=i8", "--cache-mode", "spectrum"]),
        ("lin_i8all_flash_spec", ["--attn-type", "flash", "--linear-type", "i8", "--cache-mode", "spectrum"]),
        ("attn_int8_spec", ["--attn-type", "int8", "--cache-mode", "spectrum"]),
        ("attn_sage_spec", ["--attn-type", "sage", "--cache-mode", "spectrum"]),
        ("vae_conv_off", ["--attn-type", "flash", "--conv-direct", "auto,vae=off", "--cache-mode", "spectrum"]),
        ("batched_cfg_off", ["--attn-type", "flash", "--batched-cfg", "off", "--cache-mode", "spectrum"]),
        ("spec_aggr", ["--attn-type", "flash", "--cache-mode", "spectrum", "--cache-option", "warmup=3,stop=0.95"]),
        ("spec_not_used_convall", ["--attn-type", "flash", "--conv-direct", "on", "--cache-mode", "spectrum"]),
    ]
    for tag, args in cases:
        run_case(tag, args)

if __name__ == "__main__":
    main()
