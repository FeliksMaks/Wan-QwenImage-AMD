#!/usr/bin/env python3
"""Apples-to-apples Wan2.2-TI2V-5B (832x480x49) benchmark: Vulkan bfbef5b vs ROCm 10.1.0 bb0f1a6."""
import os
import re
import subprocess
import time

VK_EXE = r"C:\Users\Agent\.unsloth\stable-diffusion.cpp\sd-cli.exe"
ROCM_DIR = r"D:\Local LLM\experiments\sd-rocm-bb0f1a6"
ROCM_EXE = os.path.join(ROCM_DIR, "sd-cli.exe")
ROCM_SDK_BIN = r"D:\Local LLM\experiments\project-maya\project-maya-1.1.86\.venv\Lib\site-packages\_rocm_sdk_devel\bin"

DIFF = r"C:\Users\Agent\.cache\huggingface\hub\models--unsloth--Wan2.2-TI2V-5B-GGUF\snapshots\b5c2a3816e7056e57e200f6be726fb36ce523b49\Wan2.2-TI2V-5B-Q8_0.gguf"
T5 = r"C:\Users\Agent\.cache\huggingface\hub\models--unsloth--Wan2.2-TI2V-5B-FP8\snapshots\78dce9f849d0bda6fd9c5f174240a76cb295fa09\Wan2.2-TI2V-5B-text_encoder-FP8.safetensors"
VAE = r"C:\Users\Agent\.unsloth\models\wan2.2_vae.safetensors"
OUT_DIR = r"D:\Local LLM\experiments\wan-bench"
PROMPT = "A glowing blue bioluminescent wave crashing softly on a dark volcanic beach at night, cinematic wide shot."

def run_case(tag, exe, env_extra, backend, extra_args, steps=4, timeout=420):
    env = os.environ.copy()
    env.update(env_extra)
    out_p = os.path.join(OUT_DIR, f"{tag}.avi")
    cmd = [
        exe, "-M", "vid_gen", "--backend", backend,
        "--diffusion-model", DIFF, "--t5xxl", T5, "--vae", VAE,
        "-W", "832", "-H", "480", "--video-frames", "49", "--fps", "16",
        "--steps", str(steps), "--cfg-scale", "5.0", "--flow-shift", "3.0",
        "--vae-tiling", "--seed", "42", "-p", PROMPT, "-o", out_p, "-v",
    ] + extra_args
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        wall = time.monotonic() - t0
        txt = r.stdout + "\n" + r.stderr
    except subprocess.TimeoutExpired as e:
        print(f"[{tag:24s}] TIMEOUT after {timeout}s", flush=True)
        return
    devs = [l.strip() for l in txt.splitlines() if "RX 7900" in l or "8060S" in l or "ROCm" in l and "Device" in l][:2]
    samp = re.search(r"sampling completed, taking ([\d.]+)s", txt)
    vae_t = re.search(r"computing vae decode graph completed, taking ([\d.]+)s", txt)
    tot = re.search(r"generate_video completed in ([\d.]+)s", txt)
    its = re.findall(r"\d+/\d+ - ([\d.]+(?:s/it|it/s))", txt)
    print(
        f"[{tag:24s}] rc={r.returncode} wall={wall:.1f}s gen={tot.group(1) if tot else '?'}s "
        f"sample={samp.group(1) if samp else '?'}s vae={vae_t.group(1) if vae_t else '?'}s "
        f"steps={its}",
        flush=True,
    )
    if devs:
        print("   devs:", " | ".join(devs), flush=True)
    if r.returncode != 0:
        print("   ERR tail:", "\n".join(txt.splitlines()[-8:]), flush=True)

def main():
    rocm_env = {
        "PATH": f"{ROCM_DIR};{ROCM_SDK_BIN};" + os.environ.get("PATH", ""),
        "HIP_VISIBLE_DEVICES": "0",
    }
    cases = [
        ("vk_old_nofa_4s", VK_EXE, {}, "te=cpu,vae=vulkan1,diffusion=vulkan1", [], 4),
        ("vk_old_fa_4s", VK_EXE, {}, "te=cpu,vae=vulkan1,diffusion=vulkan1", ["--diffusion-fa"], 4),
        ("rocm_new_nofa_4s", ROCM_EXE, rocm_env, "te=cpu,vae=rocm0,diffusion=rocm0", [], 4),
        ("rocm_new_fa_4s", ROCM_EXE, rocm_env, "te=cpu,vae=rocm0,diffusion=rocm0", ["--diffusion-fa"], 4),
        ("rocm_new_fa_tegpu_4s", ROCM_EXE, rocm_env, "te=rocm0,vae=rocm0,diffusion=rocm0", ["--diffusion-fa"], 4),
    ]
    for c in cases:
        run_case(*c)

if __name__ == "__main__":
    main()
