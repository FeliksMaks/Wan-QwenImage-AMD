#!/usr/bin/env python3
"""Tune ROCm 10.1.0 sd-cli.exe on Wan2.2-TI2V-5B (832x480x49, 12 steps) + check per-stage timings."""
import os
import subprocess
import time

ROCM_DIR = r"D:\Local LLM\experiments\sd-rocm-bb0f1a6"
ROCM_EXE = os.path.join(ROCM_DIR, "sd-cli.exe")
ROCM_SDK_BIN = r"D:\Local LLM\experiments\project-maya\project-maya-1.1.86\.venv\Lib\site-packages\_rocm_sdk_devel\bin"

DIFF = r"C:\Users\Agent\.cache\huggingface\hub\models--unsloth--Wan2.2-TI2V-5B-GGUF\snapshots\b5c2a3816e7056e57e200f6be726fb36ce523b49\Wan2.2-TI2V-5B-Q8_0.gguf"
T5 = r"C:\Users\Agent\.cache\huggingface\hub\models--unsloth--Wan2.2-TI2V-5B-FP8\snapshots\78dce9f849d0bda6fd9c5f174240a76cb295fa09\Wan2.2-TI2V-5B-text_encoder-FP8.safetensors"
VAE = r"C:\Users\Agent\.unsloth\models\wan2.2_vae.safetensors"
OUT_DIR = r"D:\Local LLM\experiments\wan-bench"
PROMPT = "A glowing blue bioluminescent wave crashing softly on a dark volcanic beach at night, cinematic wide shot."

def run_case(tag, extra_args, steps=12, extra_env=None, tiling=True, timeout=300):
    env = os.environ.copy()
    env["PATH"] = f"{ROCM_DIR};{ROCM_SDK_BIN};" + env.get("PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "0"
    if extra_env:
        env.update(extra_env)
    out_p = os.path.join(OUT_DIR, f"{tag}.avi")
    cmd = [
        ROCM_EXE, "-M", "vid_gen",
        "--backend", "te=rocm0,vae=rocm0,diffusion=rocm0",
        "--diffusion-model", DIFF, "--t5xxl", T5, "--vae", VAE,
        "-W", "832", "-H", "480", "--video-frames", "49", "--fps", "16",
        "--steps", str(steps), "--cfg-scale", "5.0", "--flow-shift", "3.0",
        "--seed", "42", "-p", PROMPT, "-o", out_p,
    ] + (["--vae-tiling"] if tiling else []) + extra_args
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - t0
    txt = r.stdout + "\n" + r.stderr
    interesting = [
        l.strip() for l in txt.splitlines()
        if any(k in l.lower() for k in ("completed", "taking", "s/it", "it/s", "cache", "error", "warn"))
        and "loading tensors" not in l.lower()
    ]
    print(f"\n=== [{tag}] rc={r.returncode} wall={wall:.1f}s (steps={steps}) ===", flush=True)
    for l in interesting[-18:]:
        print(" ", l, flush=True)

def main():
    cases = [
        ("rocm_fa_12s", ["--fa"], 12, None, True),
        ("rocm_fa_notile_12s", ["--fa"], 12, None, False),
        ("rocm_fa_convdir_12s", ["--fa", "--vae-conv-direct", "--diffusion-conv-direct"], 12, None, True),
        ("rocm_fa_easycache_12s", ["--fa", "--cache-mode", "easycache", "--cache-option", "threshold=0.20,start=0.15,end=0.95"], 12, None, True),
        ("rocm_fa_spectrum_12s", ["--fa", "--cache-mode", "spectrum"], 12, None, True),
        ("rocm_fa_cachedit_12s", ["--fa", "--cache-mode", "cache-dit"], 12, None, True),
    ]
    for c in cases:
        run_case(*c)

if __name__ == "__main__":
    main()
