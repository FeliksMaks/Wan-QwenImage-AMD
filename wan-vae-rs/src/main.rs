//! Rust host driver calling our custom RDNA3 (gfx1100) HIP causal 3x3x3 Conv3d DLL
//! to verify accuracy and benchmark TFLOPS on exact Wan2.2-VAE decode shapes (832x480x49).

use std::ffi::c_int;

#[link(name = "wan_conv3d_rdna3")]
extern "C" {
    fn wan_bench_conv3d(
        t: c_int,
        h: c_int,
        w: c_int,
        c_in: c_int,
        c_out: c_int,
        mode: c_int,
        iters: c_int,
        out_ms: *mut f64,
        out_tflops: *mut f64,
        out_max_err: *mut f64,
    ) -> c_int;
}

fn run(t: i32, h: i32, w: i32, ci: i32, co: i32, mode: i32, iters: i32, label: &str) -> (f64, f64) {
    let mut ms = 0.0_f64;
    let mut tf = 0.0_f64;
    let mut err = 0.0_f64;
    let rc = unsafe { wan_bench_conv3d(t, h, w, ci, co, mode, iters, &mut ms, &mut tf, &mut err) };
    if rc != 0 {
        eprintln!("[{label}] FAILED rc={rc}");
        return (0.0, 0.0);
    }
    if mode != 2 {
        println!("[{label:<32}] {t}x{h}x{w} {ci:4}->{co:4}  {ms:7.2} ms  {tf:6.2} TFLOPS");
    }
    (ms, tf)
}

fn main() {
    println!("=== Wan2.2-VAE RDNA3 (gfx1100) Causal 3x3x3 Conv3d Hill-Climb (Rust + Custom HIP) ===");
    // 1. Accuracy check vs FP32 reference oracle across ALL variants (Cin=64, Cout=128)
    run(3, 8, 9, 64, 128, 2, 1, "verify");

    // 2. Exact Wan2.2-VAE decode shapes at 832x480x49
    let shapes = [
        ("up0 1024->1024", 13, 30, 52, 1024, 1024, 10),
        ("up1 1024->1024", 25, 60, 104, 1024, 1024, 6),
        ("up2 1024->512", 49, 120, 208, 1024, 512, 1),
        ("up2  512->512", 49, 120, 208, 512, 512, 5),
        ("up3  512->256", 49, 240, 416, 512, 256, 1),
        ("up3  256->256", 49, 240, 416, 256, 256, 5),
    ];

    let modes = [
        (0, "rocBLAS  "),
        (1, "v1_64x64 "),
        (6, "v5_64vec "),
        (7, "v6_64_i8 "),
    ];
    let mut totals = [0.0_f64; 4];
    let mut best_ms = 0.0_f64;

    for (name, t, h, w, ci, co, cnt) in shapes {
        println!("\n--- {name} (x{cnt} in VAE decode) ---");
        let iters = if t * h * w > 2_000_000 { 1 } else { 2 };
        let mut s_best = f64::MAX;
        for (mi, &(mode, mname)) in modes.iter().enumerate() {
            let (ms, _) = run(t, h, w, ci, co, mode, iters, &format!("{mname} {name}"));
            totals[mi] += ms * (cnt as f64);
            if ms > 0.0 && ms < s_best {
                s_best = ms;
            }
        }
        best_ms += s_best * (cnt as f64);
    }

    println!("\n=== Projected Total Wan2.2-VAE Conv3d Decode Time (832x480x49) ===");
    println!("  sd-rocm-bb0f1a6 actual (whole VAE):  31.66 s (~10.2 TFLOPS)");
    for (mi, &(_, mname)) in modes.iter().enumerate() {
        println!("  {mname:<12}:                        {:6.2} s ({:.2}x vs sd.cpp)", totals[mi] / 1000.0, 31660.0 / totals[mi]);
    }
    println!("  BEST per-shape dispatch:             {:6.2} s ({:.2}x vs sd.cpp)", best_ms / 1000.0, 31660.0 / best_ms);
}
