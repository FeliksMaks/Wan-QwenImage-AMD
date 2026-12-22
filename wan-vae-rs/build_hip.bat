@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROCM=D:\Local LLM\experiments\project-maya\project-maya-1.1.86\.venv\Lib\site-packages\_rocm_sdk_devel
set PATH=%ROCM%\bin;%PATH%
"%ROCM%\lib\llvm\bin\clang++.exe" -O3 -std=gnu++17 -shared -x hip ^
  --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 ^
  -I"%ROCM%\include" ^
  "D:\Local LLM\experiments\wan-vae-rs\hip\wan_conv3d_rdna3.hip" ^
  -L"%ROCM%\lib" -lamdhip64 -lrocblas ^
  -o "D:\Local LLM\experiments\wan-vae-rs\wan_conv3d_rdna3.dll"
