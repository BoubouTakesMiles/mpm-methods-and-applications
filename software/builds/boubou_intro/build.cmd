@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "TEMP=C:\Users\Lenovo\Documents\ChatGPT\Capstone\boubou-intro\simulation-20261202\temp"
set "TMP=C:\Users\Lenovo\Documents\ChatGPT\Capstone\boubou-intro\simulation-20261202\temp"
"C:\Users\Lenovo\Documents\ChatGPT\Capstone\cuda-toolkit-12.6\bin\nvcc.exe" -std=c++17 -arch=sm_89 --fmad=false -O2 "C:\Users\Lenovo\Documents\ChatGPT\Capstone\boubou-intro\simulation-20261202\software\source\scene.cu" -o "C:\Users\Lenovo\Documents\ChatGPT\Capstone\boubou-intro\simulation-20261202\software\solver.exe"
exit /b %errorlevel%
