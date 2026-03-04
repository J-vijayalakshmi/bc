# GPU Setup Guide for RTX 3050

## Quick Check

First, check if GPU is detected:

```powershell
python check_gpu.py
```

This will show:
- ✅ If GPU is detected and ready
- ❌ If not, provide step-by-step setup instructions

---

## Automatic Training

Just run:

```powershell
python train_model.py
```

The script will:
1. ✅ Automatically detect GPU if available
2. ✅ Fall back to CPU if GPU not detected
3. ✅ Report which device will be used
4. ✅ Train with optimal settings for that device

---

## Manual GPU Setup (If GPU Not Detected)

If `check_gpu.py` shows "NO GPU DETECTED", follow these steps:

### Step 1: Download CUDA 12.1 (250 MB)
```
https://developer.nvidia.com/cuda-12-1-0-download-wizard
→ Windows → x86_64 → Windows 10/11 → exe (local)
→ Download & Run → Express Installation
```
**Time:** ~10 minutes

### Step 2: Download cuDNN 9.1 (200 MB)
```
https://developer.nvidia.com/cudnn (requires login)
→ Download "cuDNN 9.1.1 for CUDA 12.x"
→ Extract to: C:\Program Files\NVIDIA\CUDNN\v9.1\
```

### Step 3: Add to Windows PATH

Run this PowerShell command (as Administrator):

```powershell
$CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
$CUDNN_PATH = "C:\Program Files\NVIDIA\CUDNN\v9.1"

[System.Environment]::SetEnvironmentVariable("CUDA_HOME", $CUDA_PATH, [System.EnvironmentVariableTarget]::User)
[System.Environment]::SetEnvironmentVariable("CUDNN_HOME", $CUDNN_PATH, [System.EnvironmentVariableTarget]::User)

$path = [System.Environment]::GetEnvironmentVariable("PATH", [System.EnvironmentVariableTarget]::User)
$newPath = "$path;$CUDA_PATH\bin;$CUDNN_PATH\bin"
[System.Environment]::SetEnvironmentVariable("PATH", $newPath, [System.EnvironmentVariableTarget]::User)

Write-Host "✅ Environment variables updated. Restart PowerShell."
```

### Step 4: Restart PowerShell

Close and reopen PowerShell, then verify:

```powershell
nvcc --version
```

Should show: `Cuda compilation tools, release 12.1`

### Step 5: Test GPU

```powershell
python check_gpu.py
```

Should show: `✅ GPU DETECTED`

### Step 6: Train on GPU

```powershell
python train_model.py
```

---

## Training Time Comparison

| Device | Time/Epoch | Total (50 epochs) |
|--------|-----------|------------------|
| RTX 3050 GPU | 40-60 sec | **45 minutes** ⚡ |
| CPU | 5-10 mins | **6-8 hours** ⏳ |

---

## Troubleshooting

**Q: Still no GPU detected after setup?**
- Restart your computer (not just PowerShell)
- Check NVIDIA drivers: `nvidia-smi`
- Verify CUDA installation: `nvcc --version`

**Q: Can I train on CPU instead?**
- Yes, training will automatically use CPU if GPU unavailable
- Takes 6-8 hours but works fine

**Q: How do I know which device is being used?**
- Run: `python setup_gpu.py`
- Also shown at start of `python train_model.py`

