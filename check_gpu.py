"""
Check GPU availability and provide setup guidance
"""
import tensorflow as tf

def check_gpu():
    """Check if GPU is available"""
    gpus = tf.config.list_physical_devices('GPU')
    
    print("=" * 60)
    print("GPU DETECTION REPORT")
    print("=" * 60)
    
    if gpus:
        print(f"✅ GPU DETECTED: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"   - {gpu}")
        print("\n📊 GPU Memory:")
        for gpu in gpus:
            details = tf.config.experimental.get_device_details(gpu)
            print(f"   - {details}")
        return True
    else:
        print("❌ NO GPU DETECTED")
        print("\n📋 To enable GPU training on RTX 3050:")
        print("   1. Download CUDA 12.1: https://developer.nvidia.com/cuda-12-1-0-download-wizard")
        print("   2. Download cuDNN 9.1: https://developer.nvidia.com/cudnn")
        print("   3. Add to Windows PATH:")
        print("      C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.1\\bin")
        print("      C:\\Program Files\\NVIDIA\\CUDNN\\v9.1\\bin")
        print("   4. Restart PowerShell and run: python train_model.py")
        print("\n⏱️  Alternative: Train on CPU (~6-8 hours) or use cloud GPU")
        return False

if __name__ == "__main__":
    check_gpu()
