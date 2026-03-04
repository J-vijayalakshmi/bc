"""
Setup GPU environment automatically
"""
import os
import tensorflow as tf

def setup_gpu():
    """Attempt to setup GPU for training"""
    
    # Check available GPUs
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        print(f"✅ GPU(s) found: {len(gpus)}")
        # Configure GPU memory growth
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("✅ GPU memory growth enabled")
        except Exception as e:
            print(f"⚠️  Could not enable memory growth: {e}")
        
        return True
    else:
        print("⚠️  No GPU detected. Using CPU for training.")
        print("    Install CUDA 12.1 + cuDNN 9.1 for GPU acceleration")
        return False

def report_device():
    """Report which device TensorFlow will use"""
    print("\n" + "="*60)
    
    gpus = tf.config.list_physical_devices('GPU')
    cpus = tf.config.list_physical_devices('CPU')
    
    if gpus:
        print(f"🚀 USING GPU: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"   {gpu.name}")
    else:
        print(f"💻 USING CPU: {len(cpus)} device(s)")
        print("   Training will be slower (~6-8 hours)")
    
    print("="*60 + "\n")

if __name__ == "__main__":
    setup_gpu()
    report_device()
