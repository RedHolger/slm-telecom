"""
Hardware detection and GPU memory utilities.
"""

import subprocess
import torch
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class GPUInfo:
    """GPU information."""
    index: int
    name: str
    memory_total: int  # MB
    memory_used: int   # MB
    memory_free: int   # MB
    utilization: float  # Percentage


def get_gpu_info() -> List[GPUInfo]:
    """Get information about available GPUs."""
    if not torch.cuda.is_available():
        return []
    
    gpu_info_list = []
    device_count = torch.cuda.device_count()
    
    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        memory_total = props.total_mem // (1024 * 1024)  # Convert to MB
        
        # Get current memory usage
        memory_used = torch.cuda.memory_allocated(i) // (1024 * 1024)
        memory_free = memory_total - memory_used
        
        gpu_info = GPUInfo(
            index=i,
            name=props.name,
            memory_total=memory_total,
            memory_used=memory_used,
            memory_free=memory_free,
            utilization=0.0  # Would need nvidia-smi for real utilization
        )
        gpu_info_list.append(gpu_info)
    
    return gpu_info


def get_nvidia_smi_info() -> Dict:
    """Get GPU info using nvidia-smi command."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True
        )
        
        gpu_info = {}
        for line in result.stdout.strip().split("\n"):
            if line:
                parts = [p.strip() for p in line.split(",")]
                index = int(parts[0])
                gpu_info[index] = {
                    "name": parts[1],
                    "memory_total": int(parts[2]),
                    "memory_used": int(parts[3]),
                    "memory_free": int(parts[4]),
                    "utilization": float(parts[5])
                }
        
        return gpu_info
    
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}


def calculate_optimal_batch_size(
    model_name: str,
    max_seq_length: int,
    gpu_memory_gb: float = 80.0,
    precision: str = "bfloat16"
) -> int:
    """Calculate optimal batch size based on available GPU memory."""
    # Rough estimation based on model size
    # This is a simplified calculation; actual values depend on many factors
    
    # Model size in billions
    model_size_billions = 32  # For Qwen3-32B
    
    # Memory per parameter (bytes)
    bytes_per_param = 2 if precision == "bfloat16" else 4  # FP16/BF16 vs FP32
    
    # Model memory in GB
    model_memory_gb = (model_size_billions * 1e9 * bytes_per_param) / (1024 ** 3)
    
    # Available memory for training
    available_memory_gb = gpu_memory_gb - model_memory_gb - 5  # 5GB buffer
    
    # Estimated memory per sample (rough estimate)
    # Assuming 4x the sequence length for gradients and optimizer states
    memory_per_sample_gb = (max_seq_length * bytes_per_param * 4) / (1024 ** 3)
    
    # Calculate batch size
    batch_size = max(1, int(available_memory_gb / memory_per_sample_gb))
    
    return min(batch_size, 32)  # Cap at 32


def check_hardware_requirements() -> Dict[str, bool]:
    """Check if hardware meets minimum requirements."""
    requirements = {
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() >= 2,
        "gpu_memory": False,
        "gpu_compute_capability": False
    }
    
    if requirements["cuda_available"]:
        # Check GPU memory
        props = torch.cuda.get_device_properties(0)
        requirements["gpu_memory"] = props.total_mem >= 80 * 1024 * 1024 * 1024  # 80GB
        
        # Check compute capability (need 8.0+ for BF16)
        requirements["gpu_compute_capability"] = props.major >= 8
    
    return requirements


def print_hardware_info():
    """Print detailed hardware information."""
    print("=" * 60)
    print("HARDWARE INFORMATION")
    print("=" * 60)
    
    # CPU info
    import platform
    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor()}")
    print(f"Python: {platform.python_version()}")
    
    # GPU info
    if torch.cuda.is_available():
        print(f"\nCUDA Available: Yes")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"cuDNN Version: {torch.backends.cudnn.version()}")
        print(f"GPU Count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}:")
            print(f"  Name: {props.name}")
            print(f"  Memory: {props.total_mem / (1024**3):.2f} GB")
            print(f"  Compute Capability: {props.major}.{props.minor}")
            print(f"  Multi-Processor Count: {props.multi_processor_count}")
    else:
        print("\nCUDA Available: No")
        print("WARNING: GPU not available. Training will be very slow.")
    
    print("=" * 60)
