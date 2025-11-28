"""
Device utility functions for SAM-RFI

Provides automatic device detection with support for:
- CUDA (NVIDIA GPUs)
- MPS (Apple Silicon GPUs)
- CPU (fallback)
"""

import torch


def get_device(device=None):
    """
    Auto-detect and return the best available device.

    Priority order (when auto-detecting):
        1. CUDA (NVIDIA GPU)
        2. MPS (Apple Silicon GPU)
        3. CPU (fallback)

    Args:
        device: Optional device specification ('cuda', 'mps', 'cpu', or None for auto-detect)

    Returns:
        str: Device string ('cuda', 'mps', or 'cpu')

    Examples:
        >>> # Auto-detect best device
        >>> device = get_device()

        >>> # Explicitly request a device
        >>> device = get_device('mps')

        >>> # Use in model initialization
        >>> model.to(get_device())
    """
    if device is None:
        # Auto-detect best available device
        if torch.cuda.is_available():
            device = 'cuda'
            print(f"Auto-detected device: CUDA (NVIDIA GPU)")
        elif torch.backends.mps.is_available():
            device = 'mps'
            print(f"Auto-detected device: MPS (Apple Silicon GPU)")
        else:
            device = 'cpu'
            print(f"Auto-detected device: CPU")
    else:
        # Validate explicitly requested device
        device = device.lower()

        if device == 'cuda':
            if not torch.cuda.is_available():
                print(f"Warning: CUDA requested but not available. Falling back to auto-detection.")
                return get_device(None)  # Recursive call for auto-detection
        elif device == 'mps':
            if not torch.backends.mps.is_available():
                print(f"Warning: MPS requested but not available. Falling back to auto-detection.")
                return get_device(None)
        elif device == 'cpu':
            pass  # CPU always available
        else:
            print(f"Warning: Unknown device '{device}'. Falling back to auto-detection.")
            return get_device(None)

    return device


def supports_amp(device):
    """
    Check if device supports Automatic Mixed Precision (AMP).

    Args:
        device: Device string ('cuda', 'mps', or 'cpu')

    Returns:
        bool: True if device supports AMP

    Note:
        - CUDA: Full AMP support
        - MPS: No AMP support (as of PyTorch 2.0+)
        - CPU: No AMP support
    """
    return device == 'cuda'


def get_device_info():
    """
    Get detailed information about available devices.

    Returns:
        dict: Device availability information
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'mps_available': torch.backends.mps.is_available(),
        'cpu_available': True,
        'recommended_device': get_device(),
    }

    if info['cuda_available']:
        info['cuda_device_count'] = torch.cuda.device_count()
        info['cuda_device_name'] = torch.cuda.get_device_name(0)

    return info
