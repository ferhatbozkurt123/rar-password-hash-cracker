# RAR Password Cracker

A high-performance RAR password cracking tool that utilizes GPU acceleration for maximum performance. This tool is optimized for cracking passwords containing numbers and letters with lengths between 3-20 characters.

## Features

- GPU-accelerated password cracking using CUDA
- Optimized for both Windows and macOS
- Dynamic performance tuning based on GPU capabilities
- Multi-threaded CPU support
- Progress tracking with estimated time remaining
- Support for password lengths from 3 to 20 characters
- Character set includes numbers, lowercase and uppercase letters

## Requirements

- Python 3.x
- CUDA-capable NVIDIA GPU
- Required Python packages:
  - rarfile
  - tqdm
  - numpy
  - cupy
  - numba
  - psutil

## Installation

1. Clone the repository:
```bash
git clone https://github.com/ferhatbozkurt123/rar-password-hash-cracker.git
cd rar-password-hash-cracker
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Install system dependencies:
- For Windows: Install WinRAR and ensure UnRAR.exe is in the default location
- For macOS: Install unar using Homebrew (`brew install unar`)

## Usage

1. Place your RAR file on your desktop
2. Run the script:
```bash
python rar_cracker.py
```

3. Follow the prompts to:
   - Set minimum password length (default: 3)
   - Set maximum password length (default: 20)
   - Confirm to start the cracking process

## Performance

The tool automatically optimizes itself based on your GPU capabilities:
- Adjusts thread count and block size
- Manages GPU memory efficiently
- Uses multiple CUDA streams for parallel processing
- Implements dynamic batch sizing

## License

This project is licensed under the MIT License - see the LICENSE file for details. 