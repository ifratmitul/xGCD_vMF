#!/bin/bash
set -e

echo "=========================================="
echo "Setting up GPC Environment"
echo "=========================================="

# Check if conda is installed
if ! command -v conda &> /dev/null
then
    echo "ERROR: conda not found. Please install Anaconda or Miniconda first."
    exit 1
fi

# Create conda environment from YAML
echo ""
echo "Creating conda environment from env.yml..."
conda env create -f env.yml || conda env update -f env.yml

echo ""
echo "Creating necessary directories..."
mkdir -p saved_models datasets exp_outputs

echo ""
echo "=========================================="
echo "Environment setup complete!"
echo "=========================================="

# Verify installation
echo ""
echo "Verifying installation..."
conda run -n GPC python -c "import torch; print(f'PyTorch: {torch.__version__}')"
conda run -n GPC python -c "import torchvision; print(f'torchvision: {torchvision.__version__}')"
conda run -n GPC python -c "import numpy; print(f'NumPy: {numpy.__version__}')"
conda run -n GPC python -c "import sklearn; print(f'scikit-learn: {sklearn.__version__}')"
conda run -n GPC python -c "import scipy; print(f'scipy: {scipy.__version__}')"
conda run -n GPC python -c "import loguru; print(f'loguru: available')"
conda run -n GPC python -c "import yacs; print(f'yacs: available')"
conda run -n GPC python -c "from PIL import Image; print(f'Pillow: available')"

# Check CUDA availability
echo ""
echo "Checking CUDA availability..."
conda run -n GPC python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU only\"}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# Download DINO pretrained weights
echo ""
echo "Downloading DINO ViT-B/16 pretrained weights..."
conda run -n GPC python -c "import torch; torch.hub.load('facebookresearch/dino:main', 'dino_vitb16', pretrained=True); print('DINO weights downloaded successfully!')"

echo ""
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo ""
echo "1. Activate environment:"
echo "   conda activate GPC"
echo ""
echo "2. Train GPC on CIFAR-10:"
echo "   python -m methods.contrastive_training.gmm_sm --dataset_name cifar10"
echo ""
echo "Directories created:"
echo "  - saved_models/  (Trained model checkpoints)"
echo "  - datasets/      (Downloaded datasets)"
echo "  - exp_outputs/   (Experiment logs and outputs)"
echo ""
echo "=========================================="
