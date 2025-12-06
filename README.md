# Deepfake Metamorphic Testing Suite

A comprehensive testing and training framework for deepfake detection models using metamorphic testing principles and advanced data augmentation techniques.

##  Overview

This project implements a deepfake detection system with two main approaches:

1. **Metamorphic Testing (MT)** - Tests model robustness through adversarial transformations and security audits
2. **Data Augmentation Training** - Trains models with metamorphic data augmentation for improved generalization
3. **Baseline Training** - Trains models without data augmentation for comparison

The suite includes automated security audits, PDF report generation, and comprehensive model evaluation metrics.

##  Key Features

- **Deepfake Detection**: Uses pre-trained deepfake detector models from Hugging Face
- **Metamorphic Testing**: Tests model robustness against various image transformations (rotation, blur, brightness, etc.)
- **Data Augmentation**: Implements advanced augmentation using Albumentations library
- **Security Audit**: Generates comprehensive PDF reports with robustness scores and vulnerability analysis
- **Model Comparison**: Easily compare performance between MT-trained and baseline models
- **GPU/MPS Support**: Automatically detects and uses CUDA, MPS (Apple Silicon), or CPU

##  Project Structure

```
deepfake-metamorphic-test/
├── deepfake_mt_suite.py           # Main metamorphic testing suite with security audit
├── train_with_mt_data_aug.py      # Train model with metamorphic data augmentation
├── train_withno_data_augmt.py     # Train baseline model without augmentation
├── dataset/                        # Dataset directory
│   ├── train.csv                  # Training data metadata
│   ├── valid.csv                  # Validation data metadata
│   ├── test.csv                   # Test data metadata
│   └── real_vs_fake/
│       └── real-vs-fake/
│           ├── train/
│           ├── valid/
│           └── test/
├── requirements.txt               # Python dependencies
├── standard_deepfake_model.pth    # Standard trained model weights
├── local_meta_deepfake_model.pth  # MT-trained model weights
└── Previous-models/               # Archive of previous model versions
```

##  Requirements

- Python 3.9+
- PyTorch with CUDA/MPS support (optional but recommended)
- Transformers (Hugging Face)
- OpenCV and Pillow for image processing
- Albumentations for data augmentation
- NumPy, Matplotlib for visualization
- FPDF2 for PDF report generation

See `requirements.txt` for complete list of dependencies.

##  Installation

1. **Clone the repository** (if applicable)
   ```bash
   cd deepfake-metamorphic-test
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python3.9 -m venv envtest
   source envtest/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

##  Usage

### 1. Run Metamorphic Testing Suite (Security Audit)

Execute the main testing suite to audit model robustness:

```bash
python deepfake_mt_suite.py
```

**Output:**
- Generates a PDF report: `Deepfake_Security_Audit.pdf`
- Tests multiple adversarial transformations
- Provides robustness score and vulnerability analysis
- Color-coded results (Green: Robust, Red: Vulnerable)

### 2. Train Model with Metamorphic Data Augmentation

Train a new model using MT-based data augmentation:

```bash
python train_with_mt_data_aug.py
```

**Features:**
- Applies advanced image transformations during training
- Includes validation and testing phases
- Generates confusion matrices and classification reports
- Saves model weights to `local_meta_deepfake_model.pth`

### 3. Train Baseline Model (No Augmentation)

Train a model with standard training (for comparison):

```bash
python train_withno_data_augmt.py
```

##  Metamorphic Testing Transformations

The suite tests model robustness against:

- **Rotation** - Image rotation at various angles
- **Blur** - Gaussian and motion blur
- **Brightness** - Brightness adjustments
- **Contrast** - Contrast variations
- **Noise** - Additive noise
- **Compression** - JPEG compression artifacts
- **Scaling** - Image resizing transformations
- **Color shifts** - Hue and saturation changes

##  Model Information

### Pre-trained Model
- **Name**: prithivMLmods/deepfake-detector-model-v1
- **Source**: Hugging Face Model Hub
- **Architecture**: Vision Transformer-based image classification
- **Confidence Threshold**: 50% (configurable)

### Expected Output
- Binary classification: Real vs. Fake
- Confidence scores for each prediction
- Robustness metrics against adversarial transformations

##  Report Generation

The security audit generates a comprehensive PDF report including:

- ✅ Total tests executed
- ✅ Vulnerabilities found
- ✅ Robustness score (0-100%)
- ✅ Detailed test results for each transformation
- ✅ Recommendations for model improvements
- ✅ Color-coded severity levels

##  Configuration

Key parameters can be modified in the source files:

**deepfake_mt_suite.py:**
- `MODEL_NAME` - Pre-trained model to use
- `CONFIDENCE_THRESHOLD` - Classification threshold
- `REPORT_FILENAME` - Output PDF filename

**train_with_mt_data_aug.py:**
- `BATCH_SIZE` - Training batch size (default: 16)
- `LR` - Learning rate (default: 1e-4)
- `EPOCHS` - Number of training epochs (default: 5)
- `DATASET_ROOT` - Path to dataset

##  Dataset
Utilizes dataset from Kaggle.
Link: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

The project expects a dataset structure:
```
dataset/real_vs_fake/real-vs-fake/
├── train/
│   ├── real/  (Real images)
│   └── fake/  (Deepfake images)
├── valid/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

Accompanying CSV files (`train.csv`, `valid.csv`, `test.csv`) contain metadata about the images.

##  Device Support

The system automatically detects and uses:
- **CUDA** (NVIDIA GPUs) - if available
- **MPS** (Apple Silicon/M1-M3) - if available
- **CPU** - fallback for any system

Device selection is automatic; no configuration needed.

##  License

This project is provided as-is for research and development purposes.

##  Contributing

Contributions are welcome! Please ensure:
- Code follows Python best practices
- All dependencies are listed in `requirements.txt`
- Testing is performed on your target device

##  Support & Issues

For issues or questions:
1. Check that all dependencies are installed correctly
2. Verify dataset structure matches expected format
3. Ensure sufficient disk space for model weights and outputs
4. For CUDA issues, verify PyTorch CUDA compatibility

##  References

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Albumentations Documentation](https://albumentations.ai/)
- [PyTorch Official Documentation](https://pytorch.org/docs)
- [Metamorphic Testing in ML](https://en.wikipedia.org/wiki/Metamorphic_testing)

---

**Last Updated:** December 2025
**Python Version:** 3.9+
**Status:** Active Development
