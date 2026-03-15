# Brain Stroke Detection, Localization, Segmentation and Report Generation

End-to-end CT stroke analysis project for:
- 3-class classification: `Normal`, `Ischemic`, `Hemorrhagic`
- Grad-CAM explainability for CNN classifiers
- Lesion segmentation with Attention U-Net
- Structured report generation with saved visual outputs

## Project Layout

```text
configs/             Runtime configuration
dataset/             Dataset loaders, label mapping, split logic, path resolution
evaluation/          Metrics
explainability/      Grad-CAM utilities
hybrid_model/        Ensemble builder and predictor
models/              Classifier factories
report_generation/   Final prediction and report pipeline
segmentation/        U-Net model, loss, training, visualizations
setup/               Environment bootstrap scripts
training/            Classification training entry point
utils/               Shared IO, logging, plotting, transforms, device helpers
```

## Dataset

The codebase now uses English logical dataset names in `configs/config.yaml`.

Supported classification paths:
- `normal`
- `ischemic/png`
- `hemorrhagic/png`

Supported segmentation paths:
- `segmentation/session_1/images`
- `segmentation/session_1/masks`
- `segmentation/session_2/images`
- `segmentation/session_2/masks`

These logical names resolve against either:
- a future fully English dataset layout
- the current legacy Turkish folder names already present in this workspace

The dataset root is expected at `dataset_src/`. In this workspace, `dataset_src/` already points to the local archive.

## Recommended Setup

Use Python 3.11 on Windows.

```powershell
winget install -e --id Python.Python.3.11
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Optional GPU Setup

Install CUDA-enabled PyTorch:

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python utils\check_gpu.py
```

Or run the Windows helper:

```powershell
python setup\setup_full_environment.py
```

## Training Workflow

Train at least two classifiers:

```powershell
python training\train_classifier.py --model resnet50
python training\train_classifier.py --model efficientnet_b4
```

Optional:

```powershell
python training\train_classifier.py --model swin
```

Build the hybrid ensemble:

```powershell
python hybrid_model\build_hybrid.py
```

Train segmentation:

```powershell
python segmentation\train_segmentation.py
```

## Inference and Report Generation

```powershell
python report_generation\predict_and_generate_report.py --image "path\to\ct_slice.png" --seg_ckpt "outputs\checkpoints\your_segmentation_best.pt"
```

Outputs are written to:
- `outputs/checkpoints`
- `outputs/logs`
- `outputs/metrics`
- `outputs/plots`
- `outputs/reports`

## Notes

- Classification and segmentation scripts create output folders automatically.
- Hybrid prediction requires finished classifier runs and `outputs/hybrid/hybrid_config.json`.
- Report generation works without `--seg_ckpt`, but segmentation visuals are skipped.

## Disclaimer

This repository is for research and education only. It is not a medical device and is not suitable for clinical decision-making without proper validation and approval.
