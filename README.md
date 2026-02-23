# DreamerV3 for Crafter

This repository contains a DreamerV3 implementation adapted for the `crafter` environment. It supports two hardware profiles:
- **Local (3GB VRAM):** For debugging and micro-training.
- **Remote (12/16GB VRAM):** For full-scale training.

## Directory Structure

```
.
├── configs/
│   ├── config.yaml
│   ├── local.yaml
│   └── remote.yaml
├── src/
│   ├── models/
│   ├── utils/
│   └── train.py
├── requirements.txt
└── README.md
```

## Setup Instructions (Fish Shell)

1.  **Create a Virtual Environment:**

    ```fish
    python3 -m venv venv
    ```

2.  **Activate the Environment:**

    ```fish
    source venv/bin/activate.fish
    ```

3.  **Install Dependencies:**

    ```fish
    pip install -r requirements.txt
    ```

## Usage

**Train on Local Profile (3GB VRAM):**

```fish
python src/train.py +config=local
```

**Train on Remote Profile (16GB VRAM):**

```fish
python src/train.py +config=remote
```

## Implementation Details

This implementation uses a simplified Dreamer architecture with Gaussian latents to ensure compatibility with low-memory environments (3GB VRAM). It supports Automatic Mixed Precision (AMP) and gradient accumulation (via `batch_size` vs `batch_length` tuning).
