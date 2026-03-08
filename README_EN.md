# SAM3 Tree Cut

[zh](README.md) | en

A tree image segmentation project based on SAM3 (Segment Anything Model 3), focusing on tree instance segmentation for large-scale high-resolution images.

> **Note**: This document was translated using GLM5.

## Project Overview

This project leverages Meta's SAM3 model to achieve high-precision tree segmentation, supporting ultra-large-scale image processing (tested with 10000×10000 pixels). Through tile-based processing and multi-stage filtering strategies, it delivers high-quality segmentation results.

The project adopts a zero-shot learning approach, enabling direct tree detection and segmentation without training data. It supports iterative processing that utilizes historical results as prior knowledge to continuously improve accuracy. This solution can be widely applied to:

- Forestry resource surveys
- Urban greenery statistics
- Agricultural crop monitoring
- Ecological assessment analysis

It provides an efficient automated solution for large-scale remote sensing image annotation.

## Technical Architecture

### Core Model

- **SAM3**: Meta's latest Segment Anything Model, supporting text and visual prompts
- **Transformers**: Using Hugging Face Transformers framework (development version)

## Project Structure

```
sam3_tree_cut/
├── sam3/                    # SAM3 model files (download required)
│   ├── model.safetensors    # Model weights (3.4GB)
│   ├── sam3.pt              # Backup weights file
│   └── ...
├── train_code/              # Training and processing code
│   └── train_code.py        # Main processing script
├── data/                    # Dataset directory
└── results/                 # Result output directory
    ├── work1/               # Auto-numbered work directories
    ├── work2/
    └── ...
```

## Output Results

Each run automatically creates a `results/work@` directory (@ represents auto-incremented number), containing:

- **Visualization Results**: Annotated images with overlaid masks
- **Segmentation Data**: big_mask.npy (complete segmentation results)
- **Quality Tracking**: bad_mask.json (list of failed masks)
- **Intermediate Data**: Masks and scores for each tile

## Model Reference

The SAM3 model used in this project is developed by Facebook Research. For more details, see [SAM3 Official Repository](https://github.com/facebookresearch/sam3)
