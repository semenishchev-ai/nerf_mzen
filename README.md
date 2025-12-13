# M-Zen: Multi-Zoom Enhanced NeRF Implementation Details

This document provides a detailed technical overview of the M-Zen implementation, a method for 3D reconstruction from multi-zoom images with unknown camera poses.

## 1. Project Overview

M-Zen extends Neural Radiance Fields (NeRF) to handle images captured at different zoom levels without requiring pre-computed camera poses. It employs a joint optimization strategy to learn camera parameters (including focal length and zoom) alongside the 3D scene representation.

## 2. Architecture Overview

The system consists of the following core components:
- **NeRF Model**: A standard MLP-based radiance field.
- **Learnable Camera**: A module that optimizes camera extrinsics (rotation, translation) and intrinsics (focal length, principal point, zoom).
- **Volumetric Renderer**: Differentiable rendering pipeline.
- **Trainer**: Orchestrates the 3-phase optimization process.

## 3. Detailed Component Description

### 3.1 Model (`src/model.py`)

#### `Embedder`
Implements positional encoding for input coordinates.
- **Functionality**: Maps low-dimensional inputs (3D position, 2D viewing direction) to a higher-dimensional space using high-frequency sinusoidal functions.
- **Key Parameters**: `multires` (number of frequency bands).

#### `NeRF`
The core Multi-Layer Perceptron (MLP) network.
- **Architecture**:
    - 8 fully connected layers with ReLU activations.
    - Skip connection at layer 4.
    - Outputs volume density (sigma) and view-dependent RGB color.
- **Inputs**: 63-dim position encoding, 27-dim direction encoding.
- **Outputs**: 4-dim vector (R, G, B, Density).

### 3.2 Camera Model (`src/camera.py`)

#### `LearnableCamera`
Manages and optimizes camera parameters.
- **Parameters**:
    - `r_vecs`: Rotation vectors (axis-angle representation), optimized per image.
    - `t_vecs`: Translation vectors, optimized per image.
    - `focal`: Shared focal length.
    - `cx`, `cy`: Shared principal point.
    - `zoom`: Per-image zoom factor.
- **Methods**:
    - `forward(image_indices)`: Computes rotation matrices, translation vectors, and effective focal lengths for a batch of images.
    - `get_rays(image_indices, pixel_coords)`: Generates ray origins and directions for specified pixels.

#### `exp_map_so3`
Converts axis-angle rotation vectors to rotation matrices using Rodrigues' formula. Handles singularities for small angles using Taylor expansion.

### 3.3 Renderer (`src/renderer.py`)

#### `render_rays`
Performs volumetric rendering for a batch of rays.
- **Process**:
    1.  `sample_stratified`: Samples points along rays within `near` and `far` bounds.
    2.  Queries the `NeRF` model for density and color at sampled points.
    3.  `raw2outputs`: Integrates density and color using the volume rendering equation to produce final pixel color, depth, and accumulated opacity.

### 3.4 Dataset (`src/dataset.py`)

#### `MZenDataset`
Handles data loading and preprocessing.
- **Functionality**:
    - Loads images and metadata (zoom levels) from the dataset directory.
    - Classifies images into "Wide-field" (zoom ≈ 1x) and "Zoom-in" (zoom > 1x) categories based on metadata.
    - Returns image tensors and zoom factors.

### 3.5 Trainer (`src/trainer.py`)

#### `MZenTrainer`
Implements the 3-phase optimization strategy described in the M-Zen paper.

**Phase A: Global Pose Bootstrap**
- **Objective**: Establish a coarse global coordinate system.
- **Operation**: Optimizes NeRF and camera parameters using *only* wide-field images.
- **Optimization**: Jointly updates NeRF weights and global camera poses (R, t).

**Phase B: Pose Registration for Zoom-In**
- **Objective**: Register zoom-in images into the established global coordinate system.
- **Step 1 (Surrogate Matching)**: Initializes zoom-in poses by finding the best-matching wide-field image (surrogate) via multi-scale template matching.
- **Step 2 (Optimization)**: Optimizes the pose (R, t) and zoom factor of zoom-in images while keeping the NeRF model frozen.

**Phase C: Joint Fine Optimization**
- **Objective**: Refine all parameters for high-fidelity reconstruction.
- **Operation**: Jointly optimizes NeRF weights, all camera poses, and zoom factors using all images.

## 4. Usage

### Training
Execute `train.py` to start the training pipeline.
```bash
python3 3d/mzen/train.py --datadir <path_to_data> --expname <experiment_name>
```

### Rendering
Use `render.py` to generate videos from trained checkpoints.
```bash
python3 3d/mzen/render.py --datadir <path_to_data> --expname <experiment_name> --ckpt <path_to_checkpoint>
```
# 5. Experiments

This section details experimental results and analysis from our implementation of M-Zen.

## 5.1 Experiment: root1_full

### Configuration
- **Dataset**: `./data/MZen_BLEFF/root1` (93 images)
- **Training Phases**:
  - Phase A: 10,000 iterations (wide-field images only)
  - Phase B: 2,000 iterations (zoom-in registration)
  - Phase C: 20,000 iterations (joint optimization)
- **Notes**: Initial experiment

### Results
| Metric | Value (Mean ± Std) |
|--------|-------------------|
| **PSNR** | 27.4107 ± 2.0938 |
| **SSIM** | 0.8588 ± 0.0626 |
| **LPIPS** | 0.2133 ± 0.0601 |
| **GSS** | 0.9777 ± 0.0089 |
| **LSS** | 0.8599 ± 0.0788 |

### Analysis
The model achieves reasonable reconstruction quality with moderate PSNR and SSIM values. The geometric similarity scores (GSS) indicate good 3D structure recovery, while the LPIPS score suggests perceptual quality could be improved.

## 5.2 Experiment: root1_full1

### Configuration
- **Dataset**: `./data/MZen_BLEFF/root1` (93 images)
- **Training Phases**:
  - Phase A: 10,000 iterations (wide-field images only)
  - Phase B: 10,000 iterations (zoom-in registration)
  - Phase C: 20,000 iterations (joint optimization)
- **Notes**: Extended Phase B duration to improve zoom-in registration

### Results
| Metric | Value (Mean ± Std) |
|--------|-------------------|
| **PSNR** | 27.2130 ± 2.2027 |
| **SSIM** | 0.8566 ± 0.0630 |
| **LPIPS** | 0.2143 ± 0.0599 |
| **GSS** | 0.9755 ± 0.0122 |
| **LSS** | 0.8558 ± 0.0689 |

### Analysis
Surprisingly, increased Phase B iterations did not improve results and slightly degraded performance across most metrics. This suggests potential issues with the zoom-in registration mechanism or optimization stability during Phase B.

## 5.3 Experiment: lego_test

### Configuration
- **Dataset**: Standard NeRF Lego dataset (adaptation attempt)
- **Training Phases**: Standard M-Zen pipeline applied
- **Notes**: Attempt to adapt M-Zen for standard NeRF dataset

### Results
| Metric | Value (Mean ± Std) |
|--------|-------------------|
| **PSNR** | 10.3154 ± 2.0088 |
| **SSIM** | 0.4250 ± 0.1628 |
| **LPIPS** | 0.6719 ± 0.1621 |
| **GSS** | 0.2223 ± 0.1683 |
| **LSS** | 0.4250 ± 0.1628 |

### Analysis
**Critical failure**: Results are significantly worse than expected for standard NeRF reconstruction. The extremely low PSNR and poor perceptual metrics (LPIPS) indicate fundamental issues.

### Potential Issues Identified:
1. **Dataset preprocessing**: The M-Zen pipeline expects specific multi-zoom metadata that may be missing from standard NeRF datasets
2. **Image quality issues**: Especially problematic for zoomed images collected just by zooming the original images and have lower quality
3. **Implementation bugs**: Suspected critical bugs affecting all experiments, potentially in Phase B
4. **Zoom factor handling**: Incorrect application or interpretation of zoom factors during rendering

## 5.4 Overall Observations

1. **Consistency**: Both root1 experiments show similar performance despite different Phase B durations
2. **Performance gap**: Significant discrepancy between reported paper results and our implementation
3. **Generalization issues**: Failure on standard NeRF dataset suggests implementation may not be robust to different data configurations
4. **Metric sensitivity**: GSS and LSS metrics appear more stable than PSNR/SSIM across experiments

### Recommended Next Steps:
1. Implement comprehensive unit tests for camera model and renderer
2. Validate dataset loading and preprocessing
3. Add visualization tools for camera pose debugging
4. Validate model implementation

**Note**: These experiments highlight the need for thorough debugging and validation before drawing conclusions about the method's effectiveness. The implementation may contain subtle bugs that affect optimization stability and final reconstruction quality.

---

## 6. References
- **Paper**: M-Zen: Multi-Zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses
