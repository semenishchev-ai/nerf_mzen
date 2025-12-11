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

## 5. References
- **Paper**: M-Zen: Multi-Zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses
