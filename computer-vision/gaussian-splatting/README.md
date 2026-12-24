# 3D Gaussian Splatting (3DGS)

## Core Idea

3D Gaussian Splatting turns photos of a scene into a 3D model that can be viewed from any angle. The model is a set of soft, colored, semi-transparent ellipsoids, each one a 3D Gaussian. There is no neural network: training starts from random blobs and uses gradient descent to adjust them until their renders match the photos.

This project implements the method from [the original paper](https://arxiv.org/abs/2308.04079) in plain PyTorch, so it runs on Apple silicon (MPS), CUDA and CPU. The "photos" are ray traced from a small built-in scene, so there is nothing to download.

```sh
just install-dependencies
just dev
```

Results are saved in `output`:

- `progress.png`: one view at different training steps
- `comparison.png`: views that were never used in training, next to the ground truth
- `orbit.gif`: a camera moving around the trained scene
- `scene.ply`: the trained Gaussians, for a splat viewer such as [SuperSplat](https://superspl.at/editor)

### What Is a Gaussian

Each Gaussian has a position $\boldsymbol{\mu}$, a shape $\Sigma$, an opacity $o$ and a color:

```math
G(\mathbf{x}) = \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})\right).
```

A covariance matrix is only valid when it is positive semi-definite, and gradient descent could break that. So the shape is stored as a rotation $R$ (a quaternion) and a scale $S$ (three axis lengths), which always give a valid matrix (`GaussianScene`):

```math
\Sigma = R S S^T R^T.
```

The color depends on the viewing direction, so that shiny surfaces look right. It is stored as spherical harmonics coefficients (`evaluate_harmonics`).

### Projecting to the Image

With the camera rotation $W$ and the Jacobian $J$ of the perspective projection, a 3D Gaussian becomes a 2D Gaussian on the image (`project_gaussians`):

```math
\Sigma' = J W \Sigma W^T J^T, \quad
J = \begin{bmatrix} \frac{f}{z} & 0 & -\frac{f x}{z^2} \\ 0 & \frac{f}{z} & -\frac{f y}{z^2} \end{bmatrix}.
```

### Blending

The 2D Gaussians are sorted by depth and blended front to back. For each pixel, $\alpha_i$ is the opacity $o_i$ times the value of the 2D Gaussian at that pixel (`composite_tile`):

```math
C = \sum_i \mathbf{c}_i \alpha_i \prod_{j < i} (1 - \alpha_j).
```

The image is split into $16 \times 16$ tiles, and each tile only blends the Gaussians that touch it (`render_gaussians`). Every step is differentiable, so the image error flows back to every parameter.

### Training Objective

The loss mixes the absolute error with structural similarity, using $\lambda = 0.2$ (`train_gaussian_scene`):

```math
\mathcal{L} = (1 - \lambda) \mathcal{L}_1 + \lambda (1 - \text{SSIM}).
```

### Adding and Removing Gaussians

Gradient descent can move Gaussians but not create them. Every 100 steps (`densify_and_prune`):

- **Clone**: a small Gaussian with a large position gradient is copied, to fill a gap
- **Split**: a large Gaussian with a large position gradient becomes two smaller ones, to add detail
- **Prune**: an almost transparent Gaussian is removed

### Differences From the Paper

- Training starts from random points, not from a COLMAP point cloud
- Color uses degree 1 spherical harmonics, not degree 3
- Opacity is not reset during training
- Learning rates are higher, because training takes 1,500 steps instead of 30,000
- The renderer is written for reading, and is far slower than the CUDA rasterizer in the paper or in [gsplat](https://github.com/nerfstudio-project/gsplat)

### Where to Start Reading

1. `src/gaussian/types/gaussian_scene.py`
2. `src/gaussian/utils/project_gaussians.py`
3. `src/gaussian/utils/composite_tile.py`
4. `src/training/utils/densify_and_prune.py`
5. `src/training/utils/train_gaussian_scene.py`
