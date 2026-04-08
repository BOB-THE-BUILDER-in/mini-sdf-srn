# Mini SDF-SRN: Learning 3D from Single Images

A minimal, self-contained reimplementation of the [SDF-SRN](https://chenhsuanlin.bitbucket.io/signed-distance-SRN/) concept — learning 3D shape reconstruction from single-view images using **only silhouette supervision**. No 3D ground truth needed.

Runs on Apple Silicon (MPS), CUDA, or CPU. Trains in ~70 minutes on an M4 iMac.

## Results

Trained on 50 synthetic shapes for 300 epochs. Each shape was seen from **only one viewpoint** during training. The network predicts silhouettes from 6 novel angles it never saw:

### Sphere (smooth — easiest)
![Sphere novel views](outputs/novel_views_0300_shape0.png)

### Box (sharp corners — hardest)
![Box novel views](outputs/novel_views_0300_shape1.png)

### Ellipsoid
![Ellipsoid novel views](outputs/novel_views_0300_shape2.png)

### Training convergence
![Training progress](outputs/train_progress_0300.png)

Top row: predicted from network. Bottom row: ground truth. The network learns correct 3D structure from single-view silhouette supervision alone.

## Key Idea

A CNN encoder compresses a single image into a compact latent code. A shared SDF decoder reconstructs the full 3D shape from that code. A differentiable renderer produces a silhouette from the predicted 3D shape, which is compared against a ground truth silhouette. Gradients flow backward through the entire pipeline — renderer → decoder → latent code → encoder — teaching the network to predict 3D geometry from 2D supervision alone.

```
Image (64×64×3)
    ↓
CNN Encoder (4 conv layers + FC)
    ↓
Latent Code (128-dim vector)
    ↓
SDF Decoder (5-layer MLP, skip connection)
    ↓  queried at ray-marched 3D coordinates
SDF values → surface detection → silhouette
    ↓
Compare with ground truth silhouette → backpropagate
```

## What This Demonstrates

- **3D from 2D**: The network learns genuine 3D structure from silhouettes alone — no 3D meshes, point clouds, or multi-view supervision required during training.
- **Novel view synthesis**: After training on a single view per shape, the model predicts correct silhouettes from viewpoints it has never seen.
- **Implicit representations**: Shapes are stored as continuous signed distance functions, queryable at arbitrary resolution.
- **Differentiable rendering**: The bridge between 3D implicit representations and 2D supervision signals.

## Architecture

### CNN Encoder
4 convolutional layers (3→32→64→128→256 channels, stride 2) followed by two fully connected layers. Compresses a 64×64×3 image into a 128-dimensional latent code.

### SDF Decoder
5-layer MLP (hidden dim 256) with a skip connection at layer 3 that re-injects the input. Takes a latent code concatenated with a 3D coordinate and outputs a scalar SDF value. Shared across all shapes — the latent code determines which shape is produced.

### Differentiable Renderer
Casts rays from the camera through a grid of pixels, samples points along each ray at fixed intervals, queries the SDF decoder at each point, and computes a soft silhouette using `sigmoid(-min_sdf / temperature)`. Fully differentiable — gradients flow from the rendered silhouette back through the SDF decoder into the encoder.

### Synthetic Dataset
Procedurally generates 5 shape types (spheres, boxes, ellipsoids, cylinders, tori) with randomized parameters. Each shape is rendered from a random camera viewpoint using analytical SDFs and sphere tracing. No external data downloads required.

## Setup

### Requirements
- Python 3.9+
- PyTorch 2.0+
- matplotlib
- scikit-image
- Pillow
- tqdm (optional)

### Install

```bash
git clone https://github.com/YOUR_USERNAME/mini-sdf-srn.git
cd mini-sdf-srn

# Create environment (optional)
conda create -n sdfsrn python=3.11 -y
conda activate sdfsrn

# Install dependencies
pip install torch torchvision matplotlib scikit-image Pillow tqdm
```

## Usage

### Train

```bash
python train.py
```

Default settings: 50 shapes, 300 epochs, batch size 4, latent dim 128. Takes ~70 minutes on M4 iMac (MPS).

Options:
```bash
python train.py --epochs 500        # More training
python train.py --n_shapes 100      # More shapes
python train.py --batch_size 8      # Larger batches
python train.py --hidden_dim 512    # Bigger decoder
python train.py --cpu               # Force CPU
python train.py --vis_every 25      # More frequent visualizations
```

Outputs are saved to `outputs/`:
- `train_progress_*.png` — silhouette comparisons during training
- `novel_views_*.png` — multi-view predictions vs ground truth
- `mesh_*.obj` — extracted 3D meshes
- `best_model.pt` — best checkpoint

### Evaluate

```bash
python eval.py
```

Runs full evaluation: renders all shapes from 10 novel viewpoints, computes IoU metrics, and extracts meshes.

```bash
python eval.py --grid_res 128       # Higher resolution meshes
```

### Interactive Inference

```bash
python infer.py
```

Opens a browser-based app at `http://localhost:8899`:
- Upload any image via drag-and-drop
- See the reconstructed 3D shape in an interactive Three.js viewer
- Rotate, zoom, and export as .OBJ
- Timing breakdown shows inference speed

## Project Structure

```
mini-sdf-srn/
├── README.md          # This file
├── train.py           # Training script
├── eval.py            # Evaluation with metrics
├── infer.py           # Interactive web-based inference
├── model.py           # Encoder + SDF Decoder + Differentiable Renderer
└── dataset.py         # Synthetic shape generation and rendering
```

## How It Works

### Training: One step
1. Pick a training image (single view of a shape with known camera angle)
2. Feed the image through the CNN encoder → get a 128-dim latent code
3. Sample 3D coordinates along camera rays
4. Query the SDF decoder with (latent code, coordinate) pairs → get SDF values
5. Render a soft silhouette from the SDF field using the known camera
6. Compare rendered silhouette against ground truth (binary cross-entropy)
7. Backpropagate through renderer → decoder → encoder

### Why single-view works
No individual training step sees multiple views. But the decoder is shared across all shapes. Shape A from the front teaches the decoder about fronts. Shape B from the side teaches about sides. Over thousands of steps, the decoder accumulates 3D understanding from the collective signal across the dataset — even though each example provides only a single 2D viewpoint.

### Comparison with DeepSDF
DeepSDF stores per-shape latent codes in a lookup table (auto-decoding) and requires 3D supervision. This project uses a CNN encoder (auto-encoding) and requires only 2D silhouette supervision. The SDF decoder architecture is similar — both use a shared MLP with skip connections that takes a latent code + 3D coordinate and outputs an SDF value.

## Limitations

- **Simple shapes only**: Trained on 50 synthetic primitives. Won't reconstruct complex real-world objects.
- **Single object per scene**: One latent code = one shape. Cannot handle compositions.
- **Smooth bias**: MLP decoder struggles with sharp features and thin structures.
- **No color/texture**: Only reconstructs geometry (silhouettes), not appearance.

## Extending This

- **More shapes**: Add composite shapes (unions, intersections) to the dataset
- **Real images**: Replace synthetic data with ShapeNet renderings
- **Better decoder**: Use positional encoding or hash grids for sharper features
- **Multi-view training**: Provide 2-3 views per shape for better reconstruction
- **Generative model**: Add a diffusion/flow model on top to generate novel shapes

## References

- [SDF-SRN: Learning Signed Distance 3D Object Reconstruction from Static Images](https://arxiv.org/abs/2010.10505) (Lin et al., NeurIPS 2020)
- [DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation](https://arxiv.org/abs/1901.05103) (Park et al., CVPR 2019)
- [Occupancy Networks: Learning 3D Reconstruction in Function Space](https://arxiv.org/abs/1812.03828) (Mescheder et al., CVPR 2019)

## License

MIT