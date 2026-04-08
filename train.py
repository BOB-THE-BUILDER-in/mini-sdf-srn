"""
Training script for Mini SDF-SRN.

Trains the encoder-decoder to reconstruct 3D shapes from single-view images
using only silhouette supervision.

Usage:
    python train.py
    python train.py --epochs 500 --lr 1e-4
    python train.py --n_shapes 100 --batch_size 8
"""

import torch
import torch.nn.functional as F
import argparse
import os
import time
from pathlib import Path

from model import MiniSDFSRN
from dataset import generate_dataset, SyntheticDataset, render_silhouette_gt, specific_camera


def save_comparison(pred_silh, gt_silh, epoch, batch_idx, out_dir):
    """Save a side-by-side comparison of predicted vs ground truth silhouette."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    gt = gt_silh[0].detach().cpu().numpy()
    pred = pred_silh[0].detach().cpu().numpy()
    diff = abs(gt - pred)
    
    axes[0].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Ground truth silhouette")
    axes[0].axis("off")
    
    axes[1].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Predicted silhouette")
    axes[1].axis("off")
    
    axes[2].imshow(diff, cmap="hot", vmin=0, vmax=1)
    axes[2].set_title("Difference")
    axes[2].axis("off")
    
    plt.suptitle(f"Epoch {epoch}", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"train_progress_{epoch:04d}.png"), dpi=100)
    plt.close()


def save_novel_views(model, dataset, shape_idx, epoch, out_dir, device):
    """Render the reconstructed shape from novel viewpoints not seen during training."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    
    model.eval()
    
    # Get the training image for this shape
    sample = dataset[shape_idx]
    image = sample["image"].unsqueeze(0).to(device)
    
    # Encode to get latent code
    with torch.no_grad():
        latent = model.encoder(image)
    
    # Render from multiple novel viewpoints
    angles = [(0, 30), (45, 30), (90, 30), (135, 30), (180, 30), (270, 30)]
    
    fig, axes = plt.subplots(2, len(angles) + 1, figsize=(3 * (len(angles) + 1), 6))
    
    # Show training image
    train_img = sample["image"].cpu().permute(1, 2, 0).numpy()
    axes[0, 0].imshow(train_img.clip(0, 1))
    axes[0, 0].set_title("Training view")
    axes[0, 0].axis("off")
    
    train_silh = sample["silhouette"].cpu().numpy()
    axes[1, 0].imshow(train_silh, cmap="gray")
    axes[1, 0].set_title("GT silhouette")
    axes[1, 0].axis("off")
    
    shape = dataset.get_shape(shape_idx)
    
    for i, (az, el) in enumerate(angles):
        cam_pos, view_mat = specific_camera(az, el)
        cam_pos = cam_pos.to(device)
        view_mat = view_mat.to(device)
        
        # Predicted silhouette from network
        with torch.no_grad():
            pred_silh = model.renderer(
                model.decoder, latent,
                cam_pos.unsqueeze(0), view_mat.unsqueeze(0)
            )
        
        # Ground truth silhouette from analytical SDF
        gt_silh, _, _ = render_silhouette_gt(
            shape, cam_pos.cpu(), view_mat.cpu(), 
            img_size=64, device="cpu"
        )
        
        axes[0, i + 1].imshow(pred_silh[0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, i + 1].set_title(f"Pred {az}°")
        axes[0, i + 1].axis("off")
        
        axes[1, i + 1].imshow(gt_silh.numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, i + 1].set_title(f"GT {az}°")
        axes[1, i + 1].axis("off")
    
    plt.suptitle(
        f"Epoch {epoch} — {shape.shape_type} — Novel view comparison\n"
        f"Top: predicted from network | Bottom: ground truth",
        fontsize=12
    )
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"novel_views_{epoch:04d}_shape{shape_idx}.png"), dpi=100)
    plt.close()
    
    model.train()


def extract_mesh(model, dataset, shape_idx, epoch, out_dir, device):
    """Extract mesh via marching cubes from the predicted SDF."""
    try:
        from skimage import measure
    except ImportError:
        print("  (skimage not available, skipping mesh extraction)")
        return
    
    model.eval()
    
    sample = dataset[shape_idx]
    image = sample["image"].unsqueeze(0).to(device)
    
    with torch.no_grad():
        latent = model.encoder(image)
        sdf_grid = model.extract_sdf_grid(latent, grid_res=64, bound=1.0)
    
    sdf_np = sdf_grid.cpu().numpy()
    
    try:
        verts, faces, normals, _ = measure.marching_cubes(sdf_np, level=0.0)
        # Scale vertices to [-1, 1]
        verts = verts / 64.0 * 2.0 - 1.0
        
        # Save as OBJ
        obj_path = os.path.join(out_dir, f"mesh_{epoch:04d}_shape{shape_idx}.obj")
        with open(obj_path, "w") as f:
            for v in verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
        print(f"  Saved mesh: {obj_path} ({len(verts)} vertices, {len(faces)} faces)")
    except Exception as e:
        print(f"  Marching cubes failed: {e}")
    
    model.train()


def train(args):
    # Device setup
    if torch.backends.mps.is_available() and not args.cpu:
        device = torch.device("mps")
        print("Using MPS (Apple Silicon)")
    elif torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        print("Using CUDA")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    # Output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Seed for reproducibility (eval.py uses the same seed)
    torch.manual_seed(42)
    import random
    random.seed(42)
    
    # Generate dataset
    print(f"\nGenerating {args.n_shapes} synthetic shapes...")
    shapes = generate_dataset(n_shapes=args.n_shapes)
    dataset = SyntheticDataset(shapes, img_size=64, device="cpu")
    
    # Create model
    model = MiniSDFSRN(
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        img_size=64,
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {n_params:,} parameters")
    print(f"  Encoder: {sum(p.numel() for p in model.encoder.parameters()):,}")
    print(f"  Decoder: {sum(p.numel() for p in model.decoder.parameters()):,}")
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    
    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Latent dim: {args.latent_dim}")
    print()
    
    n_data = len(dataset)
    best_loss = float("inf")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()
        
        # Shuffle indices
        indices = torch.randperm(n_data)
        
        for batch_start in range(0, n_data, args.batch_size):
            batch_indices = indices[batch_start:batch_start + args.batch_size]
            
            # Gather batch
            images = []
            silhouettes = []
            cam_positions = []
            view_matrices = []
            
            for idx in batch_indices:
                sample = dataset[idx.item()]
                images.append(sample["image"])
                silhouettes.append(sample["silhouette"])
                cam_positions.append(sample["camera_pos"])
                view_matrices.append(sample["view_matrix"])
            
            images = torch.stack(images).to(device)
            gt_silh = torch.stack(silhouettes).to(device)
            cam_pos = torch.stack(cam_positions).to(device)
            view_mat = torch.stack(view_matrices).to(device)
            
            # Forward pass
            pred_silh, latent = model(images, cam_pos, view_mat)
            
            # Loss: binary cross-entropy between predicted and GT silhouettes
            loss_silh = F.binary_cross_entropy(
                pred_silh.clamp(1e-6, 1-1e-6), gt_silh,
                reduction="mean"
            )
            
            # Regularize latent codes (encourage compact latent space)
            loss_reg = 0.001 * (latent ** 2).mean()
            
            loss = loss_silh + loss_reg
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        scheduler.step()
        
        avg_loss = epoch_loss / n_batches
        elapsed = time.time() - t0
        
        # Logging
        if epoch % args.print_every == 0 or epoch == 1:
            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:4d}/{args.epochs} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"LR: {lr:.6f} | "
                  f"Time: {elapsed:.1f}s")
        
        # Save visualizations
        if epoch % args.vis_every == 0 or epoch == 1:
            # Save training comparison
            with torch.no_grad():
                sample = dataset[0]
                img = sample["image"].unsqueeze(0).to(device)
                cp = sample["camera_pos"].unsqueeze(0).to(device)
                vm = sample["view_matrix"].unsqueeze(0).to(device)
                pred, _ = model(img, cp, vm)
                gt = sample["silhouette"].unsqueeze(0).to(device)
            save_comparison(pred, gt, epoch, 0, out_dir)
            
            # Save novel view comparisons for a few shapes
            for si in range(min(3, n_data)):
                save_novel_views(model, dataset, si, epoch, out_dir, device)
            
            print(f"  → Saved visualizations to {out_dir}/")
        
        # Save mesh periodically
        if epoch % args.mesh_every == 0:
            for si in range(min(3, n_data)):
                extract_mesh(model, dataset, si, epoch, out_dir, device)
        
        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss": best_loss,
                "args": vars(args),
            }, os.path.join(out_dir, "best_model.pt"))
    
    # Final save
    torch.save({
        "epoch": args.epochs,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "loss": avg_loss,
        "args": vars(args),
    }, os.path.join(out_dir, "final_model.pt"))
    
    print(f"\nTraining complete! Best loss: {best_loss:.4f}")
    print(f"Outputs saved to: {out_dir}/")
    print(f"\nNext steps:")
    print(f"  python eval.py  — Run full evaluation with novel views and meshes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Mini SDF-SRN")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--latent_dim", type=int, default=128, help="Latent code dimension")
    parser.add_argument("--hidden_dim", type=int, default=256, help="SDF decoder hidden dim")
    parser.add_argument("--n_shapes", type=int, default=50, help="Number of training shapes")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--print_every", type=int, default=10, help="Print loss every N epochs")
    parser.add_argument("--vis_every", type=int, default=50, help="Save visualizations every N epochs")
    parser.add_argument("--mesh_every", type=int, default=100, help="Extract meshes every N epochs")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if MPS available")
    
    args = parser.parse_args()
    train(args)