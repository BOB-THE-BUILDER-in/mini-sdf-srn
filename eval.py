"""
Evaluation script for Mini SDF-SRN.

Loads a trained model and:
1. Renders novel views from angles never seen during training
2. Extracts 3D meshes via marching cubes
3. Computes silhouette IoU across multiple viewpoints

Usage:
    python eval.py
    python eval.py --checkpoint outputs/best_model.pt --grid_res 128
"""

import torch
import argparse
import os
from pathlib import Path

from model import MiniSDFSRN
from dataset import (
    generate_dataset, SyntheticDataset, 
    render_silhouette_gt, specific_camera
)


def compute_iou(pred, gt, threshold=0.5):
    """Compute IoU between predicted and ground truth silhouettes."""
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * gt).sum()
    union = ((pred_binary + gt) > 0).float().sum()
    return (intersection / (union + 1e-8)).item()


def full_evaluation(model, dataset, out_dir, device, grid_res=64):
    """Run full evaluation on all shapes."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping image outputs")
        plt = None
    
    try:
        from skimage import measure
        has_skimage = True
    except ImportError:
        print("skimage not available, skipping mesh extraction")
        has_skimage = False
    
    model.eval()
    
    # Viewpoints for evaluation (azimuth, elevation)
    eval_views = [
        (0, 30, "front"),
        (45, 30, "front-right"),
        (90, 30, "right"),
        (135, 30, "back-right"),
        (180, 30, "back"),
        (225, 30, "back-left"),
        (270, 30, "left"),
        (315, 30, "front-left"),
        (0, 70, "top-front"),
        (90, 70, "top-right"),
    ]
    
    all_ious = []
    
    for shape_idx in range(len(dataset)):
        sample = dataset[shape_idx]
        shape = dataset.get_shape(shape_idx)
        image = sample["image"].unsqueeze(0).to(device)
        
        # Encode
        with torch.no_grad():
            latent = model.encoder(image)
        
        shape_ious = []
        
        if plt is not None:
            fig, axes = plt.subplots(3, len(eval_views), 
                                     figsize=(3 * len(eval_views), 9))
        
        for vi, (az, el, name) in enumerate(eval_views):
            cam_pos, view_mat = specific_camera(az, el)
            
            # Predicted silhouette
            with torch.no_grad():
                pred_silh = model.renderer(
                    model.decoder, latent,
                    cam_pos.unsqueeze(0).to(device),
                    view_mat.unsqueeze(0).to(device),
                )
            
            # Ground truth silhouette
            gt_silh, _, gt_img = render_silhouette_gt(
                shape, cam_pos, view_mat, img_size=64
            )
            
            # IoU
            iou = compute_iou(pred_silh[0].cpu(), gt_silh)
            shape_ious.append(iou)
            
            if plt is not None:
                # Row 0: GT image
                axes[0, vi].imshow(gt_img.permute(1, 2, 0).numpy().clip(0, 1))
                axes[0, vi].set_title(f"{name}", fontsize=8)
                axes[0, vi].axis("off")
                
                # Row 1: Predicted silhouette
                axes[1, vi].imshow(pred_silh[0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                axes[1, vi].set_title(f"IoU: {iou:.2f}", fontsize=8)
                axes[1, vi].axis("off")
                
                # Row 2: GT silhouette
                axes[2, vi].imshow(gt_silh.numpy(), cmap="gray", vmin=0, vmax=1)
                axes[2, vi].set_title("GT", fontsize=8)
                axes[2, vi].axis("off")
        
        mean_iou = sum(shape_ious) / len(shape_ious)
        all_ious.append(mean_iou)
        
        if plt is not None:
            axes[0, 0].set_ylabel("GT render", fontsize=10)
            axes[1, 0].set_ylabel("Predicted", fontsize=10)
            axes[2, 0].set_ylabel("GT silh", fontsize=10)
            
            plt.suptitle(
                f"Shape {shape_idx} ({shape.shape_type}) — "
                f"Mean IoU: {mean_iou:.3f}\n"
                f"Top: GT shaded | Middle: Predicted silhouette | Bottom: GT silhouette",
                fontsize=12
            )
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"eval_shape{shape_idx:03d}.png"), dpi=120)
            plt.close()
        
        # Extract mesh
        if has_skimage:
            with torch.no_grad():
                sdf_grid = model.extract_sdf_grid(latent, grid_res=grid_res, bound=1.0)
            
            sdf_np = sdf_grid.cpu().numpy()
            try:
                verts, faces, normals, _ = measure.marching_cubes(sdf_np, level=0.0)
                verts = verts / grid_res * 2.0 - 1.0
                
                obj_path = os.path.join(out_dir, f"mesh_shape{shape_idx:03d}.obj")
                with open(obj_path, "w") as f:
                    f.write(f"# Shape {shape_idx}: {shape.shape_type}\n")
                    for v in verts:
                        f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                    for face in faces:
                        f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
                
                print(f"  Shape {shape_idx:3d} ({shape.shape_type:10s}): "
                      f"IoU={mean_iou:.3f} | "
                      f"Mesh: {len(verts)} verts, {len(faces)} faces")
            except Exception as e:
                print(f"  Shape {shape_idx:3d} ({shape.shape_type:10s}): "
                      f"IoU={mean_iou:.3f} | Mesh extraction failed: {e}")
        else:
            print(f"  Shape {shape_idx:3d} ({shape.shape_type:10s}): "
                  f"IoU={mean_iou:.3f}")
    
    # Summary
    overall_iou = sum(all_ious) / len(all_ious)
    print(f"\n{'='*60}")
    print(f"Overall Mean IoU across all shapes and views: {overall_iou:.3f}")
    print(f"{'='*60}")
    
    # Per-type breakdown
    type_ious = {}
    for i, shape in enumerate([dataset.get_shape(j) for j in range(len(dataset))]):
        t = shape.shape_type
        if t not in type_ious:
            type_ious[t] = []
        type_ious[t].append(all_ious[i])
    
    print("\nPer-type IoU:")
    for t, ious in sorted(type_ious.items()):
        print(f"  {t:12s}: {sum(ious)/len(ious):.3f} ({len(ious)} shapes)")
    
    # Save summary
    with open(os.path.join(out_dir, "eval_summary.txt"), "w") as f:
        f.write(f"Overall Mean IoU: {overall_iou:.3f}\n\n")
        f.write("Per-type IoU:\n")
        for t, ious in sorted(type_ious.items()):
            f.write(f"  {t:12s}: {sum(ious)/len(ious):.3f} ({len(ious)} shapes)\n")
        f.write(f"\nPer-shape IoU:\n")
        for i, iou in enumerate(all_ious):
            shape = dataset.get_shape(i)
            f.write(f"  Shape {i:3d} ({shape.shape_type:10s}): {iou:.3f}\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Mini SDF-SRN")
    parser.add_argument("--checkpoint", type=str, default="outputs/best_model.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--out_dir", type=str, default="outputs/eval",
                        help="Output directory for evaluation results")
    parser.add_argument("--grid_res", type=int, default=64,
                        help="Grid resolution for marching cubes")
    parser.add_argument("--cpu", action="store_true", help="Force CPU")
    
    args = parser.parse_args()
    
    # Device
    if torch.backends.mps.is_available() and not args.cpu:
        device = torch.device("mps")
        print("Using MPS")
    elif torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        print("Using CUDA")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt["args"]
    
    # Recreate model
    model = MiniSDFSRN(
        latent_dim=train_args["latent_dim"],
        hidden_dim=train_args["hidden_dim"],
        img_size=64,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded model from epoch {ckpt['epoch']} (loss: {ckpt['loss']:.4f})")
    
    # Recreate the same dataset (same random seed would be needed for exact match,
    # but the shapes are deterministic given n_shapes)
    # IMPORTANT: we use the same n_shapes so the same shapes are generated
    torch.manual_seed(42)
    import random
    random.seed(42)
    
    shapes = generate_dataset(n_shapes=train_args["n_shapes"])
    dataset = SyntheticDataset(shapes, img_size=64, device="cpu")
    
    # Output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Run evaluation
    print(f"\nEvaluating {len(dataset)} shapes from 10 viewpoints each...")
    print(f"Results will be saved to: {out_dir}/\n")
    
    full_evaluation(model, dataset, out_dir, device, grid_res=args.grid_res)
    
    print(f"\nDone! Check {out_dir}/ for:")
    print(f"  eval_shape*.png  — Per-shape novel view comparisons")
    print(f"  mesh_shape*.obj  — Extracted 3D meshes")
    print(f"  eval_summary.txt — IoU metrics")


if __name__ == "__main__":
    main()