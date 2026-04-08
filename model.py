"""
Mini SDF-SRN model:
  - CNN Encoder: image → latent code
  - SDF Decoder: latent code + 3D coordinate → SDF value  
  - Differentiable Renderer: SDF network → silhouette (via sphere tracing)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ImageEncoder(nn.Module):
    """CNN that encodes a 64x64 image into a latent code."""
    
    def __init__(self, latent_dim=128):
        super().__init__()
        # 64x64x3 → 32x32x32 → 16x16x64 → 8x8x128 → 4x4x256
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   # 64 → 32
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 32 → 16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # 16 → 8
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), # 8 → 4
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, latent_dim),
        )
    
    def forward(self, x):
        """x: (B, 3, 64, 64) → latent: (B, latent_dim)"""
        h = self.conv(x)
        h = h.reshape(h.shape[0], -1)
        return self.fc(h)


class SDFDecoder(nn.Module):
    """MLP that takes latent code + 3D coordinate → SDF value.
    
    This is the shared decoder — same architecture concept as DeepSDF.
    """
    
    def __init__(self, latent_dim=128, hidden_dim=256):
        super().__init__()
        input_dim = latent_dim + 3  # latent code + xyz
        
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            # Skip connection: re-inject input at layer 3
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 1),  # output: single SDF value
        ])
    
    def forward(self, latent, coords):
        """
        latent: (B, latent_dim) or (B, 1, latent_dim)
        coords: (B, N, 3) — N query points per shape
        Returns: (B, N) SDF values
        """
        B = coords.shape[0]
        N = coords.shape[1]
        
        # Expand latent to match coords
        if latent.dim() == 2:
            latent = latent.unsqueeze(1).expand(-1, N, -1)  # (B, N, latent_dim)
        
        # Concatenate latent + coords
        x = torch.cat([latent, coords], dim=-1)  # (B, N, latent_dim + 3)
        inp = x  # save for skip connection
        
        # Forward through layers with skip connection at layer 3
        for i, layer in enumerate(self.layers):
            if i == 3:
                x = torch.cat([x, inp], dim=-1)  # skip connection
            x = layer(x)
            if i < len(self.layers) - 1:  # no activation on final layer
                x = F.relu(x)
        
        return x.squeeze(-1)  # (B, N)


class DifferentiableRenderer(nn.Module):
    """Differentiable sphere-tracing renderer.
    
    Key idea: instead of hard binary silhouette, we use a soft sigmoid
    on the minimum SDF value along each ray. This makes the silhouette
    differentiable w.r.t. the SDF network parameters.
    """
    
    def __init__(self, img_size=64, fov=60.0, n_steps=48, near=0.5, far=3.5):
        super().__init__()
        self.img_size = img_size
        self.fov = fov
        self.n_steps = n_steps
        self.near = near
        self.far = far
        
        # Pre-compute ray directions (these don't change)
        fov_rad = math.radians(fov)
        h = math.tan(fov_rad / 2)
        
        y_coords = torch.linspace(h, -h, img_size)
        x_coords = torch.linspace(-h, h, img_size)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
        
        dirs = torch.stack([xx, yy, -torch.ones_like(xx)], dim=-1)
        dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)
        self.register_buffer("ray_dirs_cam", dirs)  # (H, W, 3)
    
    def forward(self, sdf_decoder, latent, camera_pos, view_matrix):
        """
        Render a differentiable silhouette.
        
        sdf_decoder: the SDF network
        latent: (B, latent_dim) — latent codes
        camera_pos: (B, 3) — camera positions
        view_matrix: (B, 4, 4) — camera-to-world transforms
        
        Returns: (B, H, W) soft silhouette
        """
        B = latent.shape[0]
        H = W = self.img_size
        device = latent.device
        
        # Transform ray directions to world space
        rot = view_matrix[:, :3, :3]  # (B, 3, 3)
        dirs_cam = self.ray_dirs_cam.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, 3)
        dirs_world = torch.einsum("bij,bhwj->bhwi", rot, dirs_cam)  # (B, H, W, 3)
        
        cam = camera_pos[:, None, None, :]  # (B, 1, 1, 3)
        
        # Sample points along each ray at fixed intervals
        # (simpler than actual sphere tracing, but differentiable)
        t_vals = torch.linspace(self.near, self.far, self.n_steps, device=device)
        
        # Points along rays: (B, H, W, n_steps, 3)
        points = cam.unsqueeze(3) + dirs_world.unsqueeze(3) * t_vals[None, None, None, :, None]
        
        # Reshape for SDF query: (B, H*W*n_steps, 3)
        points_flat = points.reshape(B, -1, 3)
        
        # Query SDF at all points
        # For memory efficiency, process in chunks
        chunk_size = H * W * 4  # process 4 depth samples at a time
        all_sdf = []
        for i in range(0, points_flat.shape[1], chunk_size):
            chunk = points_flat[:, i:i+chunk_size]
            sdf_chunk = sdf_decoder(latent, chunk)
            all_sdf.append(sdf_chunk)
        
        sdf_vals = torch.cat(all_sdf, dim=1)  # (B, H*W*n_steps)
        sdf_vals = sdf_vals.reshape(B, H, W, self.n_steps)
        
        # Soft silhouette: check if any point along the ray is near the surface
        # Use soft minimum: sigmoid(-min_sdf / temperature)
        min_sdf, _ = sdf_vals.min(dim=-1)  # (B, H, W)
        
        # Temperature controls sharpness of the silhouette
        temperature = 0.02
        silhouette = torch.sigmoid(-min_sdf / temperature)
        
        return silhouette


class MiniSDFSRN(nn.Module):
    """Full model: Encoder + Decoder + Renderer"""
    
    def __init__(self, latent_dim=128, hidden_dim=256, img_size=64):
        super().__init__()
        self.encoder = ImageEncoder(latent_dim=latent_dim)
        self.decoder = SDFDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.renderer = DifferentiableRenderer(img_size=img_size)
        self.latent_dim = latent_dim
    
    def forward(self, images, camera_pos, view_matrix):
        """
        Full forward pass: image → latent → render silhouette
        
        images: (B, 3, 64, 64)
        camera_pos: (B, 3)
        view_matrix: (B, 4, 4)
        
        Returns: predicted silhouette (B, H, W)
        """
        # Step 1-2: Encode image to latent code
        latent = self.encoder(images)
        
        # Step 3-4: Decode and render
        silhouette = self.renderer(self.decoder, latent, camera_pos, view_matrix)
        
        return silhouette, latent
    
    def extract_sdf_grid(self, latent, grid_res=64, bound=1.0):
        """Extract SDF on a regular 3D grid for marching cubes.
        
        latent: (1, latent_dim)
        Returns: (grid_res, grid_res, grid_res) SDF values
        """
        coords = torch.linspace(-bound, bound, grid_res, device=latent.device)
        xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing="ij")
        points = torch.stack([xx, yy, zz], dim=-1).reshape(1, -1, 3)
        
        # Query in chunks to save memory
        chunk_size = 16384
        all_sdf = []
        with torch.no_grad():
            for i in range(0, points.shape[1], chunk_size):
                chunk = points[:, i:i+chunk_size]
                sdf_chunk = self.decoder(latent, chunk)
                all_sdf.append(sdf_chunk)
        
        sdf = torch.cat(all_sdf, dim=1).reshape(grid_res, grid_res, grid_res)
        return sdf


if __name__ == "__main__":
    # Quick test
    device = "cpu"
    model = MiniSDFSRN(latent_dim=128, hidden_dim=256).to(device)
    
    # Count parameters
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Encoder params: {n_enc:,}")
    print(f"Decoder params: {n_dec:,}")
    print(f"Total params:   {n_total:,}")
    
    # Test forward pass
    B = 2
    images = torch.randn(B, 3, 64, 64)
    cam_pos = torch.randn(B, 3)
    cam_pos = cam_pos / cam_pos.norm(dim=-1, keepdim=True) * 2.0
    view_mat = torch.eye(4).unsqueeze(0).expand(B, -1, -1).clone()
    view_mat[:, :3, 3] = cam_pos
    
    silh, latent = model(images, cam_pos, view_mat)
    print(f"Output silhouette: {silh.shape}")
    print(f"Latent code: {latent.shape}")