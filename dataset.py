"""
Synthetic dataset of simple 3D shapes rendered from random viewpoints.
Each shape has an analytical SDF, so we can generate ground truth easily.
"""

import torch
import torch.nn.functional as F
import math
import random


class Shape:
    """A simple 3D shape with an analytical SDF."""
    
    def __init__(self, shape_type, params):
        self.shape_type = shape_type
        self.params = params  # dict of shape parameters
    
    def sdf(self, points):
        """Compute SDF at given 3D points. points: (N, 3)"""
        if self.shape_type == "sphere":
            r = self.params["radius"]
            center = self.params.get("center", torch.zeros(3))
            return torch.norm(points - center, dim=-1) - r
        
        elif self.shape_type == "box":
            size = self.params["size"]  # (3,) half-extents
            center = self.params.get("center", torch.zeros(3))
            q = torch.abs(points - center) - size
            return (torch.norm(torch.clamp(q, min=0.0), dim=-1) 
                    + torch.clamp(torch.max(q, dim=-1).values, max=0.0))
        
        elif self.shape_type == "ellipsoid":
            radii = self.params["radii"]  # (3,) radii along each axis
            center = self.params.get("center", torch.zeros(3))
            # Approximate SDF for ellipsoid
            p = (points - center) / radii
            r = torch.norm(p, dim=-1)
            return (r - 1.0) * torch.min(radii)
        
        elif self.shape_type == "cylinder":
            radius = self.params["radius"]
            height = self.params["height"]  # half-height
            center = self.params.get("center", torch.zeros(3))
            p = points - center
            # Distance to infinite cylinder along Y axis
            d_radial = torch.norm(p[..., [0, 2]], dim=-1) - radius
            d_height = torch.abs(p[..., 1]) - height
            outside = torch.norm(
                torch.stack([torch.clamp(d_radial, min=0), 
                           torch.clamp(d_height, min=0)], dim=-1), dim=-1)
            inside = torch.clamp(torch.max(d_radial, d_height), max=0)
            return outside + inside
        
        elif self.shape_type == "torus":
            R = self.params["major_radius"]
            r = self.params["minor_radius"]
            center = self.params.get("center", torch.zeros(3))
            p = points - center
            q_xz = torch.norm(p[..., [0, 2]], dim=-1) - R
            q = torch.stack([q_xz, p[..., 1]], dim=-1)
            return torch.norm(q, dim=-1) - r
        
        else:
            raise ValueError(f"Unknown shape type: {self.shape_type}")


def generate_dataset(n_shapes=50, device="cpu"):
    """Generate a dataset of random shapes with varied parameters."""
    shapes = []
    
    for i in range(n_shapes):
        # Cycle through shape types
        shape_type = ["sphere", "box", "ellipsoid", "cylinder", "torus"][i % 5]
        
        if shape_type == "sphere":
            params = {
                "radius": 0.3 + random.random() * 0.4,  # 0.3 to 0.7
                "center": torch.tensor([
                    (random.random() - 0.5) * 0.3,
                    (random.random() - 0.5) * 0.3,
                    (random.random() - 0.5) * 0.3
                ])
            }
        elif shape_type == "box":
            params = {
                "size": torch.tensor([
                    0.2 + random.random() * 0.3,
                    0.2 + random.random() * 0.3,
                    0.2 + random.random() * 0.3
                ]),
                "center": torch.tensor([
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2
                ])
            }
        elif shape_type == "ellipsoid":
            params = {
                "radii": torch.tensor([
                    0.2 + random.random() * 0.4,
                    0.2 + random.random() * 0.4,
                    0.2 + random.random() * 0.4
                ]),
                "center": torch.tensor([
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2
                ])
            }
        elif shape_type == "cylinder":
            params = {
                "radius": 0.2 + random.random() * 0.3,
                "height": 0.2 + random.random() * 0.4,
                "center": torch.tensor([
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2
                ])
            }
        elif shape_type == "torus":
            params = {
                "major_radius": 0.3 + random.random() * 0.2,
                "minor_radius": 0.08 + random.random() * 0.12,
                "center": torch.tensor([
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2,
                    (random.random() - 0.5) * 0.2
                ])
            }
        
        shapes.append(Shape(shape_type, params))
    
    return shapes


def random_camera(distance=2.0):
    """Generate a random camera pose looking at the origin.
    Returns: camera_pos (3,), view_matrix (4, 4)
    """
    # Random point on sphere
    theta = random.random() * 2 * math.pi  # azimuth
    phi = random.random() * math.pi * 0.6 + math.pi * 0.2  # elevation (avoid poles)
    
    pos = torch.tensor([
        distance * math.sin(phi) * math.cos(theta),
        distance * math.cos(phi),
        distance * math.sin(phi) * math.sin(theta),
    ])
    
    # Look-at matrix (OpenGL convention: camera looks along -Z)
    # forward_dir points FROM camera TOWARD origin
    forward_dir = -pos / torch.norm(pos)
    right = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), forward_dir)
    right = right / (torch.norm(right) + 1e-8)
    up = torch.linalg.cross(forward_dir, right)
    
    # In the view matrix, column 2 (Z-axis) should be -forward_dir
    # so that ray direction (0,0,-1) in camera space maps to forward_dir in world
    view = torch.eye(4)
    view[:3, 0] = right
    view[:3, 1] = up
    view[:3, 2] = -forward_dir  # negate so -Z points toward origin
    view[:3, 3] = pos
    
    return pos, view


def specific_camera(azimuth_deg, elevation_deg, distance=2.0):
    """Generate a camera at a specific angle. For evaluation."""
    theta = math.radians(azimuth_deg)
    phi = math.radians(90 - elevation_deg)
    
    pos = torch.tensor([
        distance * math.sin(phi) * math.cos(theta),
        distance * math.cos(phi),
        distance * math.sin(phi) * math.sin(theta),
    ])
    
    forward_dir = -pos / torch.norm(pos)
    right = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), forward_dir)
    right = right / (torch.norm(right) + 1e-8)
    up = torch.linalg.cross(forward_dir, right)
    
    view = torch.eye(4)
    view[:3, 0] = right
    view[:3, 1] = up
    view[:3, 2] = -forward_dir
    view[:3, 3] = pos
    
    return pos, view


def render_silhouette_gt(shape, camera_pos, view_matrix, img_size=64, 
                         fov=60.0, n_steps=64, device="cpu"):
    """Render a ground truth silhouette using sphere tracing on the analytical SDF.
    
    Returns:
        silhouette: (img_size, img_size) binary mask
        depth: (img_size, img_size) depth values
        image: (3, img_size, img_size) simple shaded image
    """
    # Generate rays
    aspect = 1.0
    fov_rad = math.radians(fov)
    h = math.tan(fov_rad / 2)
    
    y_coords = torch.linspace(h, -h, img_size, device=device)
    x_coords = torch.linspace(-h * aspect, h * aspect, img_size, device=device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
    
    # Ray directions in camera space
    dirs_cam = torch.stack([xx, yy, -torch.ones_like(xx)], dim=-1)
    dirs_cam = dirs_cam / torch.norm(dirs_cam, dim=-1, keepdim=True)
    
    # Transform to world space
    view = view_matrix.to(device)
    rot = view[:3, :3]  # rotation part
    cam_pos = view[:3, 3].to(device)
    
    dirs_world = torch.einsum("ij,hwj->hwi", rot, dirs_cam)
    
    # Sphere trace
    t = torch.ones(img_size, img_size, device=device) * 0.1  # start distance
    hit = torch.zeros(img_size, img_size, dtype=torch.bool, device=device)
    
    for step in range(n_steps):
        points = cam_pos[None, None, :] + t[..., None] * dirs_world
        points_flat = points.reshape(-1, 3).cpu()  # SDF on CPU (analytical)
        sdf_vals = shape.sdf(points_flat).to(device).reshape(img_size, img_size)
        
        # Update: advance by SDF value
        still_marching = ~hit & (t < 4.0)
        t = t + sdf_vals * still_marching.float()
        
        # Mark hits
        newly_hit = still_marching & (sdf_vals.abs() < 0.001)
        hit = hit | newly_hit
    
    silhouette = hit.float()
    
    # Simple shading for the image (approximate normal from SDF gradient)
    eps = 0.001
    hit_points = cam_pos[None, None, :] + t[..., None] * dirs_world
    hp = hit_points.reshape(-1, 3).cpu()
    
    # Finite difference normals
    dx = shape.sdf(hp + torch.tensor([eps, 0, 0])) - shape.sdf(hp - torch.tensor([eps, 0, 0]))
    dy = shape.sdf(hp + torch.tensor([0, eps, 0])) - shape.sdf(hp - torch.tensor([0, eps, 0]))
    dz = shape.sdf(hp + torch.tensor([0, 0, eps])) - shape.sdf(hp - torch.tensor([0, 0, eps]))
    normals = torch.stack([dx, dy, dz], dim=-1)
    normals = normals / (torch.norm(normals, dim=-1, keepdim=True) + 1e-8)
    normals = normals.to(device).reshape(img_size, img_size, 3)
    
    # Lambertian shading with light from camera
    light_dir = F.normalize(cam_pos, dim=0)
    shade = torch.clamp(torch.sum(normals * light_dir, dim=-1), 0, 1)
    shade = shade * silhouette  # mask out background
    
    # Color based on shape type (so the network can learn to distinguish)
    colors = {
        "sphere": torch.tensor([0.8, 0.3, 0.3], device=device),
        "box": torch.tensor([0.3, 0.8, 0.3], device=device),
        "ellipsoid": torch.tensor([0.3, 0.3, 0.8], device=device),
        "cylinder": torch.tensor([0.8, 0.8, 0.3], device=device),
        "torus": torch.tensor([0.8, 0.3, 0.8], device=device),
    }
    color = colors.get(shape.shape_type, torch.tensor([0.5, 0.5, 0.5], device=device))
    
    # Apply ambient + diffuse
    ambient = 0.2
    image = (ambient + (1 - ambient) * shade[..., None]) * color
    image = image * silhouette[..., None]  # mask background
    image = image.permute(2, 0, 1)  # (3, H, W)
    
    return silhouette, t * hit.float(), image


class SyntheticDataset:
    """Dataset that generates (image, silhouette, camera) tuples on the fly."""
    
    def __init__(self, shapes, img_size=64, device="cpu"):
        self.shapes = shapes
        self.img_size = img_size
        self.device = device
        
        # Pre-render one view per shape for the "training set"
        print("Pre-rendering training views...")
        self.data = []
        for i, shape in enumerate(shapes):
            cam_pos, view_mat = random_camera()
            silh, depth, image = render_silhouette_gt(
                shape, cam_pos, view_mat, img_size, device=device
            )
            self.data.append({
                "shape_idx": i,
                "image": image,
                "silhouette": silh,
                "camera_pos": cam_pos,
                "view_matrix": view_mat,
                "shape": shape,
            })
            if (i + 1) % 10 == 0:
                print(f"  Rendered {i+1}/{len(shapes)} shapes")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        d = self.data[idx]
        return {
            "image": d["image"],
            "silhouette": d["silhouette"],
            "camera_pos": d["camera_pos"].to(self.device),
            "view_matrix": d["view_matrix"].to(self.device),
            "shape_idx": d["shape_idx"],
        }
    
    def get_shape(self, idx):
        return self.data[idx]["shape"]


if __name__ == "__main__":
    # Quick test
    shapes = generate_dataset(n_shapes=5)
    print(f"Generated {len(shapes)} shapes")
    
    for s in shapes:
        print(f"  {s.shape_type}: {s.params}")
    
    # Test rendering
    cam_pos, view_mat = random_camera()
    silh, depth, image = render_silhouette_gt(shapes[0], cam_pos, view_mat)
    print(f"Silhouette shape: {silh.shape}, coverage: {silh.mean():.2%}")
    print(f"Image shape: {image.shape}, range: [{image.min():.3f}, {image.max():.3f}]")