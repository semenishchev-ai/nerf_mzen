import torch
import torch.nn as nn
import numpy as np

def skew_symmetric(w):
    w0, w1, w2 = w.unbind(dim=-1)
    O = torch.zeros_like(w0)
    skew = torch.stack([
        torch.stack([O, -w2, w1], dim=-1),
        torch.stack([w2, O, -w0], dim=-1),
        torch.stack([-w1, w0, O], dim=-1)
    ], dim=-2)
    return skew

def exp_map_so3(w):
    theta = w.norm(dim=-1, keepdim=True)
    W = skew_symmetric(w)
    I = torch.eye(3, device=w.device)
    
    mask = theta < 1e-6
    theta_sq = theta**2
    
    A = 1 - theta_sq / 6
    B = 0.5 - theta_sq / 24
    
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)
    
    A_large = sin_theta / theta
    B_large = (1 - cos_theta) / theta_sq
    
    A = torch.where(mask, A, A_large)
    B = torch.where(mask, B, B_large)
    
    R = I + A[..., None] * W + B[..., None] * torch.matmul(W, W)
    return R

class LearnableCamera(nn.Module):
    def __init__(self, num_images, H, W, init_focal=None):
        super(LearnableCamera, self).__init__()
        self.num_images = num_images
        self.H = H
        self.W = W
        
        self.r_vecs = nn.Parameter(torch.randn(num_images, 3) * 0.1)
        self.t_vecs = nn.Parameter(torch.randn(num_images, 3) * 0.1)
        
        if init_focal is None:
            init_focal = 0.5 * W / np.tan(0.5 * np.pi / 3)
        
        self.focal = nn.Parameter(torch.tensor(float(init_focal)))
        self.cx = nn.Parameter(torch.tensor(float(W / 2)))
        self.cy = nn.Parameter(torch.tensor(float(H / 2)))
        
        self.zoom = nn.Parameter(torch.ones(num_images))

    def forward(self, image_indices):
        device = self.r_vecs.device
        
        r_vecs = self.r_vecs[image_indices]
        t_vecs = self.t_vecs[image_indices]
        zooms = self.zoom[image_indices]
        
        Rs = exp_map_so3(r_vecs)
        
        fx = self.focal * zooms
        fy = self.focal * zooms
        
        i, j = torch.meshgrid(torch.linspace(0, self.W-1, self.W, device=device), 
                              torch.linspace(0, self.H-1, self.H, device=device), indexing='xy')
        
        return Rs, t_vecs, fx, fy, self.cx, self.cy

    def get_rays(self, image_indices, pixel_coords=None):
        Rs, ts, fx, fy, cx, cy = self.forward(image_indices)
        
        if pixel_coords is None:
            device = Rs.device
            i, j = torch.meshgrid(torch.linspace(0, self.W-1, self.W, device=device), 
                                  torch.linspace(0, self.H-1, self.H, device=device), indexing='xy')
            pixel_coords = torch.stack([i, j], dim=-1).reshape(1, -1, 2).expand(len(image_indices), -1, -1)
            
        x = pixel_coords[..., 0]
        y = pixel_coords[..., 1]
        
        x_cam = (x - cx) / fx.unsqueeze(-1)
        y_cam = -(y - cy) / fy.unsqueeze(-1)
        
        z_cam = torch.ones_like(x_cam)
        dirs_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)
        
        rays_d = torch.sum(dirs_cam.unsqueeze(-2) * Rs.unsqueeze(1), -1)
        
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        
        rays_o = ts.unsqueeze(1).expand_as(rays_d)
        
        return rays_o, rays_d
