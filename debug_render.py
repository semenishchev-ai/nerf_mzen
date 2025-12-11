import torch
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
from src.dataset import MZenDataset
from src.trainer import MZenTrainer
from src.renderer import render_rays
from src.camera import exp_map_so3

def debug():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", type=str, default='./data/MZen_BLEFF/root1')
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--basedir", type=str, default='3d/mzen/logs/')
    parser.add_argument("--expname", type=str, default='debug')
    
    parser.add_argument("--multires", type=int, default=10)
    parser.add_argument("--multires_views", type=int, default=4)
    parser.add_argument("--N_samples", type=int, default=64)
    parser.add_argument("--N_rand", type=int, default=1024)
    parser.add_argument("--lrate", type=float, default=5e-4)
    parser.add_argument("--batch_size_imgs", type=int, default=4)
    parser.add_argument("--iters_A", type=int, default=0)
    parser.add_argument("--iters_B", type=int, default=0)
    parser.add_argument("--iters_C", type=int, default=0)
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading dataset from {args.datadir}")
    dataset = MZenDataset(args.datadir)
    
    print("\n--- 1. Data Loading Verification ---")
    img0 = dataset.all_images[0]
    print(f"Image 0 shape: {img0.shape}")
    print(f"Image 0 range: [{img0.min():.4f}, {img0.max():.4f}]")
    print(f"Image 0 mean: {img0.mean():.4f}")
    if img0.max() <= 0.01:
        print("WARNING: Image seems almost black!")
    
    trainer = MZenTrainer(args, dataset)
    trainer.load_checkpoint(args.ckpt)
    
    print("\n--- 2. Camera & Scene Scale Verification ---")
    t_vecs = trainer.camera.t_vecs.detach().cpu()
    print(f"Translation vectors range: X[{t_vecs[:,0].min():.2f}, {t_vecs[:,0].max():.2f}], "
          f"Y[{t_vecs[:,1].min():.2f}, {t_vecs[:,1].max():.2f}], "
          f"Z[{t_vecs[:,2].min():.2f}, {t_vecs[:,2].max():.2f}]")
    
    dists_to_origin = torch.norm(t_vecs, dim=1)
    print(f"Camera distances to origin: min={dists_to_origin.min():.2f}, max={dists_to_origin.max():.2f}, mean={dists_to_origin.mean():.2f}")
    
    print("\n--- 3. Ray Generation & Rendering Debug ---")
    idx = 0
    H, W = dataset.H, dataset.W
    cx, cy = W // 2, H // 2
    
    idx_batch = torch.tensor([idx], device=device)
    # Center pixel
    coords = torch.tensor([[cx, cy]], dtype=torch.float32, device=device) # x, y
    coords_batch = coords.unsqueeze(0)
    
    rays_o, rays_d = trainer.camera.get_rays(idx_batch, coords_batch)
    rays_o = rays_o.squeeze(0)
    rays_d = rays_d.squeeze(0)
    
    print(f"Ray Origin: {rays_o[0].detach().cpu().numpy()}")
    print(f"Ray Direction: {rays_d[0].detach().cpu().numpy()}")
    
    dot_prod = torch.sum(rays_o * rays_d, dim=-1)
    print(f"Dot(o, d): {dot_prod.item():.4f}")
    
    print("\n--- 4. Model Output & Integration ---")
    rgb_map, depth_map, acc_map, weights, raw_rgb, raw_sigma, z_vals = render_rays_debug(rays_o, rays_d, 
                                                  trainer.model, 
                                                  trainer.embed_fn, 
                                                  trainer.embeddirs_fn, 
                                                  near=0.1, far=4.0, 
                                                  N_samples=args.N_samples)
    
    print(f"Final RGB: {rgb_map[0].detach().cpu().numpy()}")
    print(f"Final Depth: {depth_map[0].item():.4f}")
    print(f"Accumulated Opacity: {acc_map[0].item():.4f}")
    print(f"Max Weight: {weights.max().item():.4f}")
    
    print(f"Raw RGB range: [{raw_rgb.min():.4f}, {raw_rgb.max():.4f}]")
    print(f"Raw Sigma range: [{raw_sigma.min():.4f}, {raw_sigma.max():.4f}]")
    
    print(f"Z vals range: [{z_vals.min():.4f}, {z_vals.max():.4f}]")
    
    if raw_sigma.max() < 0.1:
        print("WARNING: Max sigma is very low. Model might be predicting empty space.")
        
    if weights.max() < 0.01:
        print("WARNING: Weights are very low. Ray did not hit anything opaque.")

def render_rays_debug(rays_o, rays_d, network_fn, embed_fn, embeddirs_fn, near, far, N_samples, perturb=False, raw_noise_std=0., white_bkgd=False):
    from src.renderer import sample_stratified, raw2outputs
    
    pts, z_vals = sample_stratified(rays_o, rays_d, near, far, N_samples, perturb)
    
    viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
    viewdirs = viewdirs[:,None].expand(pts.shape)
    
    pts_flat = pts.reshape(-1, 3)
    viewdirs_flat = viewdirs.reshape(-1, 3)
    
    embedded = embed_fn(pts_flat)
    embedded_dirs = embeddirs_fn(viewdirs_flat)
    
    inputs = torch.cat([embedded, embedded_dirs], -1)
    
    raw = network_fn(inputs)
    raw = raw.reshape(list(pts.shape[:-1]) + [4])
    
    rgb_map, depth_map, acc_map, weights = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd)
    
    return rgb_map, depth_map, acc_map, weights, torch.sigmoid(raw[..., :3]), raw[..., 3], z_vals

if __name__ == "__main__":
    debug()
