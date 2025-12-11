import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import imageio
from tqdm import tqdm
import torch.nn.functional as F

from .model import NeRF, get_embedder
from .camera import LearnableCamera, exp_map_so3
from .renderer import render_rays

class MZenTrainer:
    def __init__(self, args, dataset):
        self.args = args
        self.dataset = dataset
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.embed_fn, self.input_ch = get_embedder(args.multires)
        self.embeddirs_fn, self.input_ch_views = get_embedder(args.multires_views)
        
        self.model = NeRF(D=8, W=256, 
                          input_ch=self.input_ch, 
                          input_ch_views=self.input_ch_views, 
                          output_ch=4, 
                          skips=[4], 
                          use_viewdirs=True).to(self.device)
        
        self.camera = LearnableCamera(len(dataset), dataset.H, dataset.W).to(self.device)
        
        self.optimizer_nerf = None
        self.optimizer_cam = None
        
        self.current_phase = 'A'

    def create_optimizer(self, phase):
        lr = self.args.lrate
        
        if phase == 'A':
            nerf_params = list(self.model.parameters())
            cam_params = [self.camera.r_vecs, self.camera.t_vecs, self.camera.focal, self.camera.cx, self.camera.cy]
            
            self.optimizer = optim.Adam([
                {'params': nerf_params, 'lr': lr},
                {'params': cam_params, 'lr': lr * 0.1}
            ])
            
        elif phase == 'B':
            cam_params = [self.camera.r_vecs, self.camera.t_vecs, self.camera.zoom]
            self.optimizer = optim.Adam(cam_params, lr=lr * 0.1)
            
        elif phase == 'C':
            nerf_params = list(self.model.parameters())
            cam_params = list(self.camera.parameters())
            
            self.optimizer = optim.Adam([
                {'params': nerf_params, 'lr': lr * 0.5},
                {'params': cam_params, 'lr': lr * 0.05}
            ])

    def train_step(self, indices, phase):
        self.optimizer.zero_grad()
        
        loss_total = 0
        
        for idx in indices:
            # Generate grid of (x, y) coordinates
            # meshgrid(y, x, indexing='ij') produces Y, X grids where Y varies slowly (rows), X varies fast (cols)
            # This matches the order of img.reshape(-1, 3)
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(0, self.dataset.H-1, self.dataset.H),
                torch.linspace(0, self.dataset.W-1, self.dataset.W),
                indexing='ij'
            )
            # Stack as (x, y) to match camera.get_rays expectation
            coords = torch.stack([grid_x, grid_y], -1).reshape(-1, 2)
            
            select_inds = np.random.choice(coords.shape[0], size=[self.args.N_rand], replace=False)
            select_coords = coords[select_inds].to(self.device)
            
            select_coords_batch = select_coords.unsqueeze(0)
            idx_batch = torch.tensor([idx], device=self.device)
            
            rays_o, rays_d = self.camera.get_rays(idx_batch, select_coords_batch)
            rays_o = rays_o.squeeze(0)
            rays_d = rays_d.squeeze(0)
            
            target_rgb = self.dataset.all_images[idx].reshape(-1, 3)[select_inds].to(self.device)
            
            rgb_map, depth_map, acc_map = render_rays(rays_o, rays_d, 
                                                      self.model, 
                                                      self.embed_fn, 
                                                      self.embeddirs_fn, 
                                                      near=0.1, far=4.0, 
                                                      N_samples=self.args.N_samples)
            
            loss = F.mse_loss(rgb_map, target_rgb)
            loss_total += loss
            
        loss_total = loss_total / len(indices)
        loss_total.backward()
        self.optimizer.step()
        
        return loss_total.item()

    def run_phase_A(self):
        print("Starting Phase A: Global Pose Bootstrap (Wide-field only)")
        self.create_optimizer('A')
        
        indices = self.dataset.wide_field_indices
        if not indices:
            print("No wide-field images found!")
            return
            
        pbar = tqdm(range(self.args.iters_A))
        for i in pbar:
            img_batch_size = min(len(indices), self.args.batch_size_imgs)
            batch_indices = np.random.choice(indices, size=img_batch_size, replace=False)
            
            loss = self.train_step(batch_indices, 'A')
            pbar.set_description(f"Loss: {loss:.6f}")
            
            if (i + 1) % 1000 == 0:
                self.log_metrics_and_render(i + 1, loss, 'A')

    def run_phase_B(self):
        print("Starting Phase B: Pose Registration for Zoom-In")
        
        print("Initializing zoom-in poses from wide-field surrogates...")
        with torch.no_grad():
            wide_imgs = self.dataset.all_images[self.dataset.wide_field_indices].to(self.device)
            wide_indices = self.dataset.wide_field_indices
            
            for z_idx in self.dataset.zoom_in_indices:
                z_img = self.dataset.all_images[z_idx].to(self.device)
                z_zoom_guess = self.dataset.all_zooms[z_idx].item()
                
                best_mse = float('inf')
                best_w_idx = -1
                
                for i, w_idx in enumerate(wide_indices):
                    w_img = wide_imgs[i]
                    
                    H, W = w_img.shape[:2]
                    ch, cw = int(H / z_zoom_guess), int(W / z_zoom_guess)
                    top = (H - ch) // 2
                    left = (W - cw) // 2
                    
                    crop = w_img[top:top+ch, left:left+cw]
                    crop_t = crop.permute(2, 0, 1).unsqueeze(0)
                    resized = F.interpolate(crop_t, size=(H, W), mode='bilinear', align_corners=False)
                    resized = resized.squeeze(0).permute(1, 2, 0)
                    
                    mse = F.mse_loss(resized, z_img).item()
                    
                    if mse < best_mse:
                        best_mse = mse
                        best_w_idx = w_idx
                
                print(f"Zoom-in img {z_idx} matched with Wide-field {best_w_idx} (MSE: {best_mse:.4f})")
                self.camera.r_vecs.data[z_idx] = self.camera.r_vecs.data[best_w_idx].clone()
                self.camera.t_vecs.data[z_idx] = self.camera.t_vecs.data[best_w_idx].clone()
                self.camera.zoom.data[z_idx] = torch.tensor(z_zoom_guess).to(self.device)

        self.create_optimizer('B')
        indices = self.dataset.zoom_in_indices
        if not indices:
            return

        pbar = tqdm(range(self.args.iters_B))
        for i in pbar:
            img_batch_size = min(len(indices), self.args.batch_size_imgs)
            batch_indices = np.random.choice(indices, size=img_batch_size, replace=False)
            
            loss = self.train_step(batch_indices, 'B')
            pbar.set_description(f"Loss: {loss:.6f}")
            
            if (i + 1) % 1000 == 0:
                self.log_metrics_and_render(i + 1, loss, 'B')

    def run_phase_C(self):
        print("Starting Phase C: Joint Fine Optimization")
        self.create_optimizer('C')
        
        indices = list(range(len(self.dataset)))
        
        pbar = tqdm(range(self.args.iters_C))
        for i in pbar:
            img_batch_size = min(len(indices), self.args.batch_size_imgs)
            batch_indices = np.random.choice(indices, size=img_batch_size, replace=False)
            
            loss = self.train_step(batch_indices, 'C')
            pbar.set_description(f"Loss: {loss:.6f}")
            
            if (i + 1) % 1000 == 0:
                self.log_metrics_and_render(i + 1, loss, 'C')

    def save_checkpoint(self, path):
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'camera_state_dict': self.camera.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'phase': self.current_phase
        }
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path):
        if not os.path.exists(path):
            print(f"Checkpoint {path} not found.")
            return
        
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.camera.load_state_dict(checkpoint['camera_state_dict'])
        self.current_phase = checkpoint.get('phase', 'A')
        print(f"Loaded checkpoint from {path} (Phase {self.current_phase})")

    def render_path(self, render_poses, render_zooms, save_dir, prefix=""):
        os.makedirs(save_dir, exist_ok=True)
        print(f"Rendering {len(render_poses)} frames to {save_dir}...")
        
        with torch.no_grad():
            for i, (R, t, zoom) in enumerate(zip(render_poses['Rs'], render_poses['ts'], render_zooms)):
                H, W = self.dataset.H, self.dataset.W
                
                fx = self.camera.focal * zoom
                fy = self.camera.focal * zoom
                cx, cy = self.camera.cx, self.camera.cy
                
                u, v = torch.meshgrid(torch.linspace(0, W-1, W, device=self.device),
                                      torch.linspace(0, H-1, H, device=self.device), indexing='xy')
                
                x_cam = (u - cx) / fx
                y_cam = -(v - cy) / fy
                z_cam = torch.ones_like(x_cam)
                dirs_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)
                
                rays_d = torch.sum(dirs_cam.unsqueeze(-2) * R, -1)
                rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
                
                rays_o = t.expand_as(rays_d)
                
                chunk_size = 32*1024
                rgb_map = []
                
                rays_o_flat = rays_o.reshape(-1, 3)
                rays_d_flat = rays_d.reshape(-1, 3)
                
                for j in range(0, rays_o_flat.shape[0], chunk_size):
                    batch_o = rays_o_flat[j:j+chunk_size]
                    batch_d = rays_d_flat[j:j+chunk_size]
                    
                    rgb, _, _ = render_rays(batch_o, batch_d, 
                                          self.model, 
                                          self.embed_fn, 
                                          self.embeddirs_fn, 
                                          near=0.1, far=4.0, 
                                          N_samples=self.args.N_samples)
                    rgb_map.append(rgb.cpu())
                
                rgb_map = torch.cat(rgb_map, 0).reshape(H, W, 3)
                rgb_np = rgb_map.numpy()
                
                imageio.imwrite(os.path.join(save_dir, f"{prefix}{i:03d}.png"), (rgb_np * 255).astype(np.uint8))

    def log_metrics_and_render(self, step, loss, phase):
        psnr = -10. * np.log10(loss)
        tqdm.write(f"[Phase {phase}] Step {step}: Loss={loss:.6f}, PSNR={psnr:.2f}")
        
        # Render a test view (e.g., index 0)
        save_dir = os.path.join(self.log_dir, f"render_phase_{phase}")
        os.makedirs(save_dir, exist_ok=True)
        
        with torch.no_grad():
            # Use index 0 as test view
            idx = 0
            
            # Get camera params for idx 0
            R = exp_map_so3(self.camera.r_vecs[idx])
            t = self.camera.t_vecs[idx]
            zoom = self.camera.zoom[idx]
            
            H, W = self.dataset.H, self.dataset.W
            fx = self.camera.focal * zoom
            fy = self.camera.focal * zoom
            cx, cy = self.camera.cx, self.camera.cy
            
            u, v = torch.meshgrid(torch.linspace(0, W-1, W, device=self.device),
                                  torch.linspace(0, H-1, H, device=self.device), indexing='xy')
            
            x_cam = (u - cx) / fx
            y_cam = -(v - cy) / fy
            z_cam = torch.ones_like(x_cam)
            dirs_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)
            
            rays_d = torch.sum(dirs_cam.unsqueeze(-2) * R, -1)
            rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
            rays_o = t.expand_as(rays_d)
            
            chunk_size = 32*1024
            rgb_map = []
            rays_o_flat = rays_o.reshape(-1, 3)
            rays_d_flat = rays_d.reshape(-1, 3)
            
            for j in range(0, rays_o_flat.shape[0], chunk_size):
                batch_o = rays_o_flat[j:j+chunk_size]
                batch_d = rays_d_flat[j:j+chunk_size]
                rgb, _, _ = render_rays(batch_o, batch_d, self.model, self.embed_fn, self.embeddirs_fn, near=0.1, far=4.0, N_samples=self.args.N_samples)
                rgb_map.append(rgb.cpu())
            
            rgb_map = torch.cat(rgb_map, 0).reshape(H, W, 3)
            rgb_np = rgb_map.numpy()
            
            imageio.imwrite(os.path.join(save_dir, f"step_{step:06d}.png"), (rgb_np * 255).astype(np.uint8))

    def train(self):
        self.log_dir = os.path.join(self.args.basedir, self.args.expname)
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.run_phase_A()
        self.save_checkpoint(os.path.join(self.log_dir, "checkpoint_phase_A.pth"))
        
        self.run_phase_B()
        self.save_checkpoint(os.path.join(self.log_dir, "checkpoint_phase_B.pth"))
        
        self.run_phase_C()
        self.save_checkpoint(os.path.join(self.log_dir, "checkpoint_phase_C.pth"))
        
        print("Training complete.")
