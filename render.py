import configargparse
import os
import torch
import numpy as np
import imageio
from src.dataset import MZenDataset
from src.trainer import MZenTrainer
from src.camera import exp_map_so3

def config_parser():
    parser = configargparse.ArgumentParser()
    parser.add_argument('--config', is_config_file=True, help='config file path')
    parser.add_argument("--expname", type=str, help='experiment name')
    parser.add_argument("--basedir", type=str, default='3d/mzen/logs/', help='where to store ckpts and logs')
    parser.add_argument("--datadir", type=str, default='./data/MZen_BLEFF/Root', help='input data directory')
    parser.add_argument("--ckpt", type=str, required=True, help='checkpoint path')
    
    parser.add_argument("--multires", type=int, default=10, help='log2 of max freq for positional encoding (3D location)')
    parser.add_argument("--multires_views", type=int, default=4, help='log2 of max freq for positional encoding (2D direction)')
    parser.add_argument("--N_samples", type=int, default=64, help='number of coarse samples per ray')
    parser.add_argument("--N_rand", type=int, default=1024, help='batch size (number of random rays per gradient step)')
    
    parser.add_argument("--lrate", type=float, default=5e-4)
    parser.add_argument("--batch_size_imgs", type=int, default=4)
    parser.add_argument("--iters_A", type=int, default=0)
    parser.add_argument("--iters_B", type=int, default=0)
    parser.add_argument("--iters_C", type=int, default=0)

    return parser

def render():
    parser = config_parser()
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading dataset from {args.datadir}")
    dataset = MZenDataset(args.datadir)

    trainer = MZenTrainer(args, dataset)
    
    trainer.load_checkpoint(args.ckpt)
    
    print("Rendering training views...")
    save_dir = os.path.join(args.basedir, args.expname, 'render_test')
    
    with torch.no_grad():
        Rs = exp_map_so3(trainer.camera.r_vecs)
        ts = trainer.camera.t_vecs
        zooms = trainer.camera.zoom
        
        render_poses = {'Rs': Rs, 'ts': ts}
        render_zooms = zooms
        
        trainer.render_path(render_poses, render_zooms, save_dir, prefix="train_")
        
    print("Creating video...")
    images = []
    for i in range(len(dataset)):
        fname = os.path.join(save_dir, f"train_{i:03d}.png")
        if os.path.exists(fname):
            images.append(imageio.imread(fname))
            
    if images:
        imageio.mimsave(os.path.join(save_dir, 'video.mp4'), images, fps=30)
        print(f"Video saved to {os.path.join(save_dir, 'video.mp4')}")

if __name__ == '__main__':
    render()
