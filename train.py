import configargparse
import os
import torch
import numpy as np
import random
from src.dataset import MZenDataset
from src.trainer import MZenTrainer
from src.camera import exp_map_so3

def config_parser():
    parser = configargparse.ArgumentParser()
    parser.add_argument('--config', is_config_file=True, help='config file path')
    parser.add_argument("--expname", type=str, default='default_dir', help='experiment name')
    parser.add_argument("--basedir", type=str, default='3d/mzen/logs/', help='where to store ckpts and logs')
    parser.add_argument("--datadir", type=str, default='./data/MZen_BLEFF/Root', help='input data directory')

    parser.add_argument("--N_rand", type=int, default=1024, help='batch size (number of random rays per gradient step)')
    parser.add_argument("--lrate", type=float, default=5e-4, help='learning rate')
    parser.add_argument("--batch_size_imgs", type=int, default=4, help='number of images to sample rays from per step')
    
    parser.add_argument("--iters_A", type=int, default=10000, help='iterations for Phase A')
    parser.add_argument("--iters_B", type=int, default=2000, help='iterations for Phase B')
    parser.add_argument("--iters_C", type=int, default=20000, help='iterations for Phase C')

    parser.add_argument("--multires", type=int, default=10, help='log2 of max freq for positional encoding (3D location)')
    parser.add_argument("--multires_views", type=int, default=4, help='log2 of max freq for positional encoding (2D direction)')
    parser.add_argument("--N_samples", type=int, default=64, help='number of coarse samples per ray')

    parser.add_argument("--ckpt", type=str, default=None, help='specific weights npy file to reload for coarse network')
    parser.add_argument("--render_only", action='store_true', help='do not train, generate render_path_spiral')

    return parser

def train():
    parser = config_parser()
    args = parser.parse_args()

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"Loading dataset from {args.datadir}")
    dataset = MZenDataset(args.datadir)

    trainer = MZenTrainer(args, dataset)

    if args.ckpt is not None:
        trainer.load_checkpoint(args.ckpt)

    if args.render_only:
        print("Rendering training views...")
        
        with torch.no_grad():
            Rs = exp_map_so3(trainer.camera.r_vecs)
            ts = trainer.camera.t_vecs
            zooms = trainer.camera.zoom
            
            render_poses = {'Rs': Rs, 'ts': ts}
            render_zooms = zooms
            
            save_dir = os.path.join(args.basedir, args.expname, 'render_only')
            trainer.render_path(render_poses, render_zooms, save_dir)
            return

    trainer.train()

if __name__ == '__main__':
    train()
