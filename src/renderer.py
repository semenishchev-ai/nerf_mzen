import torch
import torch.nn.functional as F

def sample_stratified(rays_o, rays_d, near, far, N_samples, perturb=False):
    t_vals = torch.linspace(0., 1., steps=N_samples, device=rays_o.device)
    z_vals = near * (1.-t_vals) + far * (t_vals)
    
    z_vals = z_vals.expand([rays_o.shape[0], N_samples])
    
    if perturb:
        mids = .5 * (z_vals[...,1:] + z_vals[...,:-1])
        upper = torch.cat([mids, z_vals[...,-1:]], -1)
        lower = torch.cat([z_vals[...,:1], mids], -1)
        t_rand = torch.rand(z_vals.shape, device=rays_o.device)
        z_vals = lower + (upper - lower) * t_rand
        
    pts = rays_o[...,None,:] + rays_d[...,None,:] * z_vals[...,:,None]
    return pts, z_vals

def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0, white_bkgd=False):
    raw2alpha = lambda raw, dists, act_fn=F.relu: 1.-torch.exp(-act_fn(raw)*dists)

    dists = z_vals[...,1:] - z_vals[...,:-1]
    dists = torch.cat([dists, torch.tensor([1e10], device=z_vals.device).expand(dists[...,:1].shape)], -1)

    dists = dists * torch.norm(rays_d[...,None,:], dim=-1)

    rgb = torch.sigmoid(raw[...,:3])
    noise = 0.
    if raw_noise_std > 0.:
        noise = torch.randn(raw[...,3].shape, device=raw.device) * raw_noise_std

    alpha = raw2alpha(raw[...,3] + noise, dists)
    
    weights = alpha * torch.cumprod(torch.cat([torch.ones((alpha.shape[0], 1), device=alpha.device), 1.-alpha + 1e-10], -1), -1)[:, :-1]
    
    rgb_map = torch.sum(weights[...,None] * rgb, -2)
    depth_map = torch.sum(weights * z_vals, -1)
    acc_map = torch.sum(weights, -1)

    if white_bkgd:
        rgb_map = rgb_map + (1.-acc_map[...,None])

    return rgb_map, depth_map, acc_map, weights

def render_rays(rays_o, rays_d, network_fn, embed_fn, embeddirs_fn, near, far, N_samples, perturb=False, raw_noise_std=0., white_bkgd=False):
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
    
    return rgb_map, depth_map, acc_map
