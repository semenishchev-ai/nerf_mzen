import os
import urllib.request
import tarfile
import json
import numpy as np
import imageio
from PIL import Image
import shutil

DATASET_URL = "https://www.robots.ox.ac.uk/~ryan/nerfmm2021/BLEFF.tar.gz"
TARGET_DIR = "data/BLEFF"
OUTPUT_DIR = "data/MZen_BLEFF"

SCENES = ["root1", "roundtable1"] 

def download_and_extract():
    if not os.path.exists("data"):
        os.makedirs("data")
    
    tar_path = "data/BLEFF.tar.gz"
    if not os.path.exists(tar_path) and not os.path.exists(TARGET_DIR):
        print(f"Downloading {DATASET_URL}...")
        urllib.request.urlretrieve(DATASET_URL, tar_path)
        print("Download complete.")
    
    if not os.path.exists(TARGET_DIR):
        print("Extracting...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path="data")
        print("Extraction complete.")

def generate_multizoom(scene_name):
    print(f"Processing scene: {scene_name}")
    
    src_scene_dir = os.path.join(TARGET_DIR, "mix_rt", "t000r000", scene_name)
    
    if not os.path.exists(src_scene_dir):
        print(f"Scene dir not found at {src_scene_dir}")
        found = False
        for root, dirs, files in os.walk("data"):
            if scene_name in dirs:
                src_scene_dir = os.path.join(root, scene_name)
                found = True
                print(f"Found scene at {src_scene_dir}")
                break
        if not found:
            print(f"Scene {scene_name} not found in extracted data.")
            return

    dst_scene_dir = os.path.join(OUTPUT_DIR, scene_name)
    if os.path.exists(dst_scene_dir):
        shutil.rmtree(dst_scene_dir)
    os.makedirs(dst_scene_dir, exist_ok=True)
    os.makedirs(os.path.join(dst_scene_dir, "images"), exist_ok=True)
    
    image_dir = os.path.join(src_scene_dir, "images")
    if not os.path.exists(image_dir):
        print(f"No images dir in {src_scene_dir}")
        return
        
    images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.JPG'))])
    
    if not images:
        print(f"No images found in {image_dir}")
        return

    frames_data = []
    
    for i, img_name in enumerate(images):
        img_path = os.path.join(image_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        W, H = img.size
        
        TW, TH = 390, 260
        
        img_1x = img.resize((TW, TH), Image.BICUBIC)
        name_1x = f"{i:03d}_1x.png"
        img_1x.save(os.path.join(dst_scene_dir, "images", name_1x))
        frames_data.append({"file_path": f"images/{name_1x}", "zoom": 1.0})
        
        cw, ch = W // 2, H // 2
        left = (W - cw) // 2
        top = (H - ch) // 2
        img_2x_crop = img.crop((left, top, left + cw, top + ch))
        img_2x = img_2x_crop.resize((TW, TH), Image.BICUBIC)
        name_2x = f"{i:03d}_2x.png"
        img_2x.save(os.path.join(dst_scene_dir, "images", name_2x))
        frames_data.append({"file_path": f"images/{name_2x}", "zoom": 2.0})
        
        cw, ch = W // 4, H // 4
        left = (W - cw) // 2
        top = (H - ch) // 2
        img_4x_crop = img.crop((left, top, left + cw, top + ch))
        img_4x = img_4x_crop.resize((TW, TH), Image.BICUBIC)
        name_4x = f"{i:03d}_4x.png"
        img_4x.save(os.path.join(dst_scene_dir, "images", name_4x))
        frames_data.append({"file_path": f"images/{name_4x}", "zoom": 4.0})

    with open(os.path.join(dst_scene_dir, "dataset.json"), "w") as f:
        json.dump({"frames": frames_data}, f, indent=4)
        
    print(f"Generated {len(frames_data)} frames for {scene_name}.")

if __name__ == "__main__":
    download_and_extract()
    for scene in SCENES:
        generate_multizoom(scene)
