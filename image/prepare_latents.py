"""Encode an image folder to sd-vae-ft-mse latents (posterior mean x 0.18215), saved as a
(N, 4, 32, 32) tensor for the latent-space experiments.

    python prepare_latents.py --images <CelebA-HQ-256 folder> --out celebahq256_latents.pt
"""
import argparse
import os

import torch
import torchvision.transforms as T
from diffusers import AutoencoderKL
from PIL import Image
from tqdm import tqdm

LATENT_SCALE = 0.18215

transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae = AutoencoderKL.from_pretrained(args.vae).to(device)

    image_files = sorted([
        os.path.join(args.images, f)
        for f in os.listdir(args.images)
        if f.lower().endswith(("png", "jpg", "jpeg"))
    ])
    print(f"Found {len(image_files)} images.")

    all_latents = []
    for img_path in tqdm(image_files, mininterval=30):
        img = Image.open(img_path).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            z = vae.encode(x).latent_dist.mean * LATENT_SCALE
        all_latents.append(z.squeeze(0).cpu())

    all_latents = torch.stack(all_latents, dim=0)
    torch.save(all_latents, args.out)
    print(f"Saved latents {tuple(all_latents.shape)} to: {args.out}")


if __name__ == "__main__":
    main()
