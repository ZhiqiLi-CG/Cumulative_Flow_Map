"""Sample sketches for an evaluation set and report MS-SSIM and DreamSim (Table 3c); the per-sample
folders written to --output_dir (ori.jpg, ref.png, gen.png) are the material of Fig. 4.
"""
import torch
import os
import shutil
import math
import cv2
import numpy as np
import torchvision.transforms.functional as TF
import sys
from tqdm import tqdm
from PIL import Image
from transformers import AutoModelForImageSegmentation
from scipy.ndimage import gaussian_filter

from model import OneStepSketch, SwiftSketch, EMA
from utils.parser_util import train_args
from utils.model_util import get_model_args
from utils.get_data import ImageSVGDataset
from utils.sketch_utils import denormalize_points, rander_image_from_points, get_mask, create_masked_image
from refine_model.utils_refine.parser_util import generate_args as refine_generate_args

def create_data_set(cache_path):
    image_features_lst=[]
    normalized_svg_control_points_lst=[]
    real_rendered_images_lst=[]
   
    print("load data from cache", cache_path, flush=True)
    _cache = torch.load(cache_path)
    normalized_svg_control_points_lst, real_rendered_images_lst, image_features_lst = _cache['normalized_svg_control_points_lst'], _cache['real_rendered_images_lst'], _cache['image_features_lst']
    data_size=  len(normalized_svg_control_points_lst)   
    print("data size:",data_size, flush=True)
    dataset = ImageSVGDataset(normalized_svg_control_points_lst,real_rendered_images_lst, image_features_lst)
    return dataset

def get_alpha_bar(T):
    beta = torch.zeros(T, dtype=torch.float64)
    for i in range(T):
        t1 = i / T
        t2 = (i + 1) / T
        def beta_func(t):
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 0.4
        beta[i] = min(1 - beta_func(t2) / beta_func(t1), 0.999)
    alpha = 1 - beta
    alpha_bar = torch.ones(T, dtype=torch.float64)
    for t in range(T):
        alpha_bar[t] *= alpha[t] * alpha_bar[t-1] if t else alpha[t]
    return alpha_bar.float()

def sample_ddim(T, model, x0, image_features, alpha_bar):
    with torch.no_grad():
        seq = range(0, T)
        seq_next = [-1] + list(seq[:-1])
        n = x0.size(0)
        x0_preds = []
        xs = [x0]
        pairs = list(zip(reversed(seq), reversed(seq_next)))
        for i, j in pairs:
            t = (torch.ones(n,dtype=torch.long) * i).to(x0.device)
            next_t = (torch.ones(n,dtype=torch.long) * j).to(x0.device)
            at = alpha_bar[t].view(-1,1,1,1)
            at_next = alpha_bar[next_t] if j!=-1 else torch.ones(n).to(x0.device)
            at_next = at_next.view(-1,1,1,1)
            xt = xs[-1]
            x0_pred = model.real_forward(xt, t, t, image_features)
            x0_preds.append(x0_pred)
            eps = (xt - torch.sqrt(at) * x0_pred) / torch.sqrt(1 - at)
            xt_next = torch.sqrt(at_next) * x0_pred + torch.sqrt(1 - at_next) * eps
            xs.append(xt_next)
        return x0_preds[-1]

def sample_ddpm(T, model, x0, image_features, alpha_bar):
    with torch.no_grad():
        seq = range(0, T)
        seq_next = [-1] + list(seq[:-1])
        n = x0.size(0)
        x0_preds = []
        xs = [x0]
        pairs = list(zip(reversed(seq), reversed(seq_next)))
        for i, j in pairs:
            t = (torch.ones(n,dtype=torch.long) * i).to(x0.device)
            next_t = (torch.ones(n,dtype=torch.long) * j).to(x0.device)
            at = alpha_bar[t].view(-1,1,1,1)
            at_next = alpha_bar[next_t] if j!=-1 else torch.ones(n).to(x0.device)
            at_next = at_next.view(-1,1,1,1)
            xt = xs[-1]
            x0_pred = model.real_forward(xt, t, t, image_features)
            x0_preds.append(x0_pred)
            nonzero_mask = float(j != 0)
            xt_next = torch.sqrt(at_next) * x0_pred + nonzero_mask * torch.sqrt(1 - at_next) * torch.randn_like(xt)
            xs.append(xt_next)
        return x0_preds[-1]

def sample_ddim_mean(T, model, x0, image_features):
    with torch.no_grad():
        n = x0.size(0)
        t = (torch.ones(n,dtype=torch.long) * (T-1)).to(x0.device)
        next_t = (torch.ones(n,dtype=torch.long) * 0).to(x0.device)
        x1 = model.real_forward(x0, t, next_t, image_features)
        return x1

def sample_cfm(T, model, x0, image_features, alpha_bar, steps):
    """Few-step sampler (Algorithm 2 with the DDIM update): `steps` cumulative jumps (t -> r) over
    uniformly spaced timesteps. Not in the original research code, which only has the 1-step
    (`sample_ddim_mean`) and the instantaneous multi-step (`sample_ddim`, r = t) samplers; with
    steps == 1 it reduces to `sample_ddim_mean`."""
    with torch.no_grad():
        n = x0.size(0)
        times = [round(v) for v in np.linspace(T - 1, 0, steps + 1).tolist()]
        xt = x0
        for i, j in zip(times[:-1], times[1:]):
            t = (torch.ones(n,dtype=torch.long) * i).to(x0.device)
            next_t = (torch.ones(n,dtype=torch.long) * j).to(x0.device)
            x0_pred = model.real_forward(xt, t, next_t, image_features)
            if j == 0:
                return x0_pred
            at = alpha_bar[t].view(-1,1,1,1)
            at_next = alpha_bar[next_t].view(-1,1,1,1)
            eps = (xt - torch.sqrt(at) * x0_pred) / torch.sqrt(1 - at)
            xt = torch.sqrt(at_next) * x0_pred + torch.sqrt(1 - at_next) * eps

def control_points_to_pil_image(control_points, args):
    denormalize_control_points = denormalize_points(control_points.unsqueeze(0), args.scaling_factor, args.canvas_width)
    render_image_lst, _ = rander_image_from_points(denormalize_control_points, args.canvas_width, args.canvas_height)
    img = TF.to_pil_image(render_image_lst[0].permute(2, 0, 1))
    return img

def xdog_edge(
    img: np.ndarray,
    sigma: float = 0.8,
    k: float = 1.6,
    gamma: float = 0.98,
    epsilon: float = -0.1,
    phi: float = 200.0,
    output_uint8: bool = True,
):
    """
    xDoG edge extraction.

    Args:
        img: numpy image, shape (H, W) or (H, W, 3), dtype uint8 or float
        sigma: base Gaussian sigma
        k: scale multiplier between Gaussians
        gamma: weight for the second Gaussian
        epsilon: threshold
        phi: sharpness of tanh
        output_uint8: if True, output uint8 [0,255], else float32 [0,1]

    Returns:
        edge map, numpy array
    """

    # 1. Convert to grayscale
    if img.ndim == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img.copy()

    # 2. Normalize to [0,1]
    img_gray = img_gray.astype(np.float32)
    if img_gray.max() > 1.0:
        img_gray /= 255.0

    # 3. Gaussian blurs
    g1 = cv2.GaussianBlur(img_gray, (0, 0), sigmaX=sigma)
    g2 = cv2.GaussianBlur(img_gray, (0, 0), sigmaX=sigma * k)

    # 4. DoG
    dog = g1 - gamma * g2

    # 5. xDoG non-linearity
    xdog = np.ones_like(dog)
    mask = dog < epsilon
    xdog[mask] = 1.0 + np.tanh(phi * (dog[mask] - epsilon))

    # 6. Normalize
    xdog = np.clip(xdog, 0.0, 1.0)

    if output_uint8:
        return (xdog * 255).astype(np.uint8)
    else:
        return xdog

def _ssim_components(img1, img2, sigma=1.5, data_range=1.0, K1=0.01, K2=0.03):
    """
    Compute luminance, contrast, structure components for SSIM.
    """
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    mu1 = gaussian_filter(img1, sigma)
    mu2 = gaussian_filter(img2, sigma)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(img1 ** 2, sigma) - mu1_sq
    sigma2_sq = gaussian_filter(img2 ** 2, sigma) - mu2_sq
    sigma12   = gaussian_filter(img1 * img2, sigma) - mu1_mu2

    # luminance
    l = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)

    # contrast + structure
    cs = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)

    return l.mean(), cs.mean()

def ms_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    data_range: float = 1.0,
    weights = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
    sigma: float = 1.5,
):
    """
    Compute MS-SSIM between two grayscale images.

    Args:
        img1, img2: numpy arrays, shape (H, W)
        data_range: 1.0 for normalized images, 255 for uint8 images
        weights: MS-SSIM weights (default from original paper)
        sigma: Gaussian kernel sigma for SSIM

    Returns:
        ms-ssim score (float)
    """

    assert img1.shape == img2.shape, "Input images must have same shape"
    assert img1.ndim == 2, "Grayscale images only"

    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    if data_range != 1.0:
        img1 /= data_range
        img2 /= data_range

    levels = len(weights)
    mssim = []
    mcs = []

    for _ in range(levels):
        l, cs = _ssim_components(img1, img2, sigma=sigma)
        mssim.append(l)
        mcs.append(cs)

        # downsample by factor 2
        img1 = img1[::2, ::2]
        img2 = img2[::2, ::2]

    # MS-SSIM aggregation
    mssim = np.array(mssim)
    mcs = np.array(mcs)

    score = np.prod(mcs[:-1] ** weights[:-1]) * (mssim[-1] ** weights[-1])
    return float(score)

def compute_metrics(input_dir, data_folder, cache_name, output_dir, model_path, steps, sampler, dino_dir, args):
    # set torch
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.manual_seed(421)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load model
    model = OneStepSketch(**get_model_args(args))  
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    ema = EMA(model, decay=0.9999)
    ema.load_state_dict(checkpoint['ema_state_dict'])
    ema.train(False)
    # load input data
    cache_path = os.path.join(input_dir, cache_name)
    dataset = create_data_set(cache_path)
    data_size = len(dataset)
    # generate sketches
    x0 = torch.randn(data_size, args.num_paths, 4, 2).to(device)
    T = 50
    alpha_bar = get_alpha_bar(T).to(device)
    sample_batch_size = 100
    x1 = torch.zeros_like(x0)
    for start_idx in tqdm(range(0, data_size, sample_batch_size), desc="Generating sketches"):
        sample_batch = dataset[start_idx: start_idx + sample_batch_size]
        image_features = torch.stack(sample_batch[2], dim=0).to(device)
        x0_batch = x0[start_idx: start_idx + sample_batch_size]
        if sampler == "cfm" and steps == 1:
            x1[start_idx: start_idx + sample_batch_size] = sample_ddim_mean(T, model, x0_batch, image_features)
        elif sampler == "cfm":
            x1[start_idx: start_idx + sample_batch_size] = sample_cfm(T, model, x0_batch, image_features, alpha_bar, steps)
        elif sampler == "ddim":
            x1[start_idx: start_idx + sample_batch_size] = sample_ddim(T, model, x0_batch, image_features, alpha_bar)
        else:
            x1[start_idx: start_idx + sample_batch_size] = sample_ddpm(T, model, x0_batch, image_features, alpha_bar)
    # refine model
    refine_args = refine_generate_args()
    refine_model = SwiftSketch(**get_model_args(refine_args))
    refine_state_dict = torch.load(refine_args.refine_model_path, map_location='cpu')
    refine_model.load_state_dict(refine_state_dict)
    refine_model = refine_model.to(device)
    refine_model.eval()
    for start_idx in tqdm(range(0, data_size, sample_batch_size), desc="Refining sketches"):
        sample_batch = dataset[start_idx: start_idx + sample_batch_size]
        image_features = torch.stack(sample_batch[2], dim=0).to(device)
        indices_np = np.full((sample_batch_size,), 0) #t=0
        t = torch.from_numpy(indices_np).long().to(device)
        with torch.no_grad():
            x1[start_idx: start_idx + sample_batch_size] = refine_model(x=x1[start_idx: start_idx + sample_batch_size],  timesteps=t, image_features=image_features)
    # output images
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    
    idx = 0
    for f_ in tqdm(os.listdir(os.path.join(input_dir, data_folder)), desc="Saving output images"):
        data = np.load(os.path.join(input_dir, data_folder, f_))
        output_folder = os.path.join(output_dir, f"{idx}")
        os.makedirs(output_folder, exist_ok=True)
        with open(os.path.join(output_folder, "ori.jpg"), "wb") as f:
            f.write(data["image"])
        ref_sketch = TF.to_pil_image(dataset[idx][1].permute(2, 0, 1))
        gen_sketch = control_points_to_pil_image(x1[idx], args)
        ref_sketch.save(os.path.join(output_folder, "ref.png"))
        gen_sketch.save(os.path.join(output_folder, "gen.png"))
        idx += 1
    # compute ms-ssim
    ms_ssim_scores = torch.zeros(data_size)
    dreamsim_scores = torch.zeros(data_size)
    mask_model = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-1.4",trust_remote_code=True).to(device)
    if "utils" in sys.modules:
        del sys.modules["utils"]
    if dino_dir:
        sys.path.insert(0, dino_dir)
    from dreamsim import dreamsim
    dreamsim_model, preprocess = dreamsim(pretrained=True)
    for i in tqdm(range(data_size), desc="Computing Scores"):
        folder = os.path.join(output_dir, f"{i}")
        ori_image = Image.open(os.path.join(folder, "ori.jpg")).convert("RGB").resize((1024, 1024))
        mask = get_mask(ori_image, device, mask_model)
        masked_image = create_masked_image(ori_image, mask).resize((224, 224))
        masked_image_np = np.array(masked_image)
        edge_np = xdog_edge(masked_image_np, sigma=0.9, k=1.6, gamma=0.98, epsilon=0.0, phi=150,)
        cv2.imwrite(os.path.join(folder, "edge.png"), edge_np)
        gen = Image.open(os.path.join(folder, "gen.png")).convert("L")
        gen_np = np.array(gen)
        ms_ssim_scores[i] = ms_ssim(edge_np, gen_np, data_range=255.0)
        dreamsim_input1 = preprocess(masked_image.convert("L").convert("RGB")).to(device)
        dreamsim_input2 = preprocess(gen.convert("RGB")).to(device)
        dreamsim_scores[i] = dreamsim_model(dreamsim_input1, dreamsim_input2)
    # compute dreamsim
    print("Average MS-SSIM:", ms_ssim_scores.mean().item())
    print("Average DreamSim:", dreamsim_scores.mean().item())
    # return scores
    return
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input_dir", required=True, help="folder with the evaluation .npz folder and its cache file")
    parser.add_argument("--data_folder", required=True, help="sub-folder of input_dir with the .npz samples")
    parser.add_argument("--cache_name", required=True, help="dataset cache (.pt) inside input_dir")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--sampler", default="cfm", choices=["cfm", "ddim", "ddpm"],
                        help="cfm: 1 or few cumulative steps; ddim / ddpm: 50 instantaneous steps (baseline)")
    parser.add_argument("--dino_dir", default="", help="optional local torch-hub checkout of facebookresearch/dino for DreamSim")
    own, rest = parser.parse_known_args()
    sys.argv = sys.argv[:1] + rest          # model / refinement options are parsed by the SwiftSketch parsers
    args = train_args()
    compute_metrics(own.input_dir, own.data_folder, own.cache_name, own.output_dir, own.checkpoint,
                    own.steps, own.sampler, own.dino_dir, args)
