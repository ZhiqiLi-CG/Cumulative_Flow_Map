"""Train the sketch generator of Table 3c / Fig. 4 on ControlSketch.

`--method cfm` (default): cumulative flow map, DDIM instantiation, on the SwiftSketch architecture.
`--method swiftsketch`: the multi-step SwiftSketch baseline with the same network.
Built on the SwiftSketch training code.
"""
import os
import json
import torch
import torchvision
import math
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

from torch.utils.data import DataLoader
from utils.parser_util import train_args
from utils.model_util import create_model_and_diffusion
from utils.get_data import create_data_set
from utils.sketch_utils import denormalize_points, rander_image_from_points
from accelerate import Accelerator
from accelerate.utils import set_seed, DistributedDataParallelKwargs
from model import EMA, adaptive_l2_loss
from tqdm import tqdm
from diffusion.resample import create_named_schedule_sampler

def plot_loss_curve(tr_loss, save_path, te_loss=None, te_epochs=None, logscale=True):
    fig, ax = plt.subplots()

    if logscale:
        ax.semilogy(tr_loss, label='tr')
    else:
        ax.plot(tr_loss, label='tr')
    if te_loss is not None:
        te_epochs = np.asarray(te_epochs)
        if logscale:
            ax.semilogy(te_epochs-1, te_loss, label='te')  # assume te_epochs is 1-indexed
        else:
            ax.plot(te_epochs-1, te_loss, label='te')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.legend(loc='upper right')

    plt.savefig(save_path)
    plt.close(fig)


def save_image_row(imgs, filename, nrow, padding=2, normalize=False):
    """
        Join a batch of images with shape `[bs, 3, H, W]` into a single row and save it as a PNG file.

        **Args:**

        * `imgs` (Tensor): A tensor of images with shape `[bs, 3, H, W]`, where pixel values are typically in the range `[0, 1]` or `[0, 255]`.
        * `filename` (str): The path to save the output image, e.g., `'output.png'`.
        * `padding` (int): The number of pixels to pad between images.
        * `normalize` (bool): Whether to normalize pixel values to `[0, 1]` (useful if `imgs` are model outputs, e.g., in `[-1, 1]`).
    """
    grid = torchvision.utils.make_grid(imgs, nrow, padding=padding, normalize=normalize)
    img = TF.to_pil_image(grid)
    img.save(filename)

class DDIM_X1:
    def __init__(
        self, model, ema, nstrokes, fix_x0, T=50, beta_0=0.0001, beta_T=0.02, device='cpu',  time_dist=['uniform', -0.4, 1.0], 
        flow_ratio=0.5, adaptive_s= 0.01, nc_points=4, nfeats=2, diffusion=None
    ):
        self.model = model
        self.ema = ema
        self.nstrokes = nstrokes
        self.fix_x0 = fix_x0
        self.T=T
        self.device = device
        self.time_dist= time_dist        
        self.flow_ratio=flow_ratio
        self.jvp_fn = torch.func.jvp
        self.adaptive_s = adaptive_s
        self.nc_points= nc_points
        self.nfeats= nfeats
    
        self.alpha_bar, self.beta =self.calculate_ddim_parameter(beta_0, beta_T, T, device)

        self.diffusion = diffusion
        self.schedule_sampler = create_named_schedule_sampler("uniform", diffusion)

    def calculate_ddim_parameter(self, beta_0, beta_T, T, device):
        # beta = torch.linspace(beta_0, beta_T, T, dtype=torch.float64).to(device)
        beta = torch.zeros(T, dtype=torch.float64).to(device)
        for i in range(T):
            t1 = i / T
            t2 = (i + 1) / T
            def beta_func(t):
                return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 0.4
            beta[i] = min(1 - beta_func(t2) / beta_func(t1), 0.999)
        alpha = 1 - beta
        alpha_bar = torch.ones(T, dtype=torch.float64).to(device)
        for t in range(T):
            alpha_bar[t] *= alpha[t] * alpha_bar[t-1] if t else alpha[t]
        return alpha_bar.float(), beta.float()
    
    def sample_t_r(self, batch_size, T, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.randint(0, T, size=(batch_size, 2), dtype=np.int64)

        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid
            t = samples * T                      # 映射到(0, T)
            t = np.rint(t).astype(np.int64)      # 四舍五入成整数
            samples = np.clip(t, 0, T)                 # 防越界

        
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]

        half = num_selected // 2
        indices_r_eq_t = indices[:half]      # make r = t
        indices_t_eq_r = indices[half:]      # make t = r

        r_np[indices_r_eq_t] = t_np[indices_r_eq_t]
        t_np[indices_t_eq_r] = r_np[indices_t_eq_r]

        t = torch.tensor(t_np, device=device, dtype=torch.long)
        r = torch.tensor(r_np, device=device, dtype=torch.long)

        return t, r

    def simulate(self, t, X, alpha_bar, device):
        t = t.view(-1, 1, 1, 1)
        noise = torch.randn_like(X).to(device)
        xt = torch.sqrt(alpha_bar[t]).float() * X + torch.sqrt(1-alpha_bar[t]).float() * noise
        return noise, xt

    def calculate_weight(self, t,r, s, T):
        # β(∆t, s) = 1 − s + λs(1 − ∆t)
        lamb  = 3.0/2
        delta_t = (t-r)/T
        beta = 1-s + lamb*s*(1- delta_t)
        #print(beta)
        return beta

    def train(self, train_loader, optimizer, steps, start_step, args, sample_batch
    ):
        tr_losses = []
        te_losses = []
        model = self.model
        ii = start_step
        tr_loss, tr_loss_n  = 0, 0
        tr_loss_mse = 0
        with tqdm(range(start_step, steps), dynamic_ncols=True) as pbar:
            pbar.set_description("Training")
            for step in pbar:
                ii+=1
                batch = next(train_loader)                
                model.train()
                with accelerator.accumulate(model):
                    target_control_points, target_rendered_images, image_features = batch
                    target_rendered_images = target_rendered_images.permute(0 ,3, 1, 2)
                    assert self.nstrokes == target_control_points.shape[1], f"nstrokes in model config {self.nstrokes} does not match the data {target_control_points.shape[1]}"
                    assert self.nc_points == target_control_points.shape[2], f"nc_points in model config {self.nc_points} does not match the data {target_control_points.shape[2]}"
                    assert self.nfeats == target_control_points.shape[3], f"nfeats in model config {self.nfeats} does not match the data {target_control_points.shape[3]}"
                    batch_size = target_control_points.shape[0]
                    if args.method == "cfm":
                        # cumulative flow map, DDIM instantiation (JVP) + 0.2 LPIPS: OneStepSketch.forward
                        t, r = self.sample_t_r(batch_size, self.T, self.device)
                        noise, xt = self.simulate(t, target_control_points, self.alpha_bar, self.device)
                        loss, mse_loss = model(xt, t, r, image_features, False, target_control_points, target_rendered_images, self.diffusion, args, self.alpha_bar, self.beta)
                    else:
                        # SwiftSketch baseline: r = t, original loss
                        t, weights = self.schedule_sampler.sample(batch_size, self.device)
                        r = t.clone()
                        noise, xt = self.simulate(t, target_control_points, self.alpha_bar, self.device)
                        model_output = model.real_forward(xt, t, r, image_features)
                        unnormalized_model_output_points = model_output / args.scaling_factor
                        unnormalized_model_output_points = (unnormalized_model_output_points + 1) / 2
                        unnormalized_model_output_points = unnormalized_model_output_points * args.canvas_width
                        output_rendered_images, _= rander_image_from_points(unnormalized_model_output_points,args.canvas_width, args.canvas_height)
                        output_rendered_images = output_rendered_images.permute(0 ,3, 1, 2).to(self.device)
                        bs, nstrokes, ncpoints, nfeats = model_output.shape
                        model_output = model_output.reshape(bs, nstrokes, ncpoints*nfeats)# [bs,nstrokes, ncpoints*nfeats (8)]
                        target= target_control_points.reshape(bs, nstrokes, ncpoints*nfeats)
                        terms = self.diffusion.loss_func(output_rendered_images, target_rendered_images.detach(), model_output, target.detach(), mode= "train")
                        loss = (sum(list(terms.values())) * weights).mean()
                        mse_loss = loss

                    
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        # accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        self.ema.update_ema()
                        optimizer.zero_grad()     
                    tr_loss += loss.item()
                    tr_loss_mse += mse_loss.item()
                    tr_loss_n += 1
                accelerator.wait_for_everyone()
                if ii % args.save_interval == 0:
                    if accelerator.is_main_process:
                        tr_loss /= tr_loss_n
                        tr_loss_mse/=tr_loss_n
                        tr_losses.append(tr_loss)
                        te_losses.append(tr_loss_mse)
                        tr_loss,tr_loss_n = 0.0,0
                        tr_loss_mse = 0.0
                        plot_loss_curve(tr_losses, os.path.join(args.save_dir , 'loss.png'))       
                        plot_loss_curve(te_losses, os.path.join(args.save_dir , 'loss_mse.png'))

                        unwrapped_model = accelerator.unwrap_model(model)         
                        save_dict = {
                            'model_state_dict': unwrapped_model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'epoch': ii,
                            'ema_state_dict': self.ema.state_dict(),
                        }
                        torch.save(save_dict, os.path.join(args.save_dir, f'ckpt{ii}.pt'))

                        skip = 1
                        seq = range(0, self.T, skip)
                        with torch.no_grad():
                            xs, x0_preds = self.sample_ddim(seq, unwrapped_model, self.fix_x0, sample_batch)
                            self.save_results(x0_preds[-1], sample_batch, args, os.path.join(args.save_dir, f'img_{ii}_no_ema.png'))

                            xs, x0_preds = self.sample_ddim_mean(self.T, unwrapped_model, sample_batch_size, self.fix_x0, sample_batch)
                            self.save_results(x0_preds[-1], sample_batch, args, os.path.join(args.save_dir, f'img_{ii}_no_ema_one.png'))

                        self.ema.train(False)
                        unwrapped_model = accelerator.unwrap_model(model)
                        with torch.no_grad():
                            xs, x0_preds = self.sample_ddim(seq, unwrapped_model, self.fix_x0, sample_batch)
                            self.save_results(x0_preds[-1], sample_batch, args, os.path.join(args.save_dir, f'img_{ii}_ema.png'))
                            xs, x0_preds = self.sample_ddim_mean(self.T, unwrapped_model, sample_batch_size, self.fix_x0, sample_batch)
                            self.save_results(x0_preds[-1], sample_batch, args, os.path.join(args.save_dir, f'img_{ii}_ema_one.png'))
                        self.ema.train(True)
                    accelerator.wait_for_everyone()

    @torch.no_grad()
    def sample_ddim(self, seq, unwrapped_model, x0, sample_batch):
        unwrapped_model.eval()
        seq_next = [-1] + list(seq[:-1])
        x = x0
        n = x.size(0)
        image_features = torch.stack(sample_batch[2], dim=0).to(x.device)
        with torch.no_grad():
            x0_preds = []
            xs = [x]
            #for i, j in zip(reversed(seq), reversed(seq_next)):
            pairs = list(zip(reversed(seq), reversed(seq_next)))
            for i, j in tqdm(pairs, desc="DDIM sampling"):
                t = (torch.ones(n,dtype=torch.long) * i).to(x.device)
                next_t = (torch.ones(n,dtype=torch.long) * j).to(x.device)
                at =self.alpha_bar[t].view(-1,1,1,1)
                at_next = self.alpha_bar[next_t] if j!=-1 else torch.ones(n).to(x.device)
                at_next = at_next.view(-1,1,1,1)
                
                xt = xs[-1].to(x.device)
                x0_pred = unwrapped_model.real_forward(xt, t, t, image_features)
                x0_preds.append(x0_pred.to("cpu"))

                eps = (xt - torch.sqrt(at) * x0_pred) / torch.sqrt(1 - at)
                xt_next = (
                    torch.sqrt(at_next) * x0_pred
                    + torch.sqrt(1 - at_next) * eps
                )
                xs.append(xt_next.to('cpu'))

        return xs, x0_preds

    @torch.no_grad()
    def sample_ddim_mean(self, T , unwrapped_model,n_samples, x0, sample_batch):
        unwrapped_model.eval()
        x = x0
        n = x.size(0)
        image_features = torch.stack(sample_batch[2], dim=0).to(x.device)
        with torch.no_grad():
            x0_preds = []
            xs = [x]
            t = (torch.ones(n,dtype=torch.long) * (T-1)).to(x.device)
            next_t = (torch.ones(n,dtype=torch.long) * 0).to(x.device)
            xt = xs[-1].to(x.device)
            x0 = unwrapped_model.real_forward(xt, t, next_t, image_features)
            x0_preds.append(x0.to('cpu'))
            xs.append(x0.to('cpu'))
        return xs, x0_preds       

    def save_results(self, x_pred, sample_batch, args, file_path):
        sample_batch_size = len(sample_batch[0])
        real_image_lst = sample_batch[1]
        denormalize_control_points = denormalize_points(x_pred, args.scaling_factor, args.canvas_width)
        render_image_lst, _ = rander_image_from_points(denormalize_control_points, args.canvas_width, args.canvas_height)
        trans_real_image_lst = []
        trans_render_image_lst = []
        for i in range(sample_batch_size):
            trans_real_image_lst.append(real_image_lst[i].permute(2, 0, 1))
            trans_render_image_lst.append(render_image_lst[i].permute(2, 0, 1))
        save_image_row(trans_real_image_lst + trans_render_image_lst, file_path, nrow=sample_batch_size)

if __name__ == "__main__":
    # disable flash attention
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    # read args
    args = train_args()

    # accelerator
    loss_acc_step = 1
    use_half_precision = False
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    if use_half_precision:
        accelerator = Accelerator(gradient_accumulation_steps=loss_acc_step,mixed_precision='fp16',kwargs_handlers=[ddp_kwargs])
    else:
        accelerator = Accelerator(gradient_accumulation_steps=loss_acc_step,kwargs_handlers=[ddp_kwargs])

    # set seed
    set_seed(421, device_specific=True)

    # set dir
    if args.save_dir is None:
        raise FileNotFoundError('save_dir was not specified.')
    if not args.cache_path_dir:
        args.cache_path_dir= args.save_dir
    if os.path.exists(args.save_dir) and not args.overwrite:
        raise FileExistsError('save_dir [{}] already exists.'.format(args.save_dir))
    elif not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    logs_dir = os.path.join(args.save_dir, 'logs')
    
    # save args
    args_path = os.path.join(args.save_dir, 'args.json')
    with open(args_path, 'w') as fw:
        json.dump(vars(args), fw, indent=4, sort_keys=True)
    
    # create model
    model, diffusion = create_model_and_diffusion(args)

    # create optimizer
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.parameters(),
                "lr": args.lr
            }
        ],
        weight_decay=args.weight_decay
    )

    if args.resume_checkpoint:
        checkpoint = torch.load(args.resume_checkpoint, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        for param_group in optimizer.param_groups:
            print(param_group.keys(),param_group['betas'],param_group['lr'],param_group['weight_decay'])
            param_group['lr'] = args.lr
            param_group['weight_decay'] = args.weight_decay

    # create dataset
    print("start data creation", flush=True)
    train_dataset = create_data_set(args.train_data_dir, args.target_key_name ,args.image_features_type, args.canvas_width,args.canvas_height, args.scaling_factor, args.cat_data_size ,args.sort_by, args.use_data_cache, args.cache_path_dir, args.data_name)
    dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)

    # prepare
    model, optimizer, dataloader = accelerator.prepare(model,optimizer,dataloader)

    # ema
    ema = EMA(model, decay=0.9999)
    if args.resume_checkpoint:
        ema.load_state_dict(checkpoint['ema_state_dict'])

    # training loop
    def cycle(iterable):
        while True:
            for i in iterable:
                yield i
    dataloader = cycle(dataloader) 
    
    start_step = 0
    if args.resume_checkpoint:
        def parse_resume_step_from_filename(filename):
            """
            Parse filenames of the form path/to/ckptNNNNNN.pt, where NNNNNN is the
            checkpoint's number of epochs.
            """
            split = filename.split("ckpt")
            if len(split) < 2:
                return 0
            split1 = split[-1].split(".")[0]
            try:
                return int(split1)
            except ValueError:
                return 0
        start_step = parse_resume_step_from_filename(args.resume_checkpoint)
    
    sample_batch_size = 10
    sample_batch = train_dataset[: sample_batch_size]

    fix_x0 = torch.randn(sample_batch_size, args.num_paths, 4, 2).to(accelerator.device)
    
    model_wrapper = DDIM_X1(model, ema, args.num_paths, fix_x0, args.diffusion_steps, device=accelerator.device, diffusion=diffusion)
    args.save_dir = os.path.join(args.save_dir, f'seed{args.seed}_lr{args.lr}_bs{args.batch_size}_T{args.diffusion_steps}')
    os.makedirs(args.save_dir, exist_ok=True)
    model_wrapper.train(dataloader, optimizer, steps=args.num_steps, start_step=start_step, args=args, sample_batch=sample_batch)
