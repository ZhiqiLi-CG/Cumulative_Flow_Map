"""Training loop of the image experiment; `DDIM_X1` (trainers/ddim_x1.py) supplies the loss and the samplers."""
import os

import torch
from tqdm import tqdm

from ..utils import save_image_row, ddim_rescale, plot_loss_curve, decode_latents_general


class Trainer:
    """Subclasses provide `compute_loss(batch)`, `sample_multi_step(model)` and
    `sample_one_step(model)`."""

    def __init__(self, accelerator, model, ema, img_size, device, decoder=None,
                 decoder_scale=1.0, channel=3):
        self.accelerator = accelerator
        self.model = model
        self.ema = ema
        self.img_size = img_size
        self.device = device
        self.decoder = decoder
        self.decoder_scale = decoder_scale
        self.channel = channel
        self.fix_x0 = None

    # ------------------------------------------------------------------ hooks
    def compute_loss(self, batch):
        raise NotImplementedError

    def sample_multi_step(self, unwrapped_model, n_samples):
        raise NotImplementedError

    def sample_one_step(self, unwrapped_model, n_samples):
        raise NotImplementedError

    # ---------------------------------------------------------------- helpers
    def to_images(self, x):
        """Model-space samples -> images in [0, 1] on the CPU."""
        if self.decoder is None:
            return ddim_rescale(x)
        latents = x / self.decoder_scale
        imgs = decode_latents_general(self.decoder, latents, return_type="tensor")
        return imgs.to("cpu")

    def _validation_images(self, unwrapped_model, n, save_path, ii, tag, multi_step):
        if multi_step:
            x = self.sample_multi_step(unwrapped_model, n)
            save_image_row(self.to_images(x), os.path.join(save_path, f"img_{ii}_{tag}.png"))
        x = self.sample_one_step(unwrapped_model, n)
        save_image_row(self.to_images(x), os.path.join(save_path, f"img_{ii}_{tag}_one.png"))

    # ------------------------------------------------------------------- loop
    def train(self, train_loader, optimizer, max_steps, scheduler=None, save_int=500,
              sample_int=5000, save_path=None, validation_batch_size=50, start_step=0,
              multi_step_validation=True, latest_int=5000):
        accelerator = self.accelerator
        model = self.model
        tr_losses, te_losses = [], []
        ii = start_step
        tr_loss, tr_loss_n, tr_loss_mse = 0, 0, 0
        log_file = os.path.join(save_path, "training_log.txt")

        with tqdm(range(start_step, max_steps), dynamic_ncols=True,
                  disable=not accelerator.is_main_process, mininterval=30) as pbar:
            pbar.set_description("Training")
            for step in pbar:
                ii += 1
                batch = next(train_loader)
                model.train()
                with accelerator.accumulate(model):
                    if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                        batch = batch[0]
                    assert self.img_size == batch.shape[2] and self.img_size == batch.shape[3], "image size in the dataset should match the setting"
                    assert self.channel == batch.shape[1], "channel size in the dataset should match the setting"

                    batch = batch.to(self.device)
                    loss, mse_loss = self.compute_loss(batch)
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        self.ema.update_ema()
                        optimizer.zero_grad()
                        if scheduler: scheduler.step()
                    tr_loss += loss.item()
                    tr_loss_mse += mse_loss.item()
                    tr_loss_n += 1
                if accelerator.is_main_process:
                    with open(log_file, "a") as f:
                        f.write(f"{ii} {ii//save_int} {optimizer.param_groups[0]['lr']} {loss.item():.6f}\n")
                accelerator.wait_for_everyone()
                if ii % save_int == 0:
                    if accelerator.is_main_process:
                        tr_loss /= tr_loss_n
                        tr_loss_mse /= tr_loss_n
                        tr_losses.append(tr_loss)
                        te_losses.append(tr_loss_mse)
                        tr_loss, tr_loss_n = 0.0, 0
                        tr_loss_mse = 0.0
                        plot_loss_curve(tr_losses, os.path.join(save_path, 'loss.pdf'))
                        plot_loss_curve(te_losses, os.path.join(save_path, 'loss_mse.pdf'))

                        unwrapped_model = accelerator.unwrap_model(model)
                        save_dict = {
                            'model_state_dict': unwrapped_model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'epoch': ii,
                            'ema_state_dict': self.ema.state_dict(),
                        }
                        # training resumes from `latest.pt`.
                        if ii % latest_int == 0 or ii == max_steps:
                            tmp = os.path.join(save_path, 'latest.pt.tmp')
                            torch.save(save_dict, tmp)
                            os.replace(tmp, os.path.join(save_path, 'latest.pt'))
                        do_sample = (ii % sample_int == 0)
                        if do_sample:
                            torch.save(save_dict, os.path.join(save_path, f'epoch_{ii}.pt'))
                        with torch.no_grad():
                            self._validation_images(unwrapped_model, validation_batch_size,
                                                    save_path, ii, "no_ema", do_sample and multi_step_validation)
                        self.ema.train(False)
                        unwrapped_model = accelerator.unwrap_model(model)
                        with torch.no_grad():
                            self._validation_images(unwrapped_model, validation_batch_size,
                                                    save_path, ii, "ema", do_sample and multi_step_validation)
                        self.ema.train(True)
                    accelerator.wait_for_everyone()
