import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms.functional as TF


def plot_loss_curve(tr_loss, save_path, logscale=True):
    fig, ax = plt.subplots()
    if logscale:
        ax.semilogy(tr_loss, label='tr')
    else:
        ax.plot(tr_loss, label='tr')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right')
    plt.savefig(save_path)
    plt.close(fig)


def save_image_row(imgs, filename, padding=2, normalize=False):
    """Save a batch of images [bs, 3, H, W] as one grid (10 per row)."""
    grid = torchvision.utils.make_grid(imgs, nrow=10, padding=padding, normalize=normalize)
    img = TF.to_pil_image(grid)
    img.save(filename)
