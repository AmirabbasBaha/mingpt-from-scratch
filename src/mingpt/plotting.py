import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .training import load_checkpoint


def plot_loss_curve(checkpoint_path: str, output_path: str):
    _, _, meta, step, history = load_checkpoint(checkpoint_path)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["train_loss"], label="train loss", alpha=0.7)
    ax.plot(history["val_loss_steps"], history["val_loss"], label="val loss", marker="o", markersize=3)
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"MiniGPT training curve ({step} steps)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
