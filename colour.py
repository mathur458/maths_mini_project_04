import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from PIL import Image
from compress import do_svd, rebuild, compression_ratio, relative_error

path = sys.argv[1] if len(sys.argv) > 1 else "data/photo1.jpg"
img = Image.open(path).convert("RGB")
img.thumbnail((400, 400))
A = np.array(img, dtype=float)                 # shape (rows, cols, 3)
m, n = A.shape[0], A.shape[1]
parts = [do_svd(A[:, :, c]) for c in range(3)]  # SVD of red, green, blue


def rebuild_colour(k):
    out = np.zeros_like(A)
    for c in range(3):
        U, s, Vt = parts[c]
        out[:, :, c] = rebuild(U, s, Vt, k)
    return np.clip(out, 0, 255)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 6))
plt.subplots_adjust(bottom=0.2)
ax1.imshow(A.astype(np.uint8))
ax1.set_title("Original")
shown = ax2.imshow(rebuild_colour(1).astype(np.uint8))
ax1.axis("off")
ax2.axis("off")


def update(val):
    k = int(val)
    B = rebuild_colour(k)
    shown.set_data(B.astype(np.uint8))
    ax2.set_title(f"k = {k}   ratio = {compression_ratio(m, n, k):.1f}x   "
                  f"error = {relative_error(A, B) * 100:.1f}%")
    fig.canvas.draw_idle()


slider = Slider(plt.axes([0.2, 0.08, 0.6, 0.04]), "k", 1, min(m, n), valinit=20, valstep=1)
slider.on_changed(update)
update(20)
plt.show()
