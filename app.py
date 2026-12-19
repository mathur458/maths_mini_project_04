import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
from compress import load_gray, do_svd, rebuild, compression_ratio, relative_error

folder = sys.argv[1] if len(sys.argv) > 1 else "data"
files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
if len(files) == 0:
    sys.exit("No images found in folder: " + folder)

# Load every image and do its SVD once
data = {}
for f in files:
    A = load_gray(os.path.join(folder, f))
    U, s, Vt = do_svd(A)
    data[f] = (A, U, s, Vt)

max_k = min(len(data[f][2]) for f in files)   # slider limit that works for every image
state = {"name": files[0]}                    # which image is selected now

fig = plt.figure(figsize=(13, 6))
ax_list = plt.axes([0.01, 0.3, 0.17, 0.5])    # image list (left)
ax1 = plt.axes([0.22, 0.2, 0.36, 0.7])        # original
ax2 = plt.axes([0.62, 0.2, 0.36, 0.7])        # compressed
radio = RadioButtons(ax_list, files)
slider = Slider(plt.axes([0.3, 0.06, 0.55, 0.04]), "k", 1, max_k, valinit=20, valstep=1)

def update(val=None):
    A, U, s, Vt = data[state["name"]]
    m, n = A.shape
    k = int(slider.val)
    Ak = rebuild(U, s, Vt, k)
    ax1.clear()
    ax1.imshow(A, cmap="gray", vmin=0, vmax=255)
    ax1.set_title("Original: " + state["name"])
    ax1.axis("off")
    ax2.clear()
    ax2.imshow(np.clip(Ak, 0, 255), cmap="gray", vmin=0, vmax=255)
    ax2.set_title(f"k = {k}   ratio = {compression_ratio(m, n, k):.1f}x   "
                  f"error = {relative_error(A, Ak) * 100:.1f}%", fontsize=10)
    ax2.axis("off")
    fig.canvas.draw_idle()

def choose_image(label):
    state["name"] = label
    update()

radio.on_clicked(choose_image)
slider.on_changed(update)
update()
plt.show()
