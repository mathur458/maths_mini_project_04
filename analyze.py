import os
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from compress import (load_gray, do_svd, rebuild, values_stored, compression_ratio, relative_error, error_for_all_k, smallest_k)

folder = sys.argv[1] if len(sys.argv) > 1 else "data"
target = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05   # 5% error allowed
os.makedirs("results", exist_ok=True)

files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
table = []
all_k_rows = []
fig_all, ax_all = plt.subplots(figsize=(8, 5))

for f in files:
    name = os.path.splitext(f)[0]
    A = load_gray(os.path.join(folder, f))
    m, n = A.shape
    U, s, Vt = do_svd(A)
    errors = error_for_all_k(A, U, s, Vt)
    k = smallest_k(errors, target)
    ks = np.arange(1, len(s) + 1)
    storage_pct = [100 * values_stored(m, n, i) / (m * n) for i in ks]
    print(name, "k =", k, "error =", round(errors[k - 1] * 100, 2), "%")

    # Plots for this image: singular values, error vs k, original vs compressed
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ks, s)
    ax[0].set_yscale("log")
    ax[0].set_title("Singular values")
    ax[0].set_xlabel("index")
    ax[1].plot(ks, np.array(errors) * 100)
    ax[1].axhline(target * 100, linestyle="--", color="grey")
    ax[1].axvline(k, linestyle="--", color="red")
    ax[1].set_title(f"Error vs k (suggested k = {k})")
    ax[1].set_xlabel("k")
    ax[1].set_ylabel("error (%)")
    ax[2].imshow(np.clip(rebuild(U, s, Vt, k), 0, 255), cmap="gray", vmin=0, vmax=255)
    ax[2].set_title(f"Rebuilt with k = {k}")
    ax[2].axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(f"results/{name}.png")
    plt.close(fig)

    ax_all.plot(storage_pct, np.array(errors) * 100, label=name)
    for i in ks:
        all_k_rows.append([f, i, round(errors[i - 1] * 100, 3), round(storage_pct[i - 1], 2),
                           round(compression_ratio(m, n, i), 3)])

    Ak = rebuild(U, s, Vt, k)
    table.append([f, f"{m}x{n}", k, values_stored(m, n, k), m * n,
                  round(compression_ratio(m, n, k), 2),
                  round(100 - 100 * values_stored(m, n, k) / (m * n), 1),
                  round(relative_error(A, Ak) * 100, 2)])

ax_all.set_xlabel("storage used (% of original)")
ax_all.set_ylabel("error (%)")
ax_all.set_xlim(0, 100)
ax_all.set_title("Quality vs size for all images")
ax_all.legend()
fig_all.savefig("results/all_images.png")

header = ["image", "size", "k", "values_stored", "values_original",
          "compression_ratio", "storage_saved_%", "error_%"]
with open("results/results.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(header)
    writer.writerows(table)
with open("results/error_vs_k.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["image", "k", "error_%", "storage_%", "compression_ratio"])
    writer.writerows(all_k_rows)
for row in table:
    print(row)

print(U, s, Vt)