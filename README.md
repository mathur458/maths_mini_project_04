# SVD Image Compression

Compress a grayscale image by keeping only the top k singular values, and see the trade-off between quality and size.

## Setup
    pip install -r requirements.txt

Put at least 5 images (your photos or scanned notes) in a folder called `data/`.

## Run
    python app.py                      # list of all images in data/ (click to choose) + slider for k
    python analyze.py data             # plots + results table for all images (5% error target)
    python analyze.py data 0.02        # same, but allow only 2% error
    python colour.py data/photo1.jpg   # stretch goal: colour image (R, G, B separately)

Outputs go to `results/`: one plot sheet per image, `all_images.png` (quality vs size), `results.csv` (summary table) and `error_vs_k.csv` (error, storage and ratio for every k of every image).

## Files
- `compress.py` : all the maths functions (SVD, rebuild, storage, error, smallest k)
- `app.py` : slider tool
- `analyze.py` : plots and results table
- `colour.py` : colour version
- `svd_compression.ipynb` : notebook with the maths explained and the same code

## Maths used
- Image = matrix A (m x n). SVD: A = U * diag(s) * Vt, singular values s are sorted large to small.
- Rank-k image: A_k = U[:, :k] * diag(s[:k]) * Vt[:k, :]  (rank of A_k is k)
- Values stored: k*(m+n+1) instead of m*n. Compression ratio = m*n / (k*(m+n+1)).
- Error: Frobenius norm, ||A - A_k|| / ||A||, where ||X|| = square root of the sum of squares of all entries.
- Suggested k: the smallest k whose error is below the chosen target.

## Data dictionary (results.csv)
| column | meaning |
|---|---|
| image, size | file name, rows x columns |
| k | smallest k meeting the error target |
| values_stored | k*(m+n+1) |
| values_original | m*n |
| compression_ratio | original / stored |
| storage_saved_% | percentage of storage saved |
| error_% | relative Frobenius error in percent |

`error_vs_k.csv` columns: image, k, error_%, storage_% (of original), compression_ratio.

## Limitations
Not as good as JPEG. Text with sharp edges needs a larger k than smooth photos. For large k the "compressed" version stores more than the original (ratio below 1).
