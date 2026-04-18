# SVD-based Low-Rank Image Compression

Implementation and experiments for my MATH 275 (Mathematics for Artificial Intelligence) project on **Low-Rank Matrix Approximation** at Nazarbayev University, Spring 2026.

This repository reproduces the computational example from my project reports: compressing a grayscale image by truncating its Singular Value Decomposition (SVD), and empirically verifying the **Eckart–Young–Mirsky theorem (1936)**.

## What this does

Given a grayscale image stored as a matrix `A`, we compute its SVD `A = UΣVᵀ` and keep only the top `k` singular values and their corresponding vectors. This gives the rank-`k` approximation

```
A_k = U_k Σ_k V_kᵀ
```

which, by the Eckart–Young–Mirsky theorem, is the **closest rank-`k` matrix to `A`** in both the Frobenius and spectral norms.

## Results

Tested on the classic 512×512 **cameraman** benchmark image.

| k   | Storage (entries) | Compression | Frobenius error | Relative error |
|----:|------------------:|------------:|----------------:|---------------:|
|   5 |             5,125 |       51.2× |           51.32 |         17.20% |
|  20 |            20,500 |       12.8× |           30.20 |         10.12% |
|  50 |            51,250 |        5.1× |           18.97 |          6.36% |
| 100 |           102,500 |        2.6× |           11.73 |          3.93% |

The measured Frobenius errors match the theoretical prediction `√(σ_{k+1}² + ... + σ_r²)` to machine precision, which is a direct empirical verification of the Eckart–Young bound.

### Visual comparison

![Reconstructions](figures/reconstruction.png)

### Singular value spectrum and error decay

![Spectrum](figures/error_curves.png)

Only **k = 3** singular values are needed to capture 95% of the squared Frobenius energy, and **k = 21** for 99%. This is why even aggressive compression preserves the image content — natural images have a steeply decaying singular value spectrum.

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Reproduce all results and figures
python run_experiment.py
```

Output figures are saved to `figures/`.

## Using the library directly

```python
from svd_compression import low_rank_compress
from skimage import data

img = data.camera().astype(float) / 255.0
A_k, ratio, singular_values = low_rank_compress(img, k=50)

print(f"Compression ratio: {ratio:.1f}x")
```

## Repository layout

```
svd-image-compression/
├── svd_compression.py    # Core library: SVD compression + analysis helpers
├── run_experiment.py     # Reproduces the results reported in PR2
├── figures/              # Generated plots
├── requirements.txt
└── README.md
```

## References

- Eckart, C., & Young, G. (1936). *The approximation of one matrix by another of lower rank.* Psychometrika, 1(3), 211–218.
- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning.* Cambridge University Press.
- Strang, G. (2019). *Linear Algebra and Its Applications* (6th ed.). Wellesley-Cambridge Press.

## Author

Abylaikhan Seraliyev — BSc Biological Sciences, Nazarbayev University
