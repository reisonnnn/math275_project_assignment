# SVD-based Low-Rank Image Compression

Implementation and experiments for my MATH 275 (Mathematics for Artificial Intelligence) project on **Low-Rank Matrix Approximation**





## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Reproduce the main image-compression results (Progress Report 2)
python run_experiment.py

# Reproduce the extended experiments (Final Report):
# randomized SVD benchmark, Gaussian counterexample, PCA on Iris
python final_experiments.py

# Generate error heatmaps and energy retrieval curve (Final Report §4.2)
python generate_error_figures.py
```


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
├── svd_compression.py          # Core library: SVD compression + analysis helpers
├── run_experiment.py           # PR2 experiment: image compression on cameraman
├── final_experiments.py        # Randomized SVD, counterexample, PCA on Iris
├── generate_error_figures.py   # Error heatmaps and energy retrieval curve
├── figures/                    # Generated plots
├── requirements.txt
└── README.md
```


