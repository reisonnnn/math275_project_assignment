"""

"""

import numpy as np
import matplotlib.pyplot as plt
from skimage import data

np.random.seed(42)

img = data.camera().astype(float) / 255.0
m, n = img.shape

# Compute full SVD
U, s, Vt = np.linalg.svd(img, full_matrices=False)

# Build reconstructions at different ranks
ranks = [5, 20, 50, 100]

# ============================================================
# Figure: Error images |A - A_k|
# ============================================================
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# Top row: reconstructions
for i, k in enumerate(ranks):
    A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    A_k_clip = np.clip(A_k, 0, 1)
    axes[0, i].imshow(A_k_clip, cmap='gray', vmin=0, vmax=1)
    axes[0, i].set_title(f'Reconstruction $A_{{{k}}}$', fontsize=13)
    axes[0, i].axis('off')

# Bottom row: error images |A - A_k|
for i, k in enumerate(ranks):
    A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    error = np.abs(img - A_k)
    # Use a sequential colormap that highlights high values
    im = axes[1, i].imshow(error, cmap='hot', vmin=0, vmax=0.3)
    err_norm = np.linalg.norm(img - A_k, 'fro')
    axes[1, i].set_title(f'Error  $|A - A_{{{k}}}|$\n$\\|A-A_k\\|_F$ = {err_norm:.2f}',
                          fontsize=12)
    axes[1, i].axis('off')

# Add row labels on the left
fig.text(0.02, 0.72, 'Rank-$k$\napproximation',
         fontsize=13, fontweight='bold', ha='center', va='center')
fig.text(0.02, 0.28, 'Absolute\nerror image',
         fontsize=13, fontweight='bold', ha='center', va='center')

plt.suptitle('Where does the information loss occur? Error concentrates at edges and fine details.',
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('/home/claude/error_images.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved error_images.png")

# ============================================================
# Figure: Energy retrieval curve (cumulative)
# ============================================================
total_energy = np.sum(s**2)
cumulative_energy = np.cumsum(s**2) / total_energy * 100
k_95 = np.searchsorted(cumulative_energy, 95) + 1
k_99 = np.searchsorted(cumulative_energy, 99) + 1

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Left panel: full curve (log x axis for better visualization)
ax.semilogx(range(1, len(s)+1), cumulative_energy, 'b-', linewidth=2)
ax.axhline(95, color='orange', linestyle='--', alpha=0.7, linewidth=1.5, label='95% energy')
ax.axhline(99, color='red', linestyle='--', alpha=0.7, linewidth=1.5, label='99% energy')
ax.axvline(k_95, color='orange', linestyle=':', alpha=0.5)
ax.axvline(k_99, color='red', linestyle=':', alpha=0.5)
ax.set_xlabel('Number of singular values retained $k$ (log scale)', fontsize=12)
ax.set_ylabel('Energy retrieved (% of total)', fontsize=12)
ax.set_title('Energy retrieval (full range)', fontsize=13)
ax.set_ylim(0, 102)
ax.set_xlim(1, 512)
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=11)

# Right panel: zoomed on first 30
ax2.plot(range(1, 31), cumulative_energy[:30], 'b-', linewidth=2, marker='o', markersize=4)
ax2.axhline(95, color='orange', linestyle='--', alpha=0.7, linewidth=1.5, label='95% energy')
ax2.axhline(99, color='red', linestyle='--', alpha=0.7, linewidth=1.5, label='99% energy')
ax2.axvline(k_95, color='orange', linestyle=':', alpha=0.5)
ax2.axvline(k_99, color='red', linestyle=':', alpha=0.5)
ax2.annotate(f'$k={k_95}$:  95% energy\n(1.1% of full rank)',
             xy=(k_95, 95), xytext=(5.5, 77),
             fontsize=10, color='#B8860B',
             arrowprops=dict(arrowstyle='->', color='orange', alpha=0.6))
ax2.annotate(f'$k={k_99}$:  99% energy\n(4.1% of full rank)',
             xy=(k_99, 99), xytext=(22, 80),
             fontsize=10, color='darkred',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.6))
ax2.set_xlabel('Number of singular values retained $k$', fontsize=12)
ax2.set_ylabel('Energy retrieved (% of total)', fontsize=12)
ax2.set_title('Zoomed view: first 30 components', fontsize=13)
ax2.set_ylim(70, 101)
ax2.set_xlim(1, 30)
ax2.grid(True, alpha=0.3)

plt.suptitle(r'Energy Retrieval:  $E(k) \;=\; \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2} \times 100\%$',
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('/home/claude/energy_retrieval.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved energy_retrieval.png")

# Print numerical summary for the report
print("\n--- ENERGY RETRIEVAL SUMMARY ---")
for thr in [50, 80, 90, 95, 99, 99.9]:
    k = np.searchsorted(cumulative_energy, thr) + 1
    print(f"  {thr}% energy captured by k = {k}")

print("\nStorage for 99% energy retrieval:")
print(f"  k = {k_99}: storage = {k_99 * (m + n + 1):,} entries "
      f"(vs {m*n:,} original; {m*n/(k_99*(m+n+1)):.1f}x compression)")
