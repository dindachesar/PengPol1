import cv2
import matplotlib.pyplot as plt

# Baca gambar
path = "img/compactdisk.jpg"
original = cv2.imread(path)

if original is None:
    raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")

# Konversi ke grayscale
gray_img = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

# Reduksi noise dengan Gaussian blur
denoised = cv2.GaussianBlur(gray_img, (3, 3), 0)

# Peningkatan kontras dengan CLAHE
enhancer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced = enhancer.apply(denoised)

# Deteksi tepi dengan Canny
edges_std = cv2.Canny(enhanced, 100, 200)

# --- Visualisasi Tahap 1 ---
fig1, axes1 = plt.subplots(2, 3, figsize=(12, 8))

axes1[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
axes1[0, 0].set_title("1. Gambar Asli")
##axes1[0, 0].axis("off")

axes1[0, 1].imshow(gray_img, cmap="gray")
axes1[0, 1].set_title("2. Grayscale")
##axes1[0, 1].axis("off")

axes1[0, 2].imshow(denoised, cmap="gray")
axes1[0, 2].set_title("3. Noise Reduction")
##axes1[0, 2].axis("off")

axes1[1, 0].imshow(enhanced, cmap="gray")
axes1[1, 0].set_title("4. Peningkatan Kontras")
##axes1[1, 0].axis("off")

axes1[1, 1].imshow(edges_std, cmap="gray")
axes1[1, 1].set_title("5. Canny (100,200)")
##axes1[1, 1].axis("off")

# Kosongkan slot terakhir
axes1[1, 2].axis("off")

plt.tight_layout()
plt.show()

# --- Threshold Canny ---
thresholds = [(30, 200), (150, 350), (400, 600)]
results = [cv2.Canny(enhanced, t1, t2) for t1, t2 in thresholds]

fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4))

for ax, res, (t1, t2) in zip(axes2, results, thresholds):
    ax.imshow(res, cmap="gray")
    ax.set_title(f"Canny ({t1},{t2})")
    ##ax.axis("off")

plt.tight_layout()
plt.show()
