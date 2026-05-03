import numpy as np
from numpy import fft
from PIL import Image
import matplotlib.pyplot as plt

# 1) Load the chosen image
img = Image.open("roof.jpg")

# 2) Convert to true grayscale ("L" = 8-bit grayscale)
img_gray = img.convert("L")

# 3) Convert to numpy and normalise intensities to [0,1]
f_true = np.array(img_gray, dtype=np.float32) / 255.0  # shape (N, M) = (256, 256)
np.save("f_true_256.npy", f_true)
# print(f_true.shape, f_true.min(), f_true.max())

out_png = (np.clip(f_true, 0, 1) * 255).astype(np.uint8)
Image.fromarray(out_png, mode="L").save("f_true_256.png")

def create_frequency_mesh (N = 256, M = 256, sigma_blur = 30):
    # Create 1D ranges centered at 0:
    x_range = np.arange(-N//2,N//2)
    y_range = np.arange(-M//2,M//2)

    # Create 2D Meshgrid of all coordinates:
    omegaX, omegaY = np.meshgrid(x_range, y_range, indexing="ij")

    # Compute Frequency Magnitude (Radius) squared:
    omega2 = omegaX**2 + omegaY**2
    # Constructing the Gaussian blur Kernel in frequency domain:
    # Frequencies are expressed in normalized FFT index units; the blur parameter 
    # σ therefore controls spectral decay rather than physical pixel width.
    k_hat_centered = np.exp(-omega2 / (2 * sigma_blur**2))

    # Shift for FFT compatibility (moves the center frequency to be in (0,0):
    k_hat = np.fft.ifftshift(k_hat_centered) 

    return k_hat, omega2

if __name__ == "__main__":
    k_gaussian, _ = create_frequency_mesh()

    plt.figure()
    plt.imshow(np.abs(np.fft.fftshift(k_gaussian)), cmap="gray")
    plt.colorbar()
    plt.title(r"|$\hat K$| (centered display)")
    plt.axis("off")
    plt.show()

