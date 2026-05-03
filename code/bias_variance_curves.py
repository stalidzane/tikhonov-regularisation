import numpy as np
import matplotlib.pyplot as plt
from normalising import create_frequency_mesh
from forward_problem import add_blur_noise

def bias_variance_curves_H1(f_true, w, k_hat, omega2, mus):
    f_hat = np.fft.fft2(f_true)
    W_hat = np.fft.fft2(w)
    k_hat2 = np.abs(k_hat)**2
    p = np.fft.ifftshift(omega2)

    bias2 = np.zeros(len(mus))
    var2  = np.zeros(len(mus))

    for i, mu in enumerate(mus):
        # Calculate bias = (R_mu * A - I) * f_true in frequency domain
        Af_hat = k_hat * f_hat

        # R_mu * (A * f_true)
        Rmu_Af_hat = (np.conj(k_hat) / (k_hat2 + mu * p)) * Af_hat
        Rmu_Af = np.real(np.fft.ifft2(Rmu_Af_hat))

        bias_img = Rmu_Af - f_true
        bias2[i] = np.linalg.norm(bias_img.ravel())**2

        # Calculate variance = R_mu * w 
        Rmu_w_hat = (np.conj(k_hat) / (k_hat2 + mu * p)) * W_hat
        Rmu_w = np.real(np.fft.ifft2(Rmu_w_hat))

        var2[i] = np.linalg.norm(Rmu_w.ravel())**2

    total2 = bias2 + var2
    return bias2, var2, total2

if __name__ == "__main__":
    f_true = np.load("f_true_256.npy")
    k_hat, omega2 = create_frequency_mesh(N=256, M=256, sigma_blur=30)
    # g_clean, g, _ = add_blur_noise(f_true, k_hat, snr_db = 20)
    g_clean, g, _ = add_blur_noise(f_true, k_hat, snr_db = 40)

    mus = np.logspace(-10, 0, 100)

    w = g - g_clean

    bias2, var2, total2 = bias_variance_curves_H1(f_true, w, k_hat, omega2, mus)
    
    # 1. Find the index of the minimum total error
    min_idx = np.argmin(total2)
    best_mu = mus[min_idx]
    min_error = total2[min_idx]

    plt.figure(figsize=(8, 6))
    plt.loglog(mus, bias2, label=r"$\text{Bias}^2$", alpha=0.6)
    plt.loglog(mus, var2,  label=r"$\text{Variance}^2$", alpha=0.6)
    plt.loglog(mus, total2, label=r"$\text{Total Error}^2$", linestyle='--', color='black', linewidth=2)

    # 2. Mark the minimum point on the plot
    plt.scatter(best_mu, min_error, color='black', zorder=5, label=f'Optimal μ = {best_mu:.2e}')
    plt.axvline(best_mu, color='black', linestyle=':', alpha=0.5) # Vertical line for clarity

    plt.xlabel(r"Regularization parameter $\mu$")
    plt.ylabel("Error (squared norm)")
    plt.title(r"Bias-Variance Tradeoff ($H^1$ Penalty)")
    plt.legend()
    plt.grid(True, which="both", linestyle='-', alpha=0.2)
    plt.show()

    print(f"The optimal μ that minimizes total error is: {best_mu:.2e}")
