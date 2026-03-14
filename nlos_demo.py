"""
NLOS Matched Filter – Demo / Test Betiği

Sentetik 8 kanallı NLOS ortamı simüle eder:
  - Doğrudan yol (LOS) yok (engel var)
  - Her kanal farklı yansıma gecikmesi ve zayıflama içerir
  - Kanal başına bağımsız Gauss gürültüsü eklenir

Kullanım:
    python nlos_demo.py
    python nlos_demo.py --wav my_8ch_recording.wav  # gerçek veri ile
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from nlos_matched_filter import (
    NLOSMatchedFilter,
    make_chirp,
    load_wav_8ch,
)

# ---------------------------------------------------------------------------
# Sentetik NLOS sinyal üretici
# ---------------------------------------------------------------------------

def synthesize_nlos_8ch(
    fs: float,
    ref_signal: np.ndarray,
    nlos_delays_m: list[float],
    attenuations: list[float],
    snr_db: float = 15.0,
    total_duration_s: float = 0.1,
) -> np.ndarray:
    """
    8 kanallı sentetik NLOS sinyali üretir.

    Parameters
    ----------
    fs              : Örnekleme frekansı (Hz)
    ref_signal      : Referans / iletilen sinyal
    nlos_delays_m   : Her kanal için NLOS gidip-gelme mesafesi (metre)
                      Ör: [4.0, 5.5, 3.2, ...]  → tek yol; çarpı 2/ses_hızı = gecikme
    attenuations    : Her kanal için genlik çarpanı (0–1)
    snr_db          : SNR (dB)
    total_duration_s: Toplam kayıt süresi (s)

    Returns
    -------
    data : np.ndarray, shape (M, 8)
    """
    sound_speed = 343.0
    n_total = int(fs * total_duration_s)
    n_ref = len(ref_signal)
    data = np.zeros((n_total, 8))

    signal_power = np.mean(ref_signal ** 2)
    noise_sigma = np.sqrt(signal_power / (10 ** (snr_db / 10)))

    for ch in range(8):
        # İki yol gecikme (gidip-gelme)
        delay_s = 2.0 * nlos_delays_m[ch] / sound_speed
        delay_samples = int(np.round(delay_s * fs))
        attn = attenuations[ch]

        # Yansıyan sinyal yerleştir
        start = delay_samples
        end = start + n_ref
        if end <= n_total:
            data[start:end, ch] += attn * ref_signal
        else:
            data[start:n_total, ch] += attn * ref_signal[: n_total - start]

        # Gauss gürültüsü ekle
        data[:, ch] += noise_sigma * np.random.randn(n_total)

    return data


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="NLOS Matched Filter Demo")
    parser.add_argument("--wav", type=str, default=None, help="8 kanallı WAV dosyası yolu")
    parser.add_argument("--fs", type=float, default=44100, help="Örnekleme frekansı (WAV yoksa)")
    parser.add_argument("--snr", type=float, default=15.0, help="Sentetik SNR (dB)")
    parser.add_argument("--no-plot", action="store_true", help="Grafik çizme")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Referans sinyal (chirp: 1 kHz → 10 kHz, 5 ms)
    # ------------------------------------------------------------------
    fs = args.fs
    ref = make_chirp(fs=fs, duration=0.005, f0=1000, f1=10000)

    # ------------------------------------------------------------------
    # 2. Sinyal kaynağı: WAV veya sentetik
    # ------------------------------------------------------------------
    if args.wav:
        print(f"WAV dosyası yükleniyor: {args.wav}")
        fs, multichannel = load_wav_8ch(args.wav)
        print(f"  → {multichannel.shape[0]} örnek, {fs} Hz")
    else:
        print("Sentetik NLOS ortamı oluşturuluyor…")
        # 8 kanal için gerçekçi NLOS mesafeleri (metre) – tek yol
        nlos_delays_m = [2.5, 3.8, 4.1, 5.0, 3.0, 6.2, 4.7, 2.9]
        attenuations  = [0.8, 0.6, 0.5, 0.4, 0.7, 0.3, 0.45, 0.65]
        multichannel = synthesize_nlos_8ch(
            fs=fs,
            ref_signal=ref,
            nlos_delays_m=nlos_delays_m,
            attenuations=attenuations,
            snr_db=args.snr,
            total_duration_s=0.15,
        )
        print(f"  → {multichannel.shape[0]} örnek @ {fs} Hz, 8 kanal")
        print(f"  → Gerçek NLOS mesafeleri: {nlos_delays_m} m")

    # ------------------------------------------------------------------
    # 3. Matched Filter
    # ------------------------------------------------------------------
    mf = NLOSMatchedFilter(fs=fs, ref_signal=ref)
    results = mf.process_8ch(multichannel)

    # ------------------------------------------------------------------
    # 4. Özet tablo
    # ------------------------------------------------------------------
    print("\n" + mf.summary(results, label="NLOS Matched Filter Sonuçları"))

    # ------------------------------------------------------------------
    # 5. Grafik
    # ------------------------------------------------------------------
    if not args.no_plot:
        fig, axes = plt.subplots(4, 2, figsize=(14, 12))
        fig.suptitle("NLOS Matched Filter – 8 Kanal Korelasyon Çıkışı", fontsize=14)

        for i, (r, ax) in enumerate(zip(results, axes.ravel())):
            t_ms = r["time_axis"] * 1000          # ms
            mf_db = 10 * np.log10(r["mf_output"] + 1e-30)

            # Sadece 0–80 ms görüntüle
            mask = (t_ms >= 0) & (t_ms <= 80)
            ax.plot(t_ms[mask], mf_db[mask], color="steelblue", linewidth=0.8)

            # Pikleri işaretle
            for pt, pd in zip(r["peak_times"], r["peak_dists"]):
                pt_ms = pt * 1000
                idx = np.argmin(np.abs(r["time_axis"] - pt))
                val_db = 10 * np.log10(r["mf_output"][idx] + 1e-30)
                ax.axvline(pt_ms, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
                ax.annotate(
                    f"{pd:.2f} m",
                    xy=(pt_ms, val_db),
                    xytext=(pt_ms + 1, val_db - 5),
                    fontsize=7,
                    color="darkred",
                    arrowprops=dict(arrowstyle="->", color="darkred", lw=0.6),
                )

            ax.set_title(f"Kanal {i + 1}  |  SNR: {r['snr_db']:.1f} dB", fontsize=9)
            ax.set_xlabel("Gecikme (ms)", fontsize=8)
            ax.set_ylabel("|xcorr|² (dB)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("nlos_mf_results.png", dpi=150)
        print("\nGrafik kaydedildi: nlos_mf_results.png")
        plt.show()


if __name__ == "__main__":
    np.random.seed(42)
    main()
