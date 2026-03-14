"""
NLOS (Non-Line-of-Sight) Ortamı için 8 Kanallı Ses Sinyali
Matched Filter ile Geri Dönüş Sinyal Zamanlama Tahmini

Algoritma:
  1. Referans sinyal (iletilen sinyal) ile alınan sinyaller arasında
     çapraz korelasyon (matched filter) uygulanır.
  2. Korelasyon çıkışının mutlak değerinin karesi (|xcorr|^2) alınır.
  3. Eşik üzerindeki pikler tespit edilir → ToA (Time of Arrival).
  4. NLOS gecikmesi ve mesafe her kanal için ayrı raporlanır.
"""

import numpy as np
from scipy.signal import correlate, chirp, find_peaks
from scipy.io import wavfile
import warnings


# ---------------------------------------------------------------------------
# Matched Filter
# ---------------------------------------------------------------------------

class NLOSMatchedFilter:
    """8 kanallı ses sinyali için NLOS matched filter ve zamanlama tahmini."""

    def __init__(self, fs: float, ref_signal: np.ndarray, sound_speed: float = 343.0):
        """
        Parameters
        ----------
        fs : float
            Örnekleme frekansı (Hz).
        ref_signal : np.ndarray, shape (N,)
            İletilen referans sinyal (tek kanal).
        sound_speed : float
            Ses hızı (m/s), varsayılan 343 m/s (oda sıcaklığı).
        """
        self.fs = float(fs)
        self.sound_speed = float(sound_speed)

        ref = np.asarray(ref_signal, dtype=float).ravel()
        # Enerji normalizasyonu
        energy = np.dot(ref, ref)
        if energy == 0:
            raise ValueError("Referans sinyal sıfır enerjili olamaz.")
        self.ref_signal = ref / np.sqrt(energy)
        self.ref_len = len(self.ref_signal)

    # ------------------------------------------------------------------
    # Tek kanal işleme
    # ------------------------------------------------------------------

    def apply_channel(self, received: np.ndarray) -> dict:
        """
        Tek bir kanala matched filter uygular.

        Parameters
        ----------
        received : np.ndarray, shape (M,)
            Alınan ham sinyal.

        Returns
        -------
        dict with keys:
            mf_output   : np.ndarray  – |xcorr|^2 (matched filter çıkışı)
            time_axis   : np.ndarray  – Gecikme zaman ekseni (saniye)
            peak_idx    : list[int]   – Pik indeksleri
            peak_times  : list[float] – Pik gecikmeler (saniye)
            peak_dists  : list[float] – Mesafe tahminleri (metre, tek yol)
            snr_db      : float       – Birincil pikin SNR'ı (dB)
        """
        rx = np.asarray(received, dtype=float).ravel()

        # Çapraz korelasyon (full mode): uzunluk = M + N - 1
        xcorr = correlate(rx, self.ref_signal, mode="full", method="fft")
        mf_out = np.abs(xcorr) ** 2

        # Gecikme ekseni: negatif taraf (ref önce gelir) / pozitif taraf (gecikme)
        n_lags = len(mf_out)
        lags = np.arange(n_lags) - (self.ref_len - 1)   # örnek cinsinden gecikme
        time_axis = lags / self.fs                        # saniye cinsinden

        # Sadece pozitif gecikmelere bak (sebep: NLOS geri dönüş ≥ 0)
        pos_mask = lags >= 0
        mf_pos = mf_out.copy()
        mf_pos[~pos_mask] = 0.0

        # Gürültü tahmini: sol %10'luk pencereden medyan
        noise_region = mf_pos[pos_mask][:max(1, int(0.1 * pos_mask.sum()))]
        noise_floor = np.median(noise_region) if len(noise_region) > 0 else 1e-12
        noise_floor = max(noise_floor, 1e-12)

        # Eşik: gürültü tabanının 10 dB üzeri
        threshold = noise_floor * 10 ** (10 / 10)
        min_distance = max(1, int(0.001 * self.fs))  # en az 1 ms aralık

        peak_indices, props = find_peaks(
            mf_pos,
            height=threshold,
            distance=min_distance,
        )

        # Pikleri güce göre azalan sıraya diz (en güçlü önce)
        if len(peak_indices) > 0:
            peak_powers = mf_pos[peak_indices]
            sort_order = np.argsort(peak_powers)[::-1]
            peak_indices = peak_indices[sort_order]

        peak_times = time_axis[peak_indices].tolist()
        peak_dists = [t * self.sound_speed / 2.0 for t in peak_times]  # iki yol /2

        # SNR hesabı (en güçlü pik)
        if len(peak_indices) > 0:
            primary_power = mf_pos[peak_indices[0]]
            snr_db = 10 * np.log10(primary_power / noise_floor)
        else:
            snr_db = float("-inf")

        return {
            "mf_output": mf_pos,
            "time_axis": time_axis,
            "peak_idx": peak_indices.tolist(),
            "peak_times": peak_times,
            "peak_dists": peak_dists,
            "snr_db": snr_db,
        }

    # ------------------------------------------------------------------
    # 8 Kanal toplu işleme
    # ------------------------------------------------------------------

    def process_8ch(self, multichannel: np.ndarray) -> list[dict]:
        """
        8 kanallı sinyal matrisine matched filter uygular.

        Parameters
        ----------
        multichannel : np.ndarray, shape (M, 8) veya (8, M)
            8 kanallı alınan sinyal.

        Returns
        -------
        list[dict] – Her kanal için apply_channel() sonucu (8 eleman).
        """
        data = np.asarray(multichannel, dtype=float)

        # Kanal eksenini normalize et → (M, 8)
        if data.ndim == 1:
            raise ValueError("Tek boyutlu sinyal verildi; (M,8) veya (8,M) gerekli.")
        if data.shape[0] == 8 and data.shape[1] != 8:
            data = data.T          # (8, M) → (M, 8)
        if data.shape[1] != 8:
            raise ValueError(f"8 kanal bekleniyor; alınan şekil: {data.shape}")

        results = []
        for ch in range(8):
            ch_result = self.apply_channel(data[:, ch])
            ch_result["channel"] = ch + 1
            results.append(ch_result)
        return results

    # ------------------------------------------------------------------
    # Özet rapor
    # ------------------------------------------------------------------

    @staticmethod
    def summary(results: list[dict], label: str = "") -> str:
        """Kanal sonuçlarını okunabilir metin olarak döndürür."""
        lines = []
        if label:
            lines.append(f"=== {label} ===")
        lines.append(f"{'Kanal':<8} {'En Güçlü Pik (ms)':<25} {'Mesafe (m)':<16} {'SNR (dB)':<10} {'Pik Sayısı'}")
        lines.append("-" * 72)
        for r in results:
            ch = r["channel"]
            if r["peak_times"]:
                t_ms = r["peak_times"][0] * 1000
                dist = r["peak_dists"][0]
                n_pk = len(r["peak_times"])
            else:
                t_ms = float("nan")
                dist = float("nan")
                n_pk = 0
            lines.append(
                f"{ch:<8} {t_ms:<25.4f} {dist:<16.4f} {r['snr_db']:<10.2f} {n_pk}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Referans Sinyal Fabrikaları
# ---------------------------------------------------------------------------

def make_chirp(fs: float, duration: float, f0: float, f1: float) -> np.ndarray:
    """Doğrusal frekans süpürmeli (chirp) referans sinyal üretir."""
    t = np.arange(int(fs * duration)) / fs
    return chirp(t, f0=f0, f1=f1, t1=duration, method="linear").astype(float)


def make_pulse(fs: float, duration: float, frequency: float) -> np.ndarray:
    """Kısa sinüsoidal burst referans sinyal üretir."""
    t = np.arange(int(fs * duration)) / fs
    window = np.hanning(len(t))
    return (np.sin(2 * np.pi * frequency * t) * window).astype(float)


# ---------------------------------------------------------------------------
# WAV dosyasından yükleme yardımcısı
# ---------------------------------------------------------------------------

def load_wav_8ch(filepath: str) -> tuple[float, np.ndarray]:
    """
    8 kanallı WAV dosyasını yükler.

    Returns
    -------
    (fs, data) : (float, np.ndarray shape (M, 8))
    """
    fs, data = wavfile.read(filepath)
    data = data.astype(float)
    if data.ndim == 1:
        warnings.warn("Tek kanallı WAV; 8 kanala çoğaltılıyor.")
        data = np.tile(data[:, None], (1, 8))
    if data.shape[1] != 8:
        raise ValueError(f"8 kanallı WAV bekleniyor; bulunan kanal sayısı: {data.shape[1]}")
    # 16/32-bit normalizasyon
    if data.dtype == np.int16:
        data /= 32768.0
    elif data.dtype == np.int32:
        data /= 2147483648.0
    return float(fs), data
