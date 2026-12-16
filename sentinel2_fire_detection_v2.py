#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sentinel-2 multispektral uydu görüntülerinden yangın ve yanık alan tespiti.
"""

import sys
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
from matplotlib.colors import ListedColormap, BoundaryNorm
import warnings

try:
    # pyrefly: ignore [missing-import]
    from scipy import ndimage
    # pyrefly: ignore [missing-import]
    from scipy.ndimage import uniform_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[INFO] scipy bulunamadi. Adaptif esikler ve kucuk bolge temizleme devre disi.")


# =============================================================================
# BANT INDEKS TANIMLARI
# =============================================================================

BAND_INDICES = {
    'B01': 0,   # Coastal aerosol (60m)
    'B02': 1,   # Blue (10m)
    'B03': 2,   # Green (10m)
    'B04': 3,   # Red (10m)
    'B05': 4,   # Vegetation Red Edge 1 (20m)
    'B06': 5,   # Vegetation Red Edge 2 (20m)
    'B07': 6,   # Vegetation Red Edge 3 (20m)
    'B08': 7,   # NIR (10m)
    'B8A': 8,   # Narrow NIR (20m)
    'B09': 9,   # Water Vapour (60m)
    'B11': 10,  # SWIR1 (20m) ~1610nm
    'B12': 11,  # SWIR2 (20m) ~2190nm
}

# =============================================================================
# ESIK PARAMETRELERI
# =============================================================================

THRESHOLDS = {
    # === Aktif Yangin Tespiti (Active Fire Detection) ===
    'swir2_min': 0.15,           # SWIR2 bandi icin minimum yansima degeri. Ates kaynaklari bu bantta parlak gorunur.
    'swir2_nir_ratio_min': 1.5,  # SWIR2/NIR orani. Ates olan bolgelerde SWIR yansimasi NIR'a gore cok daha yuksektir.
    'nhi_min': 0.1,              # Normalize edilmis Isi Indeksi (NHI) minimum degeri. Sicak alanlari belirler.
    'swir_diff_min': 0.03,       # SWIR2 ve SWIR1 arasindaki fark. Yangin alanlarinin diger sicak yuzeylerden ayrilmasini saglar.

    # === Adaptif Esik (Contextual Threshold) ===
    'context_window': 21,        # Baglamsal anomali tespiti icin kullanilan komsu piksel penceresi boyutu (21x21).
    'context_k_factor': 3.0,     # Ortalama uzerine eklenecek standart sapma carpani. Arkaplana gore anormal derecede parlak olanlari secer.

    # === Yanik Alan Tespiti (Burned Area Detection) ===
    'nbr_burned_max': 0.0,       # Normalize Edilmis Yanik Orani (NBR) maksimum degeri. Yanik alanlarda dusuk deger gosterir.
    'ndvi_burned_max': 0.2,      # NDVI (Bitki ortusu) maksimum degeri. Yanik alanlarda bitki ortusu yok oldugu icin deger dusuktur.

    # === Dahili Maskeler (False Positive Filtering) ===
    'mndwi_water_min': 0.3,      # Su yuzeylerini tespit edip maskelemek icin MNDWI minimum degeri. Su yansimalarini eler.
    'bsi_bare_soil_min': 0.1,    # Ciplak topraklari tespit edip maskelemek icin BSI minimum degeri.
    'cloud_brightness_min': 0.35, # Bulutlari tespit etmek icin minimum parlaklik degeri (Gorunur bolge ortalamasi).
    'cloud_ndvi_max': 0.1,       # Bulut tespiti icin kullanilan NDVI ust siniri (Bulutlarin bitki ortusu degeri dusuktur).
    'cirrus_threshold': 0.25,    # Cirrus bulutlarini tespit etmek icin B09 bandindaki minimum yansima.
    'shadow_nir_max': 0.10,      # Bulut golgelerini ayirt etmek icin NIR bandi maksimum siniri (Golgeler karanliktir).
    'shadow_swir_max': 0.06,     # Bulut golgelerini tespit etmek icin SWIR1 bandi maksimum siniri.

    # === Mekansal Doku (Spatial Texture) ===
    'texture_window': 5,         # Yerel varyans hesabi icin pencere boyutu. Yangin bolgelerinde doku degiskenligi fazladir.
    'fire_min_variance': 0.001,  # Piksel varyansi alt siniri. Homojen aydinlik yuzeyleri (or. fabrika catilari) yangindan ayirir.

    # === Karar (Decision Criteria) ===
    'min_fire_pixels': 5,        # Sistemin "Yangin Var" karari vermesi icin gereken toplam minimum yangin pikseli sayisi.
    'min_fire_cluster_size': 3,  # Yanlis pozitifleri engellemek icin yan yana olmasi gereken minimum yangin pikseli kumesi boyutu.

    # === dNBR Siniflari (Burn Severity) ===
    'dnbr_low': 0.1,             # Dusuk siddetli yanik baslangic esigi.
    'dnbr_mid_low': 0.27,        # Orta-dusuk siddetli yanik baslangic esigi.
    'dnbr_mid_high': 0.44,       # Orta-yuksek siddetli yanik baslangic esigi.
    'dnbr_high': 0.66,           # Yuksek siddetli yanik baslangic esigi.
}


# =============================================================================
# VERI YUKLEME
# =============================================================================

def load_and_preprocess(npz_path: str) -> np.ndarray:
    """NPZ dosyasından Sentinel-2 verisini yükler ve ön işler."""
    npz_file = np.load(npz_path)
    keys = list(npz_file.keys())
    if len(keys) == 0:
        raise ValueError("NPZ dosyasi bos!")

    data = npz_file[keys[0]]
    print(f"[INFO] Yuklenen veri sekli: {data.shape}, dtype: {data.dtype}")

    if data.ndim == 3:
        if data.shape[0] == 12:
            data = np.transpose(data, (1, 2, 0))
            print(f"[INFO] Veri (12,H,W) -> (H,W,12) donusturuldu: {data.shape}")
        elif data.shape[2] != 12:
            raise ValueError(f"Beklenmeyen bant sayisi! Shape: {data.shape}")
    else:
        raise ValueError(f"3D veri bekleniyor, alinan: {data.ndim}D")

    data = data.astype(np.float32)
    max_val = np.nanmax(data)
    if max_val > 100:
        data = data / 10000.0
        print(f"[INFO] 0-10000 -> 0-1 normalize edildi (max: {max_val})")
    elif max_val > 1.5:
        data = data / max_val
        print(f"[INFO] 0-{max_val:.1f} -> 0-1 normalize edildi")
    else:
        print(f"[INFO] Zaten 0-1 araliginda (max: {max_val:.4f})")

    return np.clip(data, 0, 1)


def get_band(data: np.ndarray, band_name: str) -> np.ndarray:
    return data[:, :, BAND_INDICES[band_name]]


# =============================================================================
# SPEKTRAL INDEKS HESAPLAMALARI
# =============================================================================

def safe_divide(a, b, eps=1e-10):
    return np.divide(a, b + eps)


def compute_ndvi(data):
    """NDVI = (NIR - Red) / (NIR + Red)"""
    nir = get_band(data, 'B08')
    red = get_band(data, 'B04')
    return safe_divide(nir - red, nir + red)


def compute_savi(data, L=0.5):
    """SAVI indeksini hesaplar."""
    nir = get_band(data, 'B08')
    red = get_band(data, 'B04')
    return safe_divide(nir - red, nir + red + L) * (1 + L)


def compute_nbr(data):
    """NBR indeksini hesaplar."""
    nir = get_band(data, 'B08')
    swir2 = get_band(data, 'B12')
    return safe_divide(nir - swir2, nir + swir2)


def compute_nhi(data):
    """NHI indeksini hesaplar."""
    nir = get_band(data, 'B08')
    swir2 = get_band(data, 'B12')
    return safe_divide(swir2 - nir, swir2 + nir)


def compute_mndwi(data):
    """MNDWI indeksini hesaplar."""
    green = get_band(data, 'B03')
    swir1 = get_band(data, 'B11')
    return safe_divide(green - swir1, green + swir1)


def compute_bsi(data):
    """BSI indeksini hesaplar."""
    swir1 = get_band(data, 'B11')
    red = get_band(data, 'B04')
    nir = get_band(data, 'B08')
    blue = get_band(data, 'B02')
    num = swir1 + red - nir - blue
    den = swir1 + red + nir + blue
    return safe_divide(num, den)


def compute_rendvi(data):
    """Red Edge NDVI indeksini hesaplar."""
    b07 = get_band(data, 'B07')
    b05 = get_band(data, 'B05')
    return safe_divide(b07 - b05, b07 + b05)


def compute_cri(data):
    """CRI indeksini hesaplar."""
    b05 = get_band(data, 'B05')
    b07 = get_band(data, 'B07')
    return safe_divide(1.0, b05) - safe_divide(1.0, b07)


# =============================================================================
# DAHILI MASKELER (yanlis pozitif filtreleme icin, raporda gosterilmez)
# =============================================================================

def _create_water_mask(data):
    mndwi = compute_mndwi(data)
    nir = get_band(data, 'B08')
    swir1 = get_band(data, 'B11')
    blue, green, red = get_band(data, 'B02'), get_band(data, 'B03'), get_band(data, 'B04')
    visible_mean = (blue + green + red) / 3.0
    return (mndwi > THRESHOLDS['mndwi_water_min']) & (nir < 0.15) & (swir1 < 0.10) & (visible_mean < 0.30)


def _create_bare_soil_mask(data):
    return compute_bsi(data) > THRESHOLDS['bsi_bare_soil_min']


def _create_cloud_mask(data):
    blue, green, red = get_band(data, 'B02'), get_band(data, 'B03'), get_band(data, 'B04')
    b09 = get_band(data, 'B09')
    visible_mean = (blue + green + red) / 3.0
    ndvi = compute_ndvi(data)
    thick_cloud = (visible_mean > THRESHOLDS['cloud_brightness_min']) & (ndvi < THRESHOLDS['cloud_ndvi_max'])
    cirrus = b09 > THRESHOLDS['cirrus_threshold']
    return thick_cloud | cirrus


def _create_shadow_mask(data):
    nir = get_band(data, 'B08')
    swir1 = get_band(data, 'B11')
    blue, green, red = get_band(data, 'B02'), get_band(data, 'B03'), get_band(data, 'B04')
    visible_mean = (blue + green + red) / 3.0
    return (nir < THRESHOLDS['shadow_nir_max']) & (swir1 < THRESHOLDS['shadow_swir_max']) & (visible_mean < 0.10)


# =============================================================================
# MEKANSAL DOKU ANALIZI
# =============================================================================

def compute_local_variance(band, window_size=5):
    """Yerel varyans hesaplar."""
    if not HAS_SCIPY:
        return np.ones_like(band) * 0.01
    mean = uniform_filter(band.astype(np.float64), size=window_size)
    mean_sq = uniform_filter((band.astype(np.float64))**2, size=window_size)
    return np.clip(mean_sq - mean**2, 0, None)


# Kontekstüel anomali tespiti

def compute_contextual_anomaly(band, window_size=21, k=3.0):
    """Kontekstüel anomali tespiti yapar."""
    if not HAS_SCIPY:
        mean_val = np.mean(band)
        std_val = np.std(band)
        return band > (mean_val + k * std_val)

    local_mean = uniform_filter(band.astype(np.float64), size=window_size)
    local_sq_mean = uniform_filter((band.astype(np.float64))**2, size=window_size)
    local_std = np.sqrt(np.clip(local_sq_mean - local_mean**2, 0, None))
    local_std = np.maximum(local_std, 0.005)
    return band > (local_mean + k * local_std)


# Aktif yangın tespiti

def detect_active_fire(data):
    """Aktif yangın tespiti yapar."""
    swir2 = get_band(data, 'B12')
    swir1 = get_band(data, 'B11')
    nir = get_band(data, 'B08')

    # Kriter kontrolü
    crit1 = swir2 > THRESHOLDS['swir2_min']
    crit2 = safe_divide(swir2, nir) > THRESHOLDS['swir2_nir_ratio_min']
    nhi = compute_nhi(data)
    crit3 = nhi > THRESHOLDS['nhi_min']
    crit4 = (swir2 - swir1) > THRESHOLDS['swir_diff_min']

    fire_candidates = crit1 & crit2 & crit3 & crit4

    # Kontekstüel anomali
    ctx_anomaly = compute_contextual_anomaly(
        swir2, window_size=THRESHOLDS['context_window'], k=THRESHOLDS['context_k_factor']
    )

    # Mekansal doku filtresi
    swir2_variance = compute_local_variance(swir2, THRESHOLDS['texture_window'])
    texture_ok = swir2_variance > THRESHOLDS['fire_min_variance']

    fire_candidates = fire_candidates & ctx_anomaly & texture_ok

    # Maskeleme
    exclusion = _create_water_mask(data) | _create_bare_soil_mask(data) | \
                _create_cloud_mask(data) | _create_shadow_mask(data)
    fire_mask = fire_candidates & ~exclusion

    # Bölge temizleme
    if HAS_SCIPY and THRESHOLDS['min_fire_cluster_size'] > 1:
        fire_mask = _remove_small_regions(fire_mask, THRESHOLDS['min_fire_cluster_size'])

    return fire_mask


def detect_burned_area(data, fire_mask):
    """Yanık alan tespiti yapar."""
    nbr = compute_nbr(data)
    ndvi = compute_ndvi(data)
    rendvi = compute_rendvi(data)
    swir2 = get_band(data, 'B12')
    swir1 = get_band(data, 'B11')

    low_nbr = nbr < -0.1
    low_ndvi = ndvi < THRESHOLDS['ndvi_burned_max']
    swir_heat = (swir2 > 0.08) | (swir1 > 0.12)
    nhi = compute_nhi(data)
    positive_nhi = nhi > 0.0
    low_rendvi = rendvi < 0.2

    burned_candidates = low_nbr & low_ndvi & swir_heat & positive_nhi & low_rendvi

    exclusion = fire_mask | _create_water_mask(data) | _create_cloud_mask(data) | \
                _create_shadow_mask(data) | _create_bare_soil_mask(data)
    return burned_candidates & ~exclusion


def _remove_small_regions(mask, min_size):
    if not HAS_SCIPY:
        return mask
    labeled, num_features = ndimage.label(mask)
    sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
    clean = mask.copy()
    for lid, sz in enumerate(sizes, start=1):
        if sz < min_size:
            clean[labeled == lid] = False
    return clean


# dNBR analizi

def compute_dnbr(data_pre, data_post):
    """dNBR değerini hesaplar."""
    return compute_nbr(data_pre) - compute_nbr(data_post)


def classify_burn_severity(dnbr):
    """dNBR değerine göre yanık şiddetini sınıflandırır."""
    severity = np.zeros_like(dnbr, dtype=np.int32)
    severity[dnbr >= THRESHOLDS['dnbr_low']] = 1
    severity[dnbr >= THRESHOLDS['dnbr_mid_low']] = 2
    severity[dnbr >= THRESHOLDS['dnbr_mid_high']] = 3
    severity[dnbr >= THRESHOLDS['dnbr_high']] = 4
    return severity


# =============================================================================
# GORSELLESTIRME
# =============================================================================

def create_rgb_image(data, percentile_clip=(2, 98)):
    red, green, blue = get_band(data, 'B04'), get_band(data, 'B03'), get_band(data, 'B02')
    rgb = np.stack([red, green, blue], axis=-1)
    for i in range(3):
        p_low, p_high = np.percentile(rgb[:, :, i], percentile_clip)
        rgb[:, :, i] = np.clip(rgb[:, :, i], p_low, p_high)
        rgb[:, :, i] = (rgb[:, :, i] - p_low) / (p_high - p_low + 1e-10)
    return np.clip(rgb, 0, 1)


def create_swir_composite(data, percentile_clip=(2, 98)):
    swir2, swir1, red = get_band(data, 'B12'), get_band(data, 'B11'), get_band(data, 'B04')
    comp = np.stack([swir2, swir1, red], axis=-1)
    for i in range(3):
        p_low, p_high = np.percentile(comp[:, :, i], percentile_clip)
        comp[:, :, i] = np.clip(comp[:, :, i], p_low, p_high)
        comp[:, :, i] = (comp[:, :, i] - p_low) / (p_high - p_low + 1e-10)
    return np.clip(comp, 0, 1)


def visualize_all(data, fire_mask, burned_mask, npz_path):
    """Sonuçları görselleştirir."""
    ndvi = compute_ndvi(data)
    nbr = compute_nbr(data)

    rgb = create_rgb_image(data)
    swir_comp = create_swir_composite(data)

    fire_count = np.sum(fire_mask)
    has_fire = fire_count >= THRESHOLDS['min_fire_pixels']

    overlay = rgb.copy()
    overlay[fire_mask] = [1.0, 0.0, 0.0]
    overlay[burned_mask] = [1.0, 0.5, 0.0]
    overlay = np.clip(overlay, 0, 1)

    decision = "YANGIN VAR!" if has_fire else "YANGIN YOK"
    bg_color = 'lightcoral' if has_fire else 'lightgreen'
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f'Sentinel-2 Yangin Tespiti V2 | {decision}', fontsize=16, fontweight='bold')
    fig.patch.set_facecolor(bg_color)

    # Ust satir: 3 panel
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(rgb)
    ax1.set_title('1. Orijinal RGB')
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(swir_comp)
    ax2.set_title('2. SWIR Kompozit\n(Yangin = Parlak)')
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.imshow(overlay)
    ax3.set_title('3. Overlay\n[Kirmizi]=Yangin [Turuncu]=Yanik')
    ax3.axis('off')

    # Alt satir: 2 panel + sonuc
    ax4 = fig.add_subplot(2, 3, 4)
    im_ndvi = ax4.imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
    ax4.set_title('4. NDVI (Bitki Sagligi)\nYesil=Saglikli, Kirmizi=Dusuk')
    ax4.axis('off')
    plt.colorbar(im_ndvi, ax=ax4, fraction=0.046, pad=0.04)

    ax5 = fig.add_subplot(2, 3, 5)
    im_nbr = ax5.imshow(nbr, cmap='RdYlGn', vmin=-0.5, vmax=0.8)
    ax5.set_title('5. NBR (Yangin Imzasi)\nYesil=Saglikli, Kirmizi=Yanik')
    ax5.axis('off')
    plt.colorbar(im_nbr, ax=ax5, fraction=0.046, pad=0.04)

    # Sonuc paneli
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    ax6.text(0.5, 0.5, decision, transform=ax6.transAxes,
             fontsize=24, fontweight='bold',
             verticalalignment='center', horizontalalignment='center',
             color='red' if has_fire else 'green',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig('fire_detection_v2_result.png', dpi=150, bbox_inches='tight')
    plt.show()

    return has_fire


# =============================================================================
# ANA FONKSIYON
# =============================================================================

def analyze_fire(npz_path: str, show_plots: bool = True,
                 pre_npz_path: str = None) -> dict:
    """Yangın tespiti analizi yapar."""
    print("=" * 60)
    print("Sentinel-2 Yangin Tespiti V2")
    print("=" * 60)
    print(f"Dosya: {npz_path}")
    print()

    data = load_and_preprocess(npz_path)

    fire_mask = detect_active_fire(data)
    fire_count = np.sum(fire_mask)
    print(f"[INFO] Aktif yangin pikseli: {fire_count}")

    burned_mask = detect_burned_area(data, fire_mask)
    burned_count = np.sum(burned_mask)
    print(f"[INFO] Yanik alan pikseli: {burned_count}")

    has_fire = fire_count >= THRESHOLDS['min_fire_pixels']

    print("\n" + "=" * 60)
    if has_fire:
        print("YANGIN VAR!")
    else:
        print("YANGIN YOK")
    print("=" * 60)

    # Gorsellestirme
    if show_plots:
        visualize_all(data, fire_mask, burned_mask, npz_path)

    return {
        'has_fire': has_fire,
        'fire_pixel_count': int(fire_count),
        'burned_pixel_count': int(burned_count),
    }


# =============================================================================
# KOMUT SATIRI
# =============================================================================

DOSYA_YOLU = r"Multi/no_fire/scene_4_patch_14_19.npz"
PRE_DOSYA_YOLU = None

if __name__ == "__main__":
    warnings.filterwarnings('ignore')

    if DOSYA_YOLU is not None and DOSYA_YOLU != "":
        npz_path = DOSYA_YOLU
        pre_path = PRE_DOSYA_YOLU
        print(f"[INFO] Dosya: {npz_path}")
    elif len(sys.argv) >= 2:
        npz_path = sys.argv[1]
        pre_path = sys.argv[2] if len(sys.argv) >= 3 else None
    else:
        print("Kullanim:")
        print("  python sentinel2_fire_detection_v2.py <npz_yolu>")
        print("  python sentinel2_fire_detection_v2.py <post.npz> <pre.npz>  (dNBR)")
        sys.exit(1)

    try:
        results = analyze_fire(npz_path, show_plots=True, pre_npz_path=pre_path)
    except FileNotFoundError:
        print(f"[HATA] Dosya bulunamadi: {npz_path}")
        sys.exit(1)
    except Exception as e:
        print(f"[HATA] Islem basarisiz: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
