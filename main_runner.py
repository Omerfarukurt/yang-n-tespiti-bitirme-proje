"""
İHA Yangın Tespit Sistemi - Ana Çalıştırıcı (Runner)

Termal, RGB ve Sentinel-2 modellerini birleştiren ana çalıştırıcı.
"""

import os
import sys
import argparse
import json
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
# pyrefly: ignore [missing-import]
from PIL import Image


# Modül importları
from thermal_fire_detection import (
    ThermalFireDetector,
    FireStatus,
    Season,
    load_thermal_image,
    get_thermal_frames,
)

# RGB dedektör
try:
    from test_fire_model import RGBFireDetector
    HAS_RGB_MODEL = True
except ImportError:
    HAS_RGB_MODEL = False
    print("[UYARI] PyTorch bulunamadı - RGB model devre dışı.")

# Sentinel-2 Multispektral
try:
    from sentinel2_fire_detection_v2 import load_and_preprocess, detect_active_fire
    HAS_SENTINEL = True
except ImportError:
    HAS_SENTINEL = False
    print("[UYARI] Sentinel-2 dosyası bulunamadı, multispektral atlanacak.")


# Karar birleştirme
@dataclass
class FusedResult:
    """Birleştirilmiş yangın tespit sonucu."""
    timestamp: str
    final_status: str           # "YANGIN_YOK" | "SUPHELI" | "YANGIN_VAR"
    final_confidence: float     # 0.0 - 1.0
    thermal_status: str
    thermal_confidence: float
    thermal_max_temp: float
    rgb_status: str
    rgb_confidence: float
    frame_id: str


def fuse_decisions(thermal_result, rgb_result, frame_id=""):
    """Termal ve RGB modellerinin kararlarini birlestirir.
    Termal modelin kesinlik payi yuksek oldugu icin termale agirlik verilir.
    Senaryolar:
    - Eger termal 350 derecenin uzerinde kesin yangin diyorsa, nihai karar "YANGIN_VAR" olur.
    - Eger her iki model de yangin bulduysa skorlar agirliklandirilarak (Termal: %60, RGB: %40) birlestirilir.
    - Eger sadece biri yangin bulduysa guven skoru dusurulur veya "SUPHELI" durumu atanir.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Termal sonuç
    t_has_fire = thermal_result.status == FireStatus.YANGIN_VAR
    t_suspicious = thermal_result.status == FireStatus.SUPHELI
    t_conf = thermal_result.confidence

    # RGB sonuç
    r_has_fire = rgb_result['has_fire'] if rgb_result else False
    r_conf = rgb_result['confidence'] if rgb_result else 0.0

    # Kesin yangin durumu: Termal kamera asiri yuksek isi algiladi
    if t_has_fire and thermal_result.max_temperature >= 350:
        final_status = "YANGIN_VAR"
        final_confidence = max(t_conf, 0.9)

    # Her iki model de mutabik kaldiysa agirlikli guven skoru hesapla
    elif t_has_fire and r_has_fire:
        final_status = "YANGIN_VAR"
        final_confidence = 0.6 * t_conf + 0.4 * r_conf

    # Sadece termal model yangin gordu, RGB model dogrulayamadi
    elif t_has_fire:
        final_status = "YANGIN_VAR"
        final_confidence = t_conf * 0.8  # Dogrulama olmadigi icin guven skoru kirpilir

    # Sadece RGB model duman veya alev goruntusu gordu, Termal model isi bulamadi (Cok uzak veya yalanci durum)
    elif r_has_fire:
        combined = 0.4 * r_conf
        if combined > 0.5:
            final_status = "SUPHELI"
        else:
            final_status = "SUPHELI"
        final_confidence = combined

    # Termal kamera supheli isi gordu ama kesin yargiya varamadi
    elif t_suspicious:
        final_status = "SUPHELI"
        final_confidence = t_conf

    # Iki model de yangin riski algilamadi
    else:
        final_status = "YANGIN_YOK"
        final_confidence = 0.0

    return FusedResult(
        timestamp=timestamp,
        final_status=final_status,
        final_confidence=min(final_confidence, 1.0),
        thermal_status=thermal_result.status.value,
        thermal_confidence=t_conf,
        thermal_max_temp=thermal_result.max_temperature,
        rgb_status=rgb_result['label'] if rgb_result else "MODEL_YOK",
        rgb_confidence=r_conf,
        frame_id=frame_id,
    )


# Log sistemi
class FireLogger:
    """JSON log sistemi."""

    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.session_file = os.path.join(
            log_dir,
            f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        self.alarm_count = 0
        self.suspicious_count = 0
        self.total_frames = 0

    def log(self, fused_result: FusedResult):
        """Sonucu log dosyasına yazar."""
        self.total_frames += 1
        if fused_result.final_status == "YANGIN_VAR":
            self.alarm_count += 1
        elif fused_result.final_status == "SUPHELI":
            self.suspicious_count += 1

        with open(self.session_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(asdict(fused_result), ensure_ascii=False) + '\n')

    def summary(self):
        """Oturum özeti."""
        print(f"\n{'='*60}")
        print("OTURUM ÖZETİ")
        print(f"{'='*60}")
        print(f"Toplam Frame    : {self.total_frames}")
        print(f"Yangın Alarmı   : {self.alarm_count}")
        print(f"Şüpheli         : {self.suspicious_count}")
        print(f"Log Dosyası     : {self.session_file}")
        print(f"{'='*60}")


# Ana runner
def run_detection(
    thermal_dir: str = "geo_thermal_tiff_celsius",
    rgb_dir: str = "data/1_fire",
    sentinel_dir: str = "Multi/fire",
    model_path: str = "fire_detection_best.pth",
    season: Season = Season.SUMMER,
    max_frames: int = 50,
):
    print("=" * 70)
    print("İHA YANGIN TESPİT SİSTEMİ - TEST MODU")
    print("=" * 70)

    # Termal veriler
    thermal_detector = ThermalFireDetector(season=season, min_consecutive_frames=3)
    thermal_frames = get_thermal_frames(thermal_dir) if os.path.exists(thermal_dir) else []
    print(f"[OK] Termal   : {len(thermal_frames)} frame bulundu.")

    # RGB veriler
    rgb_detector = None
    rgb_images = []
    if HAS_RGB_MODEL and os.path.exists(model_path):
        rgb_detector = RGBFireDetector(model_path)
    
    if os.path.exists(rgb_dir):
        rgb_images = sorted([
            os.path.join(rgb_dir, f) for f in os.listdir(rgb_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
    print(f"[OK] RGB      : {len(rgb_images)} resim bulundu. (PyTorch: {HAS_RGB_MODEL})")

    # Sentinel-2 veriler
    sentinel_files = []
    if HAS_SENTINEL and os.path.exists(sentinel_dir):
        sentinel_files = sorted([
            os.path.join(sentinel_dir, f) for f in os.listdir(sentinel_dir)
            if f.lower().endswith('.npz')
        ])
    print(f"[OK] Sentinel : {len(sentinel_files)} uydu verisi bulundu.")

    print(f"\n{'-'*70}")
    print(f"{'Adım':>5} | {'Termal':>10} | {'RGB ':>10} | {'Sentinel':>10} | {'BİRLEŞTİRİLMİŞ':>15}")
    print(f"{'-'*70}")

    for i in range(max_frames):
        # Termal Sonuç
        t_icon = "---"
        t_temp = 0
        thermal_res = None
        if i < len(thermal_frames):
            t_data = load_thermal_image(thermal_frames[i])
            thermal_res = thermal_detector.process_frame(t_data, str(i))
            t_icon = {
                "YANGIN VAR": "YANGIN",
                "ŞÜPHELİ": "SUPHELI",
                "YANGIN YOK": "NORMAL"
            }.get(thermal_res.status.value, "NORMAL")
            t_temp = thermal_res.max_temperature

        # RGB Sonuç
        r_icon = "---"
        if rgb_detector and rgb_detector.is_ready() and i < len(rgb_images):
            r_res = rgb_detector.predict_single(rgb_images[i])
            r_icon = "YANGIN" if r_res['has_fire'] else "NORMAL"

        # Sentinel Sonuç
        s_icon = "---"
        if HAS_SENTINEL and i < len(sentinel_files):
            # Sentinel çıktılarını gizle
            old_stdout = sys.stdout
            sys.stdout = open(os.devnull, 'w')
            try:
                s_data = load_and_preprocess(sentinel_files[i])
                s_mask = detect_active_fire(s_data)
                fire_pixels = np.sum(s_mask)
                s_icon = "YANGIN" if fire_pixels >= 5 else "NORMAL"
            except Exception as e:
                s_icon = "HATA"
            finally:
                sys.stdout.close()
                sys.stdout = old_stdout

        # Karar birleştirme (Ekrana yazdırma)
        fires = [x for x in [t_icon, r_icon, s_icon] if x == "YANGIN"]
        if len(fires) >= 2:
            final_decision = "[ YANGIN! ]"
        elif len(fires) == 1:
            final_decision = "[ SUPHELI ]"
        else:
            final_decision = "[ NORMAL  ]"

        print(
            f"{i+1:>5} | {t_icon:>10} | {r_icon:>10} | {s_icon:>10} | {final_decision:>15} (Maks°C: {t_temp:.1f})"
        )

    print("-" * 70)
    print("Test Tamamlandı.\n")


# Komut satırı
def main():
    parser = argparse.ArgumentParser(description="İHA Yangın Tespit Sistemi")
    parser.add_argument(
        "--thermal_dir", default="geo_thermal_tiff_celsius",
        help="Termal TIFF dosyalarının bulunduğu klasör"
    )
    parser.add_argument(
        "--rgb_dir", default="data/train/1_fire",
        help="RGB görüntülerin bulunduğu klasör"
    )
    parser.add_argument(
        "--sentinel_dir", default="Multi/fire",
        help="Sentinel NPZ dosyalarının bulunduğu klasör"
    )
    parser.add_argument(
        "--model_path", default="fire_detection_best.pth",
        help="RGB model ağırlık dosyası (.pth)"
    )
    parser.add_argument(
        "--season", default="summer",
        choices=["winter", "spring", "summer", "autumn"],
        help="Mevsim (termal eşikler için)"
    )
    parser.add_argument(
        "--max_frames", type=int, default=50,
        help="Maksimum frame sayısı (test için)"
    )

    args = parser.parse_args()

    season_map = {
        "winter": Season.WINTER,
        "spring": Season.SPRING,
        "summer": Season.SUMMER,
        "autumn": Season.AUTUMN,
    }

    run_detection(
        thermal_dir=args.thermal_dir,
        rgb_dir=args.rgb_dir,
        sentinel_dir=args.sentinel_dir,
        model_path=args.model_path,
        season=season_map[args.season],
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
