"""
Drone tabanlı termal kamera görüntülerinden gerçek zamanlı yangın tespiti.
"""

import numpy as np
# pyrefly: ignore [missing-import]
from PIL import Image
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Tuple
from collections import deque
import os
from datetime import datetime

try:
    # pyrefly: ignore [missing-import]
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class Season(Enum):
    """Mevsimler."""
    WINTER = "winter"
    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"


class FireStatus(Enum):
    """Yangın durumları."""
    YANGIN_YOK = "YANGIN YOK"
    SUPHELI = "ŞÜPHELİ"
    YANGIN_VAR = "YANGIN VAR"


@dataclass
class SeasonalThresholds:
    """Mevsimsel sıcaklık eşikleri."""
    
    VEGETATION_IGNITION = 200
    SMOLDERING_TEMP = 327
    FLAMING_TEMP = 500
    
    # Mevsimlere gore belirlenmis isi esik degerleri.
    # fire_min: O mevsimde yangin kabul edilebilecek mutlak minimum sicaklik.
    # relative_offset: Ortam sicakliginin ne kadar uzerinde olursa anomali (yangin) kabul edilecegini belirleyen deger.
    # ambient_range: O mevsim icin beklenen normal ortam sicakligi araligi (min, max).
    # hot_pixel_threshold: Bir pikselin on islem asamasinda 'sicak' olarak degerlendirilmesi icin gecmesi gereken sicaklik.
    THRESHOLDS = {
        Season.WINTER: {
            "fire_min": 150,
            "relative_offset": 120,
            "ambient_range": (-10, 15),
            "hot_pixel_threshold": 100,
        },
        Season.SPRING: {
            "fire_min": 180,
            "relative_offset": 100,
            "ambient_range": (10, 25),
            "hot_pixel_threshold": 120,
        },
        Season.SUMMER: {
            "fire_min": 150,
            "relative_offset": 80,
            "ambient_range": (25, 50),
            "hot_pixel_threshold": 120,
        },
        Season.AUTUMN: {
            "fire_min": 180,
            "relative_offset": 90,
            "ambient_range": (10, 25),
            "hot_pixel_threshold": 130,
        }
    }
    
    @classmethod
    def get_fire_threshold(cls, season: Season, ambient_temp: float) -> float:
        """Yangın tespit eşiğini hesaplar."""
        t = cls.THRESHOLDS[season]
        adaptive = ambient_temp + t["relative_offset"]
        return max(t["fire_min"], adaptive)
    
    @classmethod
    def get_hot_pixel_threshold(cls, season: Season) -> float:
        """Sıcak piksel eşiği."""
        return cls.THRESHOLDS[season]["hot_pixel_threshold"]


@dataclass
class HotRegion:
    """Sıcak bölge verileri."""
    pixels: np.ndarray
    area: int
    max_temp: float
    mean_temp: float
    center: Tuple[int, int]
    std_temp: float
    bbox: Tuple[int, int, int, int]


@dataclass
class FireDetectionResult:
    """Tespit sonucu."""
    frame_id: str
    timestamp: str
    status: FireStatus
    confidence: float
    hot_pixels: int
    total_pixels: int
    max_temperature: float
    mean_temperature: float
    ambient_temperature: float
    fire_regions: List[Tuple[int, int, int, int, float]]
    consecutive_frames: int
    filters_applied: List[str] = field(default_factory=list)


class ThermalFireDetector:
    """Termal yangın tespit sınıfı."""
    
    # Termal yangin tespiti icin genel sabit esikler.
    MIN_FIRE_TEMP = 200.0          # Potansiyel yangin sayilmasi icin bir bolgenin erismesi gereken minimum sicaklik degeri.
    DEFINITE_FIRE_TEMP = 350.0     # Diger kosullara bakilmaksizin kesinlikle yangin kabul edilecek sicaklik degeri.
    MIN_TEMP_VARIANCE = 10.0       # Bolge icindeki sicaklik dalgalanmasi (varyans) alt siniri. Homojen sanayi atik isilarini eler.
    MIN_CONTRAST_RATIO = 1.5       # Sicak alanin cevre ortam sicakligina gore en az ne kadar daha sicak olmasi gerektigini belirten oran.
    MIN_FIRE_AREA = 30             # Tespitin gecerli olmasi icin bagli sicak piksellerin olusturmasi gereken minimum piksel sayisi.
    MIN_CONSECUTIVE_FRAMES = 3     # Yalanci alarmlari onlemek icin ayni noktada art arda en az kac frame boyunca tespit yapilmasi gerektigi.
    
    def __init__(
        self,
        season: Season = Season.SUMMER,
        buffer_size: int = 5,
        min_consecutive_frames: int = 3,
        max_static_frames: int = 10
    ):
        self.season = season
        self.buffer_size = buffer_size
        self.min_consecutive_frames = min_consecutive_frames
        self.max_static_frames = max_static_frames
        
        # Frame buffer
        self.frame_buffer: deque = deque(maxlen=buffer_size)
        self.fire_mask_buffer: deque = deque(maxlen=buffer_size)
        
        # Takip
        self.consecutive_fire_count = 0
        self.static_hot_spots: dict = {}
        self.last_fire_center: Optional[Tuple[int, int]] = None
        self.last_fire_area = 0
    
    def estimate_ambient_temperature(self, thermal_data: np.ndarray) -> float:
        """Ortam sıcaklığını tahmin eder."""
        valid_data = thermal_data[thermal_data > 0]
        if len(valid_data) == 0:
            return 25.0
        
        percentile_20 = np.percentile(valid_data, 20)
        ambient_pixels = valid_data[valid_data <= percentile_20]
        return float(np.mean(ambient_pixels))
    
    def detect_hot_regions(
        self, 
        thermal_data: np.ndarray, 
        threshold: float
    ) -> List[HotRegion]:
        """Sıcak bölgeleri bulur."""
        hot_mask = thermal_data > threshold
        if not np.any(hot_mask):
            return []

        if not HAS_SCIPY:
            pixels = np.argwhere(hot_mask)
            if len(pixels) < 5:
                return []
            region_temps = thermal_data[hot_mask]
            min_y, min_x = pixels.min(axis=0)
            max_y, max_x = pixels.max(axis=0)
            center = (int(pixels[:, 0].mean()), int(pixels[:, 1].mean()))
            return [HotRegion(
                pixels=pixels,
                area=len(pixels),
                max_temp=float(np.max(region_temps)),
                mean_temp=float(np.mean(region_temps)),
                center=center,
                std_temp=float(np.std(region_temps)),
                bbox=(int(min_y), int(min_x), int(max_y), int(max_x)),
            )]
        
        labeled, num_features = ndimage.label(hot_mask)
        
        regions = []
        for i in range(1, num_features + 1):
            region_mask = labeled == i
            pixels = np.argwhere(region_mask)
            
            if len(pixels) < 5:
                continue
            
            region_temps = thermal_data[region_mask]
            min_y, min_x = pixels.min(axis=0)
            max_y, max_x = pixels.max(axis=0)
            center = (int(pixels[:, 0].mean()), int(pixels[:, 1].mean()))
            
            regions.append(HotRegion(
                pixels=pixels,
                area=len(pixels),
                max_temp=float(np.max(region_temps)),
                mean_temp=float(np.mean(region_temps)),
                center=center,
                std_temp=float(np.std(region_temps)),
                bbox=(int(min_y), int(min_x), int(max_y), int(max_x)),
            ))
        
        return regions
    
    def is_passive_heat_source(self, region: HotRegion, ambient_temp: float) -> Tuple[bool, str]:
        """Pasif ısı kaynağını tespit eder."""
        # Homojenlik kontrolü
        if region.std_temp < self.MIN_TEMP_VARIANCE and region.max_temp < self.DEFINITE_FIRE_TEMP:
            return True, f"Homojen ısı dağılımı (std={region.std_temp:.1f}°C)"
        
        # Kontrast kontrolü
        if ambient_temp > 0:
            contrast = (region.max_temp - ambient_temp) / ambient_temp
            if contrast < self.MIN_CONTRAST_RATIO and region.max_temp < self.DEFINITE_FIRE_TEMP:
                return True, f"Düşük ortam kontrastı ({contrast:.1f}x)"
        
        return False, ""
    
    def is_too_small(self, region: HotRegion) -> bool:
        """Küçük alan filtresi."""
        if region.max_temp >= 300:
            return region.area < 10
        elif region.max_temp >= 200:
            return region.area < 20
        else:
            return region.area < self.MIN_FIRE_AREA
    
    def is_static_source(self, region: HotRegion) -> bool:
        """Sabit termal kaynak filtresi."""
        key = (region.center[0] // 10, region.center[1] // 10)
        
        if key in self.static_hot_spots:
            self.static_hot_spots[key] += 1
            if self.static_hot_spots[key] > self.max_static_frames:
                return True
        else:
            self.static_hot_spots[key] = 1
        
        return False
    
    def process_frame(
        self, 
        thermal_data: np.ndarray, 
        frame_id: str = ""
    ) -> FireDetectionResult:
        """Görüntüyü işler ve yangın durumunu döner."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Ortam sıcaklığı
        ambient_temp = self.estimate_ambient_temperature(thermal_data)
        
        # Sıcak piksel eşiği
        hot_threshold = SeasonalThresholds.get_hot_pixel_threshold(self.season)
        
        # Sıcak bölgeleri tespit et
        hot_regions = self.detect_hot_regions(thermal_data, hot_threshold)
        
        # Bölgeleri filtrele
        filters_applied = []
        valid_regions = []
        
        for region in hot_regions:
            # Küçük anomali filtresi
            if self.is_too_small(region):
                filters_applied.append(f"küçük_alan({region.area}px)")
                continue
            
            # Pasif ısı kaynağı filtresi (metal, yüzey, araç)
            is_passive, reason = self.is_passive_heat_source(region, ambient_temp)
            if is_passive:
                filters_applied.append(f"pasif_kaynak({reason})")
                continue
            
            # Sabit kaynak filtresi
            if self.is_static_source(region):
                filters_applied.append(f"sabit_kaynak({region.center})")
                continue
            
            valid_regions.append(region)
        
        # Bounding box listesi
        fire_regions_list = [
            (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3], r.max_temp) 
            for r in valid_regions
        ]
        
        # Yangın kararı
        if valid_regions:
            hot_pixels = sum(r.area for r in valid_regions)
            max_temp = max(r.max_temp for r in valid_regions)
            mean_temp = float(np.mean([r.mean_temp for r in valid_regions]))
            
            # Yangın maskesi
            fire_mask = np.zeros_like(thermal_data, dtype=bool)
            for region in valid_regions:
                for y, x in region.pixels:
                    fire_mask[y, x] = True
            
            # Sıcaklığa göre yangın kararı
            if max_temp >= self.DEFINITE_FIRE_TEMP:
                self.consecutive_fire_count += 1
                has_fire = True
            elif max_temp >= self.MIN_FIRE_TEMP:
                self.consecutive_fire_count += 1
                has_fire = self.consecutive_fire_count >= self.min_consecutive_frames
            else:
                self.consecutive_fire_count += 1
                has_fire = self.consecutive_fire_count >= self.min_consecutive_frames + 2
            
            # Buffer güncelle
            self.fire_mask_buffer.append(fire_mask)
            self.last_fire_center = max(valid_regions, key=lambda r: r.area).center
            self.last_fire_area = hot_pixels
            
        else:
            hot_pixels = 0
            max_temp = float(np.max(thermal_data))
            mean_temp = float(np.mean(thermal_data[thermal_data > 0])) if np.any(thermal_data > 0) else 0.0
            self.consecutive_fire_count = 0
            has_fire = False
            fire_regions_list = []
            self.last_fire_center = None
            self.last_fire_area = 0
        
        # Güven skoru
        if has_fire:
            temp_score = min(1.0, max_temp / 400.0)
            area_score = min(1.0, hot_pixels / 500.0)
            frame_score = min(1.0, self.consecutive_fire_count / 3.0)
            
            confidence = 0.50 * temp_score + 0.30 * area_score + 0.20 * frame_score
        elif self.consecutive_fire_count > 0:
            confidence = min(0.4, self.consecutive_fire_count * 0.15)
        else:
            confidence = 0.0
        
        if has_fire:
            status = FireStatus.YANGIN_VAR
        elif self.consecutive_fire_count > 0:
            status = FireStatus.SUPHELI
        else:
            status = FireStatus.YANGIN_YOK
        
        # Frame buffer
        self.frame_buffer.append(thermal_data)
        
        return FireDetectionResult(
            frame_id=frame_id,
            timestamp=timestamp,
            status=status,
            confidence=confidence,
            hot_pixels=hot_pixels,
            total_pixels=thermal_data.size,
            max_temperature=max_temp,
            mean_temperature=mean_temp,
            ambient_temperature=ambient_temp,
            fire_regions=fire_regions_list,
            consecutive_frames=self.consecutive_fire_count,
            filters_applied=filters_applied,
        )
    
    def reset(self):
        """Dedektörü sıfırla"""
        self.frame_buffer.clear()
        self.fire_mask_buffer.clear()
        self.consecutive_fire_count = 0
        self.static_hot_spots.clear()
        self.last_fire_center = None
        self.last_fire_area = 0


# ============================================================================
# YARDIMCI FONKSİYONLAR
# ============================================================================

def load_thermal_image(path: str) -> np.ndarray:
    """Termal TIFF görüntüsünü yükler."""
    img = Image.open(path)
    return np.array(img, dtype=np.float32)


def get_thermal_frames(folder: str) -> List[str]:
    """Klasördeki termal dosyaları sıralı olarak döner."""
    files = [f for f in os.listdir(folder) if f.endswith('.tif')]
    files.sort()
    return [os.path.join(folder, f) for f in files]


# Canlı görselleştirme

def run_live_detection(
    folder: str,
    season: Season = Season.SUMMER,
    frame_delay: float = 0.1,
    start_frame: int = 0,
    max_frames: Optional[int] = None
):
    """Canlı yangın tespit görselleştirmesi."""
    # pyrefly: ignore [missing-import]
    import matplotlib.pyplot as plt
    # pyrefly: ignore [missing-import]
    from matplotlib.colors import LinearSegmentedColormap
    # pyrefly: ignore [missing-import]
    import matplotlib.patches as patches
    
    # Termal renk haritası
    thermal_colors = [
        (0.0, 'black'),
        (0.2, 'darkblue'),
        (0.4, 'blue'),
        (0.5, 'cyan'),
        (0.6, 'green'),
        (0.7, 'yellow'),
        (0.85, 'orange'),
        (1.0, 'red')
    ]
    thermal_cmap = LinearSegmentedColormap.from_list(
        'thermal', [(pos, color) for pos, color in thermal_colors]
    )
    
    # Dedektör
    detector = ThermalFireDetector(season=season, min_consecutive_frames=3)
    
    # Frame'leri al
    frames = get_thermal_frames(folder)
    if max_frames:
        frames = frames[start_frame:start_frame + max_frames]
    else:
        frames = frames[start_frame:]
    
    if not frames:
        print(f"[HATA] '{folder}' klasöründe .tif dosyası bulunamadı!")
        return
    
    # ── Plot Oluştur ──
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('#1a1a2e')
    fig.suptitle('DRONE TERMAL YANGIN TESPİT SİSTEMİ', 
                 fontsize=16, fontweight='bold', color='white')
    
    # Sol: Termal görüntü
    ax1 = axes[0]
    ax1.set_facecolor('#0f0f1a')
    first_data = load_thermal_image(frames[0])
    im = ax1.imshow(first_data, cmap=thermal_cmap, vmin=0, vmax=200)
    ax1.set_title('Termal Görüntü', color='white', fontsize=12)
    ax1.axis('off')
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label('Sıcaklık (°C)', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    fire_boxes = []  # Bounding box listesi
    
    # Sağ: Durum paneli
    ax2 = axes[1]
    ax2.set_facecolor('#0f0f1a')
    ax2.axis('off')
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    
    # Durum metinleri
    status_text = ax2.text(5, 9, '', fontsize=28, fontweight='bold',
                           ha='center', va='center', color='white')
    confidence_text = ax2.text(5, 7.5, '', fontsize=16, 
                               ha='center', va='center', color='white')
    info_text = ax2.text(5, 5.0, '', fontsize=12, 
                         ha='center', va='center', color='#aaaaaa',
                         family='monospace')
    frame_text = ax2.text(5, 1, '', fontsize=10, 
                          ha='center', va='center', color='#666666')
    
    # Alert box
    alert_box = patches.FancyBboxPatch(
        (1, 8), 8, 2, boxstyle="round,pad=0.1",
        facecolor='#1a1a2e', edgecolor='#333366', linewidth=2
    )
    ax2.add_patch(alert_box)
    
    plt.tight_layout()
    
    print("\n" + "="*60)
    print("[DRONE] TERMAL YANGIN TESPİT SİSTEMİ BAŞLATILDI")
    print("="*60)
    print(f"Klasör: {folder}")
    print(f"Mevsim: {season.value}")
    print(f"Toplam Frame: {len(frames)}")
    print("="*60 + "\n")
    
    try:
        for i, frame_path in enumerate(frames):
            thermal_data = load_thermal_image(frame_path)
            frame_name = os.path.basename(frame_path)
            
            # Tespit
            result = detector.process_frame(thermal_data, frame_name)
            
            # Termal görüntü güncelle
            im.set_array(thermal_data)
            im.set_clim(vmin=0, vmax=min(400, result.max_temperature * 1.2))
            
            # ── Bounding Box'ları Güncelle ──
            for box in fire_boxes:
                box.remove()
            fire_boxes.clear()
            
            if result.fire_regions:
                for region in result.fire_regions:
                    min_y, min_x, max_y, max_x, temp = region
                    width = max_x - min_x
                    height = max_y - min_y
                    
                    # Sıcaklığa göre renk
                    if temp > 400:
                        color, lw = '#ff0000', 3       # Kırmızı - yoğun
                    elif temp > 250:
                        color, lw = '#ff6600', 2.5     # Turuncu - aktif
                    else:
                        color, lw = '#ffff00', 2       # Sarı - sıcak
                    
                    rect = patches.Rectangle(
                        (min_x, min_y), width, height,
                        linewidth=lw, edgecolor=color, 
                        facecolor='none', linestyle='-'
                    )
                    ax1.add_patch(rect)
                    fire_boxes.append(rect)
                    
                    # Sıcaklık etiketi
                    label = ax1.text(
                        min_x, min_y - 2, f"{temp:.0f}°C",
                        color=color, fontsize=8, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', 
                                  facecolor='black', alpha=0.7)
                    )
                    fire_boxes.append(label)
            
            # Durum güncelle
            if result.status == FireStatus.YANGIN_VAR:
                status_text.set_text("YANGIN VAR!")
                status_text.set_color('#ff4444')
                alert_box.set_facecolor('#4a1a1a')
                alert_box.set_edgecolor('#ff4444')
            elif result.status == FireStatus.SUPHELI:
                status_text.set_text("SUPHELI")
                status_text.set_color('#ffaa00')
                alert_box.set_facecolor('#3a3a1a')
                alert_box.set_edgecolor('#ffaa00')
            else:
                status_text.set_text("YANGIN YOK")
                status_text.set_color('#44ff44')
                alert_box.set_facecolor('#1a4a1a')
                alert_box.set_edgecolor('#44ff44')
            
            # Güven skoru
            confidence_text.set_text(f"Güven: %{result.confidence*100:.1f}")
            
            # Bilgi paneli - sadece önemli metrikler
            info_lines = [
                f"Max Sıcaklık   : {result.max_temperature:.1f}°C",
                f"Ort. Sıcaklık  : {result.mean_temperature:.1f}°C",
                f"Sıcak Piksel   : {result.hot_pixels:,}",
                f"Ardışık Frame  : {result.consecutive_frames}",
            ]
            info_text.set_text('\n'.join(info_lines))
            
            frame_text.set_text(f"Frame: {i+1}/{len(frames)} | {frame_name}")
            
            # Konsol çıktısı
            status_sym = {
                FireStatus.YANGIN_VAR: "[YANGIN]",
                FireStatus.SUPHELI:    "[ ŞÜP ]",
                FireStatus.YANGIN_YOK: "[  OK  ]"
            }[result.status]
            
            print(
                f"{status_sym} Frame {i+1:3d}: "
                f"Max: {result.max_temperature:6.1f}°C | "
                f"Güven: %{result.confidence*100:5.1f} | "
                f"Piksel: {result.hot_pixels:5d} | "
                f"Ardışık: {result.consecutive_frames}"
            )
            
            # Güncelle
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(frame_delay)
    
    except KeyboardInterrupt:
        print("\n\nKullanıcı tarafından durduruldu.")
    
    finally:
        plt.ioff()
        print("\n" + "="*60)
        print("OTURUM SONU")
        print("="*60)
        plt.show()


if __name__ == "__main__":
    import sys
    
    folder = "geo_thermal_tiff_celsius"
    
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    
    run_live_detection(
        folder=folder,
        season=Season.SUMMER,
        frame_delay=0.05,
        start_frame=0,
        max_frames=None
    )
