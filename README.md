# ✈️ Single Object Tracking (SOT) Arena — Classical Tracking & Response Map Lab

[![Streamlit App](https://streamlit.io)](https://f16-sot-arena.streamlit.app)




Bu proje, derin öğrenme (Deep Learning) tabanlı nesne dedektörleri olmadan klasik bilgisayarlı görü algoritmalarının (**Template Matching, MOSSE, KCF, CSRT**) yüksek hızlı, ölçeği hızla değişen ve agresif manevralar yapan bir hava hedefi (**Solotürk F-16 Kobra Manevrası**) üzerindeki davranışlarını analiz etmek amacıyla geliştirilmiştir.

![CSRT Tracking Demo](assets/demo_csrt.png)

---

## 🎯 Projenin Mimari Yapısı ve Temel Kavramlar

* **Class-Agnostic (Sınıftan Bağımsız) Takip:** Herhangi bir ön eğitime veya sınıf etiketine ihtiyaç duymadan, ilk karede mouse ile seçilen **ROI (Region of Interest)** dokusunu öğrenerek takip gerçekleştirir.
* **White-Box (Şeffaf) Analiz:** İnteraktif web arayüzünde yer alan **Response Map (Benzerlik Isı Haritası)** paneli ile ilk şablonun (**Template**) mevcut kare üzerindeki eşleşme tepkileri (**Similarity Peak**) canlı olarak gözlemlenir.
* **Modüler Yapı:** Konfigürasyon yönetimi (`config.py`), takipçi fabrikası (`tracker.py`), masaüstü test konsolu (`main.py`) ve interaktif web laboratuvarı (`app.py`) birbirinden ayrılmıştır.

---

## 🔬 Deneysel Bulgular ve Algoritma Karşılaştırması

Solotürk'ün uzaktan küçük bir hedef olarak başlayıp kameraya hızla yaklaştığı ve Kobra manevrasıyla silüetinin tamamen değiştiği senaryoda elde edilen gerçek test sonuçları:

| Algoritma | Ortalama Hız (Web / Lokal) | Ölçek Uyumu (Scale Adaptation) | Manevra & Rotasyon Dayanımı | Gözlemlenen Mühendislik Davranışı |
| :--- | :---: | :---: | :---: | :--- |
| **Template Matching** | Yüksek | ❌ Yok | ❌ Çok Zayıf | **Online Update** olmadığı için ilk karedeki şablona sabit kalır; uçak büyüdüğü veya döndüğü an hedefi kaybedip gökyüzünde kilitli kalır. |
| **MOSSE** | ~17 – 19 FPS | ❌ Sabit Kutu | ⚠️ Zayıf | Çok hızlıdır ancak kutu boyutunu güncellemediği (**Fixed Scale**) için uçak yaklaşınca gövdeye sıkışır ve ilerleyen karelerde **kuyruk/egzoz dumanına** kayar (**Drift**). |
| **KCF** | ~18 – 19 FPS | ❌ Sabit Kutu | ⚠️ Orta | Kenar ve doku özelliklerini (**HOG**) kullandığı için başlangıçta stabil tutunur; ancak ölçek uyumu olmadığı için uçak yaklaşıp dikildiğinde hedeften kopar (`LOST`). |
| **CSRT** | ~11 – 12 FPS *(Yakında 2 FPS)* | ✅ Dinamik | ✅ Çok Güçlü | Uzamsal güvenilirlik (**Spatial Reliability**) ve ölçek uyumu sayesinde Kobra manevrasında bile hedefi hiç kaçırmaz (`LOCKED`); ancak hedef büyüdükçe işlenen piksel sayısı arttığı için FPS ciddi oranda düşer. |

### 📸 Deney Serisinden Kritik Kesitler

1. **CSRT (`LOCKED` — 12 FPS):** Uçak yaklaşıp manevra yaptıkça kutu boyutunu uçağın yeni silüetine göre dinamik olarak büyütür ve hedefi merkezde tutar.
2. **KCF (`LOST` — 19 FPS):** Kutu boyutu ilk karedeki küçük boyutunda sabit kaldığı için uçak yaklaşıp dikildiği anda hedefi kaybeder.
3. **MOSSE (`LOCKED -> Drift` — 17–19 FPS):** Uzaktayken hedefi merkezden yakalar; ancak uçak yaklaştıkça kutu büyüyemediği için hedefin tamamını kapsayamaz ve egzoz/kuyruk bölgesine kayar.

| KCF — Ölçek Değişiminde Kayıp (`LOST`) | MOSSE — Sabit Kutu & Egzoza Kayma (`Drift`) |
| :---: | :---: |
| ![KCF Lost](assets/demo_kcf_lost.png) | ![MOSSE Drift](assets/demo_mosse_drift.png) |

---

## 📂 Proje Klasör Yapısı

```text
Aircraft_Tracking/
├── assets/
│   ├── soloturk.mp4         # Test videosu (Solotürk F-16 Kobra Manevrası)
│   └── demo_*.png           # Deney ekran görüntüleri
├── config.py                # Lokal konsol için algoritma ve parametre ayarları
├── tracker.py               # Tracker Factory (MOSSE, KCF, CSRT üretici)
├── main.py                  # Lokal masaüstü test konsolu (OpenCV GUI)
├── app.py                   # İnteraktif web arayüzü (Streamlit + Drawable Canvas)
├── requirements.txt         # Bulut sunucu bağımlılıkları (Headless OpenCV)
└── README.md                # Teknik dokümantasyon ve deney raporu
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. İnteraktif Web Arayüzü (Streamlit)
Hazır F-16 videosu veya kendi yükleyeceğiniz videolar üzerinde mouse ile ROI seçip canlı test yapmak için:
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Lokal Masaüstü Konsolu (OpenCV)
`config.py` içerisinden `TRACKER_TYPE` (`"CSRT"`, `"KCF"`, `"MOSSE"`) değiştirilerek çalıştırılabilir:
```bash
pip install opencv-contrib-python numpy
python main.py
```
