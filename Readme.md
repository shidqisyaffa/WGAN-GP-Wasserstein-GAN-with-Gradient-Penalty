# WGAN-GP: Wasserstein GAN with Gradient Penalty

Implementasi **Wasserstein GAN with Gradient Penalty (WGAN-GP)** untuk menghasilkan gambar lukisan menggunakan PyTorch. Model ini menggunakan arsitektur residual dengan self-attention dan spectral normalization untuk stabilitas training.

## 📋 Daftar Isi

- [Fitur Utama](#fitur-utama)
- [Instalasi](#instalasi)
- [Dataset](#dataset)
- [Konfigurasi](#konfigurasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Arsitektur Model](#arsitektur-model)
- [Hasil Training](#hasil-training)
- [Troubleshooting](#troubleshooting)

## ✨ Fitur Utama

- **WGAN-GP Loss**: Menggunakan Wasserstein distance dengan gradient penalty untuk stabilitas training
- **Residual Blocks**: Arsitektur residual untuk generator dan discriminator
- **Self-Attention**: Meningkatkan kualitas detail pada resolusi tinggi
- **Spectral Normalization**: Normalisasi discriminator untuk kontrol Lipschitz
- **TensorBoard Logging**: Monitoring training secara real-time
- **Gradient Clipping**: Mencegah gradient explosion
- **Automatic GIF Generation**: Visualisasi progress training

## 🔧 Instalasi

### Requirements

```bash
pip install torch torchvision pillow tensorboard imageio
```

### Dependencies

- Python 3.8+
- PyTorch 1.12+
- CUDA (opsional, untuk GPU acceleration)

## 📁 Dataset

Script ini menggunakan dataset lukisan dari Dropbox. Dataset akan otomatis diunduh dan diekstrak ke folder `/content/data`.

link dataset : https://www.dropbox.com/s/yhu8v2yhft70doh/paintings5k.zip

**Format Dataset:**
- Format: JPG, JPEG, PNG
- Lokasi: `/content/data`
- Jumlah gambar: ~5000 lukisan

Jika menggunakan dataset sendiri, pastikan struktur foldernya:
```
data/
├── image1.jpg
├── image2.jpg
└── ...
```

## ⚙️ Konfigurasi

### Hyperparameter Utama

```python
IMG_SIZE = 32          # Ukuran gambar output (32x32)
BATCH_SIZE = 64        # Ukuran batch
LATENT_DIM = 128       # Dimensi noise vector
EPOCHS = 50            # Jumlah epoch training

# Learning rates (sangat penting untuk stabilitas)
LR_G = 5e-5            # Learning rate Generator
LR_D = 5e-5            # Learning rate Discriminator

# WGAN-GP parameters
CRITIC_ITERS = 5       # Iterasi discriminator per 1 iterasi generator
LAMBDA_GP = 1.0        # Bobot gradient penalty
```

### Augmentasi Data

```python
- Resize ke 32x32
- Random Horizontal Flip
- Color Jitter (brightness, contrast, saturation, hue)
- Normalisasi [-1, 1]
```

## 🚀 Cara Menjalankan

### 1. Training dari Awal

```python
# Di Google Colab atau Jupyter Notebook
!python train.py
```

### 2. Monitoring dengan TensorBoard

```python
# Jalankan TensorBoard
%load_ext tensorboard
%tensorboard --logdir /content/output/tb
```

### 3. Generate GIF Progress

```python
# Otomatis di-generate setelah training
# Atau manual:
make_training_gif(OUT_DIR, fps=4)
```

## 🏗️ Arsitektur Model

### Generator

```
Latent Vector (128) 
    ↓
Linear + BatchNorm + ReLU (128 → 512*4*4)
    ↓
Reshape (512, 4, 4)
    ↓
ResidualUpBlock (512 → 256) [4x4 → 8x8]
    ↓
ResidualUpBlock (256 → 128) [8x8 → 16x16]
    ↓
ResidualUpBlock (128 → 64) [16x16 → 32x32]
    ↓
Self-Attention (optional)
    ↓
Conv2d + Tanh → RGB Image (3, 32, 32)
```

### Discriminator (Critic)

```
RGB Image (3, 32, 32)
    ↓
Conv2d + LeakyReLU (3 → 32)
    ↓
ResidualDownBlock + SpectralNorm (32 → 64) [32x32 → 16x16]
    ↓
ResidualDownBlock + SpectralNorm (64 → 128) [16x16 → 8x8]
    ↓
ResidualDownBlock + SpectralNorm (128 → 256) [8x8 → 4x4]
    ↓
Self-Attention (optional)
    ↓
Conv2d + LeakyReLU (256 → 256)
    ↓
Conv2d → Score (1)
```

## 📊 Hasil Training

### Metrik yang Dilacak

1. **Discriminator Loss** (`D_loss`): Loss dari discriminator
2. **Generator Loss** (`G_loss`): Loss dari generator
3. **Wasserstein Distance** (`W_dist`): Jarak antara distribusi real dan fake
4. **Gradient Penalty** (`GP`): Regularisasi gradient
5. **Real/Fake Scores**: Output discriminator untuk gambar real dan fake

### Output Files

```
output/
├── samples_000000.png      # Sample gambar setiap 200 steps
├── samples_000200.png
├── ...
├── checkpoint_001000.pt    # Checkpoint setiap 1000 steps
├── generator_final.pt      # Model final
├── training_progress.gif   # Animasi progress training
└── tb/                     # TensorBoard logs
```

### Interpretasi Hasil

**Training yang Baik:**
- `W_dist` stabil dan positif (sekitar 0.0001)
- `D_loss` dan `G_loss` konvergen
- `GP` stabil (sekitar 0.0001 - 0.001)
- Gambar semakin jelas seiring waktu

**Contoh Log Training:**
```
Epoch[25/50] Step 1800 | D_loss: 0.0002 | G_loss: -0.0059 | 
W_dist: -0.0001 (EMA: 0.0001) | GP: 0.0001
```

## 🔍 Troubleshooting

### Mode Collapse
**Gejala**: Generator menghasilkan gambar yang sama terus-menerus

**Solusi**:
- Tingkatkan `CRITIC_ITERS` (coba 10)
- Kurangi learning rate generator
- Tambah augmentasi data

### Training Tidak Stabil
**Gejala**: Loss meledak atau NaN

**Solusi**:
- Pastikan `LAMBDA_GP = 1.0`
- Cek gradient clipping sudah aktif
- Kurangi learning rate ke `1e-5`
- Verifikasi normalisasi data [-1, 1]

### Kualitas Gambar Buruk
**Gejala**: Gambar buram atau noise

**Solusi**:
- Training lebih lama (100+ epochs)
- Tingkatkan `LATENT_DIM` (256)
- Tingkatkan `IMG_SIZE` (64 atau 128)
- Tambah data augmentasi

### GPU Out of Memory
**Solusi**:
```python
BATCH_SIZE = 32  # Kurangi batch size
IMG_SIZE = 16    # Kurangi resolusi
```

## 📈 Tips Optimasi

1. **Untuk Kualitas Lebih Baik**:
   - Tingkatkan resolusi (`IMG_SIZE = 64`)
   - Training lebih lama (100-200 epochs)
   - Gunakan dataset lebih besar (10k+ gambar)

2. **Untuk Training Lebih Cepat**:
   - Kurangi `CRITIC_ITERS` ke 3
   - Gunakan Mixed Precision Training
   - Kurangi `SAMPLE_INTERVAL`

3. **Untuk Stabilitas**:
   - Jangan ubah `LR_G` dan `LR_D` (5e-5 optimal)
   - Pertahankan `LAMBDA_GP = 1.0`
   - Gunakan gradient clipping

## 📚 Referensi

- [WGAN Paper](https://arxiv.org/abs/1701.07875) - Arjovsky et al., 2017
- [WGAN-GP Paper](https://arxiv.org/abs/1704.00028) - Gulrajani et al., 2017
- [Spectral Normalization](https://arxiv.org/abs/1802.05957) - Miyato et al., 2018
- [Self-Attention GAN](https://arxiv.org/abs/1805.08318) - Zhang et al., 2018

## 📝 Catatan

- Model ini dioptimalkan untuk dataset lukisan pada resolusi 32x32
- Training membutuhkan ~2-3 jam pada GPU Tesla T4
- Untuk dataset/domain lain, mungkin perlu hyperparameter tuning
- EMA Wasserstein distance adalah metrik terbaik untuk tracking convergence

## 🤝 Kontribusi

Jika menemukan bug atau punya saran improvement, silakan buat issue atau pull request!

## 📄 Lisensi

MIT License - Silakan gunakan untuk keperluan akademis dan komersial.

---

**Happy Training! 🎨🤖**