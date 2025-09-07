# Pix2Pix (Keras/TensorFlow) — Facades

Paired image-to-image translation using a **U-Net generator** and a **PatchGAN discriminator** (the classic *pix2pix* setup).  
This repo/notebook trains a model to translate **building edge/label images ↦ facade photos** (and vice‑versa format) using the paired **Facades** dataset.


---

## ✨ What’s inside
- **Data loader** for paired 256×512 composites split into 256×256 `(A|B)` halves.
- **U‑Net generator** with skip connections.
- **70×70 PatchGAN discriminator**.
- **GAN wrapper** training with L1 reconstruction loss.
- **Progress visualization** (`summarize_performance`) showing input, generated, and target triplets.
- **Checkpointing** every 10 epochs with filenames that include epoch and losses.
- Optional **“continue training”** function that resumes with an epoch offset (e.g., `+60`).

---

## 🗃️ Dataset

Default flow downloads the **Facades** paired dataset from Kaggle via `kagglehub`:

```
kagglehub.dataset_download("sabahesaraki/pix2pix-facades-dataset")
```

Each image is a 256×512 composite: **left 256 px = target (B)**, **right 256 px = source (A)**.  
The notebook splits and returns arrays as **[src_list, tar_list]** (i.e., `[A, B]`).

If you use a custom dataset, keep the same format: for each pair, concatenate `(B|A)` horizontally into a 256×512 image (or adjust the loader).

---

## 🧰 Requirements

- Python 3.8+  
- TensorFlow / Keras  
- `numpy`, `matplotlib`  
- `kagglehub` (only if pulling the dataset automatically)

Install (minimal):
```bash
pip install tensorflow keras numpy matplotlib kagglehub
```

> 💡 GPU is strongly recommended. For TensorFlow GPU, install the versions that match your CUDA/cuDNN stack.

---

## 📁 Project structure (suggested)

```
.
├─ Pix2Pix.ipynb
├─ data/
│  └─ facades/            # downloaded by kagglehub or placed manually
├─ checkpoints/           # where .h5 models will be saved
└─ outputs/               # sample grids from summarize_performance()
```

You can customize save directories inside the notebook (look for `save_dir` and paths).

---

## 🚀 Quick start

1) **Clone / open** the notebook and install deps.
2) **Run** the setup cells to download / load the dataset.  
3) **Train** the model:
   - Build **discriminator**: `define_discriminator(image_shape=(256,256,3))`
   - Build **generator**: `define_generator(image_shape=(256,256,3))` (U‑Net)
   - Build **GAN**: `define_gan(g_model, d_model, image_shape)`
   - Call **`train(d_model, g_model, gan_model, dataset, n_epochs=100, n_batch=1, save_dir=...)`**

During training you’ll see logs like:
```
>Epoch E, Step S, d1[... ] d2[... ] g[... ]
```
Every **10 epochs**: models are saved as:
```
g_model_epoch{E}_g{loss}.h5
d_model_epoch{E}_d{d1}_{d2}.h5
gan_model_epoch{E}_gan{loss}.h5
```

To **continue training** from an existing point, there is an alternate `train(...)` that offsets epoch numbering (e.g., `+60`) so saved filenames keep increasing.

---

## 🖼️ Inference / Sampling

Use `summarize_performance(step, g_model, dataset, n_samples=3)` to visualize:
- Row 1: input A (source)
- Row 2: generated B̂
- Row 3: ground‑truth B

For raw inference on your own images:
1. Prepare a 256×256 **source** image (A).
2. Normalize to **[-1, 1]** (same preprocessing as training).
3. Call the generator: `pred = g_model.predict(A[None, ...])` and de‑normalize back to `[0, 1]` (or `[0, 255]`).

---

## 🧪 Notes & Tips

- **Normalization:** Inputs/targets are scaled to **[-1, 1]**; outputs use `tanh`.
- **Image order:** The loader returns **(src=A, tar=B)**; training uses both for conditional GAN.
- **Patch size:** `n_patch = d_model.output_shape[1]` is used for real/fake label maps.
- **Batch size:** Set `n_batch` based on GPU memory; pix2pix commonly uses `1` for stability.
- **Checkpoints:** Make sure `save_dir` exists (or change it) to avoid file errors on save.
- **Custom data:** Keep the 256×512 `(B|A)` convention, or edit `load_images()` accordingly.

---

## 📚 Reference

- Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros. **“Image-to-Image Translation with Conditional Adversarial Networks”** (CVPR 2017).

---

## 🙏 Acknowledgments

- Original pix2pix authors and community implementations.
- Kaggle dataset author(s): *Facades* paired set.
