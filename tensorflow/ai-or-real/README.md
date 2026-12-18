# 🔍 Real or AI? An AI-Generated Image Detector

A deep-learning app that tells real photos from AI-generated images. Upload an image and it gives a verdict, a confidence score, and a Grad-CAM heatmap showing where the model looked.

**[Try the live app →](https://real-or-ai.streamlit.app/)** (it may take a few seconds to wake up)

Built with **Python, TensorFlow/Keras and Streamlit**, trained on the [CIFAKE dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images).

---

## Results

Both models were tested on **20,000 CIFAKE test images they never saw during training** (10,000 real, 10,000 AI-generated).

| Model | Accuracy | Precision (AI) | Recall (AI) | F1 (AI) | ROC-AUC |
|---|---|---|---|---|---|
| **Small CNN** (trained from scratch) | **91.8%** | 0.890 | 0.954 | 0.921 | **0.978** |
| MobileNetV2 (transfer learning) | 87.5% | 0.858 | 0.898 | 0.878 | 0.948 |

The small CNN trained from scratch beat the pretrained MobileNetV2. CIFAKE images are only 32×32 pixels, so features learned on large ImageNet photos don't transfer well.

<p align="center">
  <img src="results_tf/confusion_matrix_cnn.png" width="320" alt="Confusion matrix for the small CNN">
</p>

The CNN catches 95.4% of AI images. Its most common mistake is calling a real photo AI-generated (1,181 of 10,000 real images).

### Robustness to JPEG compression

Images shared online are usually re-compressed, so both models were also tested on JPEG-compressed copies of the test set:

| JPEG quality | Small CNN accuracy | MobileNetV2 accuracy |
|---|---|---|
| Original | 91.8% | 87.5% |
| 90 | 91.5% | 87.2% |
| 70 | 89.2% | 86.8% |
| 50 | 81.2% | 83.9% |

Under heavy compression (quality 50), the CNN starts flagging too many real images as AI, while MobileNetV2 holds up better.

---

## App features

- **🔍 Analyse**: upload an image, take a photo, or try an example. See the verdict, confidence, and what the model actually sees at 32×32.
- **🔥 Grad-CAM heatmap**: highlights the regions that pushed the model towards its answer.
- **🎚️ Adjustable threshold**: trade off false alarms against missed fakes.
- **🗂️ Batch mode**: analyse many images at once and download the results as CSV.
- **⚖️ Compare models**: run both models on the same image and see if they agree.
- **🧪 Stress test**: compress an image step by step and watch whether the verdict flips.
- **📊 Model card**: test metrics, confusion matrix, training curves and limitations.

---

## How it works

### Data
[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images): 60,000 real images (from CIFAR-10) and 60,000 AI-generated images made with Stable Diffusion 1.4, all 32×32 pixels. 10% of the training set was held out for validation. To speed up training on a laptop CPU, images are decoded once and cached in memory.

### Models
**Small CNN (from scratch)**
- 3 blocks of two `Conv2D` layers (32 → 64 → 128 filters), each block followed by `MaxPooling` and `Dropout(0.25)`
- `GlobalAveragePooling` → `Dense(128)` → `Dropout(0.5)` → sigmoid output
- Random horizontal flips for augmentation; Adam (lr 1e-3)

**MobileNetV2 (transfer learning)**
- ImageNet-pretrained MobileNetV2, input upscaled to 96×96
- Trained in two phases: first the new classifier head with the backbone frozen, then the whole network fine-tuned at a lower learning rate (1e-4)

Both use early stopping and keep the checkpoint with the best validation accuracy.

---

## The bug that taught me the most

My first CNN used `BatchNormalization` after each convolution. It scored about **90% in training but only about 59% on validation and test images**.

The cause: BatchNorm behaves differently in training and inference. During training it normalises using the current batch's statistics. At test time it uses running averages collected during training. On short CPU training runs, those running averages never settled, so the model behaved like a completely different network at test time.

**The fix:**
- **Small CNN:** I removed BatchNorm entirely. Plain convolutions with dropout behave the same in training and testing, and accuracy on unseen images jumped to 91.8%.
- **MobileNetV2:** the pretrained backbone always runs with `training=False`, so its BatchNorm layers keep their ImageNet statistics, even during fine-tuning.

---

## Limitations

- **Tiny images:** trained only on 32×32 images. Larger photos lose most of their detail before the model sees them.
- **One generator:** every AI image in the training data came from Stable Diffusion 1.4. Images from newer tools (Gemini, Midjourney, DALL·E 3) can fool it.
- **Dataset accuracy isn't real-world accuracy:** high accuracy on CIFAKE doesn't mean it detects AI images in general.
- Treat it as a demo of how such detectors work, not as proof that an image is real or fake.

## What I'd do next

- Train on higher-resolution images from several generators, so it handles modern AI images
- Fix MobileNetV2 overfitting during fine-tuning: training accuracy reached 99% while validation accuracy fell, so the saved model is effectively the frozen-backbone version. Unfreezing only the top layers would be the next experiment.
- Add JPEG-compression augmentation during training to improve robustness

---

## Run it yourself

```bash
pip install -r requirements.txt

# Download CIFAKE from Kaggle and arrange it as:
# cifake/train/REAL, cifake/train/FAKE, cifake/test/REAL, cifake/test/FAKE

python cifake_tensorflow.py --data-dir cifake            # train + evaluate the small CNN
python train_mobilenet.py  --data-dir cifake             # train + evaluate MobileNetV2
python train_mobilenet.py  --data-dir cifake --subset 20000   # faster on a laptop CPU

streamlit run app.py
```

Trained models are saved to `models_tf/`, and metrics, confusion matrices and training history to `results_tf/`.

## Project structure

```
ai-or-real/
├── app.py                  # Streamlit app
├── cifake_tensorflow.py    # data pipeline, small CNN, training and evaluation
├── train_mobilenet.py      # two-phase MobileNetV2 transfer learning
├── models_tf/              # trained models (.keras)
├── results_tf/             # metrics, confusion matrices, training history
├── sample/                 # example REAL and FAKE images
└── requirements.txt
```

---

Built by [Ajibola Akinbode](https://www.linkedin.com/in/ajibola-akinbode), a Computer Engineering student at the University of Lagos. · [GitHub](https://github.com/ajibola-debug)
