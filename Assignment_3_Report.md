# Assignment 3: Object Detection and Recognition Using Neural Networks

**Course:** Advanced Machine Learning
**Student:** [Your Name]
**Date:** February 2026
**Total Points:** 80

---

## Executive Summary

This report presents a comprehensive comparison of two Convolutional Neural Network (CNN) architectures—**ResNet50** and **MobileNetV2**—for medical chest X-ray classification. Both models were trained on a dataset of 6,743 chest X-ray images across 9 disease categories. The results demonstrate that both architectures achieve strong performance, with ResNet50 achieving **85.04% test accuracy** and MobileNetV2 achieving **84.74% test accuracy**, while MobileNetV2 is **8.5x smaller** in model size.

---

## 1. Dataset Description

### 1.1 Dataset Overview

**Source:** Kaggle - X-Ray Lung Diseases Images (9 Classes)
**URL:** https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes

| Property | Value |
|----------|-------|
| **Dataset** | Medical Chest X-Ray Images |
| **Total Images** | 6,743 |
| **Number of Classes** | 9 |
| **Image Format** | JPEG/JPG |
| **Input Size** | 224 × 224 pixels |

### 1.2 Class Distribution

| Class ID | Condition | Training Samples | Description |
|----------|-----------|------------------|-------------|
| 0 | Normal | 938 | Healthy chest X-rays |
| 1 | Pneumonia | 742 | Inflammatory pulmonary processes |
| 2 | Greater Density | 474 | Pleural effusion, consolidation |
| 3 | Lower Density | 440 | Pneumothorax, pneumomediastinum |
| 4 | Obstructive Disease | 450 | Emphysema, bronchopneumonia |
| 5 | Degenerative Disease | 416 | Tuberculosis, sarcoidosis, fibrosis |
| 6 | Encapsulated Lesions | 461 | Abscesses, nodules, cysts, tumors |
| 7 | Mediastinal Changes | 417 | Pericarditis, lymphadenomegaly |
| 8 | Chest Changes | 381 | Atelectasis, malformations |

### 1.3 Dataset Split (Stratified)

| Split | Samples | Percentage |
|-------|---------|------------|
| Training | 4,719 | 70.0% |
| Validation | 1,349 | 20.0% |
| Test | 675 | 10.0% |
| **Total** | **6,743** | **100%** |

**Note:** Stratified splitting was used to maintain class distribution across all splits.

---

## 2. Methodology

### 2.1 Data Preprocessing

- **Image Resizing:** All images resized to 224×224 pixels
- **Normalization:** ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]
- **Data Augmentation (Training only):**
  - Random horizontal flip
  - Random rotation (±10°)
  - Color jitter (brightness, contrast ±20%)

### 2.2 Class Imbalance Handling

Due to imbalanced class distribution (381-938 samples per class), **weighted cross-entropy loss** was applied:

| Class | Weight |
|-------|--------|
| Normal | 0.559 |
| Pneumonia | 0.707 |
| Greater Density | 1.106 |
| Lower Density | 1.192 |
| Obstructive Disease | 1.165 |
| Degenerative Disease | 1.260 |
| Encapsulated Lesions | 1.137 |
| Mediastinal Changes | 1.257 |
| Chest Changes | 1.376 |

### 2.3 Model Architectures

#### ResNet50
- **Architecture:** 50-layer deep residual network with skip connections
- **Pre-trained:** ImageNet weights (transfer learning)
- **Custom Classifier:** Dropout(0.5) → Linear(2048→512) → ReLU → BatchNorm → Dropout(0.3) → Linear(512→9)
- **Total Parameters:** 24,562,761
- **Trainable Parameters:** 1,054,729

#### MobileNetV2
- **Architecture:** Lightweight CNN with depthwise separable convolutions
- **Pre-trained:** ImageNet weights (transfer learning)
- **Custom Classifier:** Dropout(0.5) → Linear(1280→512) → ReLU → BatchNorm → Dropout(0.3) → Linear(512→9)
- **Total Parameters:** 2,885,385
- **Trainable Parameters:** 661,513

### 2.4 Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 15 |
| Batch Size | 32 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| LR Scheduler | ReduceLROnPlateau (patience=3, factor=0.5) |
| Loss Function | Weighted CrossEntropyLoss |

---

## 3. Experimental Results

### 3.1 Training Progress

#### ResNet50 Training

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|------------|-----------|----------|---------|
| 1 | 1.4138 | 53.27% | 1.0405 | 67.46% |
| 2 | 1.0915 | 63.57% | 0.9314 | 69.83% |
| 3 | 1.0365 | 65.06% | 0.8569 | 73.09% |
| 4 | 0.9621 | 68.15% | 0.8066 | 74.43% |
| 5 | 0.9308 | 68.53% | 0.7899 | 75.39% |
| 6 | 0.8794 | 69.93% | 0.7435 | 76.43% |
| 7 | 0.8519 | 71.46% | 0.6952 | 77.39% |
| 8 | 0.8173 | 72.07% | 0.7349 | 75.83% |
| 9 | 0.8071 | 72.26% | 0.6512 | 79.02% |
| 10 | 0.8071 | 71.96% | 0.6240 | 79.91% |
| 11 | 0.7878 | 72.81% | 0.7024 | 77.91% |
| 12 | 0.7361 | 74.95% | 0.6024 | 79.84% |
| **13** | **0.7478** | **73.91%** | **0.5635** | **82.43%** |
| 14 | 0.7527 | 74.02% | 0.6687 | 78.35% |
| 15 | 0.7265 | 75.16% | 0.6256 | 79.47% |

**Best Validation Accuracy: 82.43% (Epoch 13)**

#### MobileNetV2 Training

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|------------|-----------|----------|---------|
| 1 | 1.4484 | 53.00% | 1.1366 | 64.05% |
| 2 | 1.1715 | 60.63% | 0.9663 | 70.42% |
| 3 | 1.1100 | 62.96% | 0.8793 | 71.02% |
| 4 | 1.0603 | 65.12% | 0.7974 | 75.24% |
| 5 | 0.9961 | 67.60% | 0.8585 | 71.76% |
| 6 | 0.9647 | 66.65% | 0.7946 | 75.39% |
| 7 | 0.9106 | 69.74% | 0.7047 | 76.43% |
| 8 | 0.8924 | 69.65% | 0.7174 | 76.95% |
| 9 | 0.8724 | 70.40% | 0.7185 | 76.65% |
| 10 | 0.8555 | 71.10% | 0.6282 | 81.25% |
| 11 | 0.8297 | 71.24% | 0.6782 | 77.46% |
| 12 | 0.8226 | 72.18% | 0.6360 | 78.65% |
| 13 | 0.8259 | 71.92% | 0.5861 | 80.87% |
| **14** | **0.7858** | **72.52%** | **0.5705** | **81.84%** |
| 15 | 0.8061 | 72.62% | 0.6335 | 79.39% |

**Best Validation Accuracy: 81.84% (Epoch 14)**

### 3.2 Test Set Evaluation

#### Final Metrics Comparison

| Metric | ResNet50 | MobileNetV2 | Difference |
|--------|----------|-------------|------------|
| **Accuracy** | 85.04% | 84.74% | +0.30% |
| **Precision** | 86.05% | 86.44% | -0.39% |
| **Recall** | 85.04% | 84.74% | +0.30% |
| **F1-Score** | 85.17% | 84.60% | +0.57% |
| **mAP** | 92.20% | 91.83% | +0.37% |

#### Model Efficiency Comparison

| Property | ResNet50 | MobileNetV2 | Ratio |
|----------|----------|-------------|-------|
| Total Parameters | 24,562,761 | 2,885,385 | 8.5× larger |
| Trainable Parameters | 1,054,729 | 661,513 | 1.6× larger |
| Best Val Accuracy | 82.43% | 81.84% | +0.59% |
| Test Accuracy | 85.04% | 84.74% | +0.30% |

---

## 4. Visualizations

### 4.1 Training History
![Training History](training_history.png)

*Figure 1: Training and validation loss/accuracy curves over 15 epochs*

### 4.2 Model Comparison
![Model Comparison](model_comparison.png)

*Figure 2: Side-by-side comparison of all metrics between ResNet50 and MobileNetV2*

### 4.3 Confusion Matrices
![Confusion Matrices](confusion_matrices.png)

*Figure 3: Confusion matrices showing per-class prediction performance for both models*

### 4.4 Sample Predictions
![ResNet50 Predictions](resnet50_predictions.png)

*Figure 4: Sample predictions from ResNet50 with true labels, predicted labels, and confidence scores*

![MobileNetV2 Predictions](mobilenetv2_predictions.png)

*Figure 5: Sample predictions from MobileNetV2 with true labels, predicted labels, and confidence scores*

---

## 5. Analysis and Discussion

### 5.1 Performance Analysis

**ResNet50:**
- Achieved highest test accuracy of **85.04%**
- Best mAP score of **92.20%**, indicating strong ranking of predictions
- Deeper architecture with residual connections enables better feature extraction
- More suitable for high-accuracy requirements

**MobileNetV2:**
- Achieved competitive test accuracy of **84.74%** (only 0.30% lower than ResNet50)
- **8.5× smaller** model size (2.9M vs 24.6M parameters)
- Depthwise separable convolutions provide efficiency without significant accuracy loss
- Better suited for deployment on mobile/edge devices

### 5.2 Training Observations

1. **Convergence:** Both models showed steady improvement over 15 epochs
2. **Best Epoch:** ResNet50 peaked at epoch 13, MobileNetV2 at epoch 14
3. **Class Weighting:** Effectively handled imbalanced dataset distribution
4. **Transfer Learning:** Pre-trained ImageNet weights significantly accelerated training

### 5.3 Trade-offs

| Consideration | ResNet50 | MobileNetV2 |
|---------------|----------|-------------|
| Accuracy | Slightly higher | Competitive |
| Model Size | 24.6M params | 2.9M params |
| Inference Speed | Slower | Faster |
| Memory Usage | Higher | Lower |
| Deployment | Server/Cloud | Mobile/Edge |

---

## 6. Conclusion

### 6.1 Key Findings

1. **Both CNN architectures successfully classify chest X-ray images** with >84% accuracy across 9 disease categories

2. **ResNet50 provides marginally better accuracy** (85.04% vs 84.74%) due to its deeper architecture and residual connections

3. **MobileNetV2 offers excellent efficiency** with 8.5× fewer parameters while maintaining competitive performance

4. **Transfer learning from ImageNet** proved effective for medical imaging, achieving strong results with only 15 epochs

5. **Weighted loss function** successfully addressed class imbalance in the dataset

### 6.2 Recommendations

| Use Case | Recommended Model | Reason |
|----------|-------------------|--------|
| Hospital diagnostic systems | ResNet50 | Maximum accuracy for critical decisions |
| Mobile health apps | MobileNetV2 | Small size, fast inference |
| Telemedicine in remote areas | MobileNetV2 | Works on limited hardware |
| Research/baseline | ResNet50 | Standard benchmark model |

### 6.3 Future Work

1. **Architecture Exploration:** Test EfficientNet, Vision Transformers (ViT)
2. **Ensemble Methods:** Combine both models for improved robustness
3. **Explainability:** Add Grad-CAM visualizations for clinical interpretability
4. **Data Augmentation:** Explore advanced techniques (MixUp, CutOut)
5. **External Validation:** Test on independent chest X-ray datasets

---

## 7. References

1. He, K., et al. (2016). "Deep Residual Learning for Image Recognition." CVPR.
2. Sandler, M., et al. (2018). "MobileNetV2: Inverted Residuals and Linear Bottlenecks." CVPR.
3. Rajpurkar, P., et al. (2017). "CheXNet: Radiologist-Level Pneumonia Detection." arXiv.

---

## Appendix: Generated Files

| File | Description |
|------|-------------|
| `training_history.png` | Training/validation curves |
| `model_comparison.png` | Metrics comparison bar chart |
| `confusion_matrices.png` | Confusion matrices for both models |
| `resnet50_predictions.png` | Sample predictions from ResNet50 |
| `mobilenetv2_predictions.png` | Sample predictions from MobileNetV2 |
| `best_resnet50_xray.pth` | Best ResNet50 model weights |

---

**Assignment Completed Successfully**

*Report generated: February 2026*
