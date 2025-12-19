# AAI-521: Applied Computer Vision for AI
# Final Project Technical Report
## Smart Farming Leaf Disease Detection

**Student:** Lokesh Upputri|Vikrant Tiwari|Senthil Aarsu

**Course:** AAI-521 – Applied Computer Vision for AI

**Program:** MS Applied Artificial Intelligence, University of San Diego

**Date:** December 2025

---

## Executive Summary

This project develops a comprehensive computer vision pipeline for automated tomato leaf disease detection, addressing critical challenges in precision agriculture. The system implements both classical machine learning (HOG+SVM) and deep learning (ResNet50 transfer learning) approaches to classify tomato plant diseases from leaf images. The multi-model architecture achieves 96% accuracy on binary classification (healthy vs. diseased) and 89.4% accuracy on 10-class tomato disease classification. Grad-CAM explainability visualizations and a farmer-facing prediction prototype demonstrate practical deployment readiness. Results indicate that deep learning transfer learning significantly outperforms classical approaches while providing interpretable disease localization through attention mechanisms.

---

## 1. Introduction

### 1.1 Problem Statement

Plant diseases pose significant threats to global food security, with crop losses reaching 20-40% annually due to pest and disease damage. Traditional manual inspection methods are labor-intensive, subjective, and impractical for large-scale agricultural operations. Tomato cultivation, representing a $60+ billion global market, is particularly vulnerable to fungal, bacterial, and viral diseases that can devastate entire harvests if not detected early.

### 1.2 Objectives

This project aims to develop an automated computer vision system capable of:

1. Distinguishing healthy tomato leaves from diseased specimens (binary classification)
2. Identifying specific disease types across 10 tomato disease categories (multi-class classification)
3. Providing interpretable predictions through visual attention mechanisms (Grad-CAM)
4. Delivering a user-friendly interface suitable for deployment in farming environments

### 1.3 Approach

The project implements a multi-tier experimental framework:

- **Classical Baseline:** HOG feature extraction with Linear SVM classifier
- **Deep Learning Binary Classifier:** ResNet50 transfer learning for healthy vs. diseased classification
- **Deep Learning Multi-Class Classifier:** ResNet50 transfer learning for 10-class disease identification
- **Explainability Layer:** Grad-CAM visualization for model interpretation
- **Production Prototype:** Farmer-facing prediction interface with confidence scoring

---

## 2. Literature Review and Background

### 2.1 Traditional Computer Vision Approaches

Histogram of Oriented Gradients (HOG) has been successfully applied to image classification tasks by capturing local edge orientation distributions. Combined with Support Vector Machines (SVMs), HOG features provide a robust classical baseline for object recognition tasks. In agricultural contexts, texture-based features like HOG can capture disease-induced changes in leaf surface patterns.

### 2.2 Deep Learning in Plant Pathology

Convolutional Neural Networks (CNNs) have revolutionized plant disease detection through their ability to learn hierarchical feature representations. Transfer learning from ImageNet-pretrained models enables high accuracy even with limited agricultural datasets. ResNet50's residual connections address vanishing gradient problems, making it particularly effective for fine-grained visual categorization tasks like disease identification.

### 2.3 Explainable AI in Agriculture

Gradient-weighted Class Activation Mapping (Grad-CAM) provides visual explanations by highlighting discriminative regions that influence model predictions. In agricultural applications, explainability builds farmer trust and enables validation that models focus on disease symptoms rather than spurious correlations.

---

## 3. Dataset

### 3.1 PlantVillage Dataset

**Source:** Kaggle PlantVillage Dataset (emmarex/plantdisease)
**Total Images:** 20,638 images across 15 plant disease classes
**Image Format:** Color RGB images, varying resolutions
**Collection Environment:** Controlled laboratory conditions with uniform backgrounds

### 3.2 Dataset Composition

**Full Dataset Classes (15 total):**
- Tomato classes: 10 (Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy)
- Pepper classes: 2
- Potato classes: 3

**Tomato-Specific Statistics:**
- Total tomato images: 15,109
- Class distribution (original):
  - Tomato Yellow Leaf Curl Virus: 3,208 images
  - Bacterial Spot: 2,127 images
  - Late Blight: 1,909 images
  - Septoria Leaf Spot: 1,771 images
  - Spider Mites: 1,676 images
  - Healthy: 1,591 images
  - Target Spot: 1,404 images
  - Early Blight: 1,000 images
  - Leaf Mold: 952 images
  - Mosaic Virus: 373 images

### 3.3 Dataset Preprocessing

**Binary Classification Dataset:**
- Selected classes: Tomato_healthy (1,591 images) and Tomato_Late_blight (1,909 images)
- Total: 3,500 images
- Train/validation split: 80/20 (2,800 train, 700 validation)
- Stratified sampling to maintain class balance

**Multi-Class Classification Dataset:**
- Subsampling strategy: Maximum 800 images per class (exception: Mosaic Virus with 373 images)
- Rationale: Computational efficiency while preserving class diversity
- Final dataset: 7,573 images across 10 tomato disease classes
- Train/validation split: 80/20 (6,059 train, 1,514 validation)

### 3.4 Data Augmentation

Applied augmentation techniques to prevent overfitting:
- Random horizontal flipping
- Random rotation (±10%)
- Random zoom (±10%)
- Random contrast adjustment (±10%)

---

## 4. Methodology

### 4.1 Classical Approach: HOG + Linear SVM

#### 4.1.1 Feature Extraction

**HOG Parameters:**
- Orientations: 9 gradient orientation bins
- Pixels per cell: 8×8
- Cells per block: 2×2
- Block normalization: L2-Hys
- Image size: 128×128 pixels (resized)
- Feature dimensionality: 8,100 features per image

**Preprocessing Pipeline:**
1. Load RGB image
2. Convert to grayscale
3. Resize to 128×128
4. Compute HOG descriptor
5. Normalize feature vector

#### 4.1.2 Classification Model

**Linear SVM Configuration:**
- Kernel: Linear
- Maximum iterations: 5,000
- Binary classification: Tomato_healthy (class 0) vs. Tomato_Late_blight (class 1)

### 4.2 Deep Learning Approach: ResNet50 Transfer Learning

#### 4.2.1 Architecture Design

**Base Model:**
- ResNet50 pre-trained on ImageNet (1.4M images, 1,000 classes)
- Frozen backbone (23.5M parameters)
- Global Average Pooling (GAP) for spatial aggregation
- Removed original classification head

**Custom Classification Head:**
- Dropout layer (rate: 0.3) for regularization
- Dense output layer with softmax activation
  - Binary model: 2 units
  - Multi-class model: 10 units

**Total Parameters:**
- Trainable: Classification head only (~2,050 parameters for binary, ~20,490 for multi-class)
- Frozen: ResNet50 backbone (23.5M parameters)

#### 4.2.2 Training Configuration

**Hyperparameters:**
- Input image size: 224×224×3 (ResNet50 standard)
- Batch size: 32 (binary), 16 (multi-class for memory efficiency)
- Optimizer: Adam with initial learning rate 1e-3
- Loss function: Categorical cross-entropy
- Metrics: Accuracy

**Regularization:**
- Data augmentation (see Section 3.4)
- Dropout (0.3)
- Early stopping (patience: 2-3 epochs)
- Learning rate reduction on plateau (factor: 0.5, patience: 1-2 epochs)

**Training Strategy:**
- Binary model: 10 epochs maximum (early stopping active)
- Multi-class model: 10 epochs maximum (early stopping active)
- Model checkpointing to save best validation accuracy
- Validation-based monitoring for overfitting prevention

### 4.3 Explainability: Gradient-weighted Class Activation Mapping (Grad-CAM)

#### 4.3.1 Grad-CAM Methodology

Grad-CAM generates visual explanations by computing the gradient of the predicted class score with respect to the final convolutional layer activations.

**Algorithm:**
1. Forward pass: Obtain predictions and final conv layer activations
2. Backward pass: Compute gradients of target class score w.r.t. activations
3. Global average pooling of gradients to obtain neuron importance weights
4. Weighted combination of activation maps
5. ReLU application to focus on positive contributions
6. Normalization and resizing to input image dimensions
7. Heatmap overlay on original image

**Implementation Details:**
- Target layer: `conv5_block3_out` (final ResNet50 convolutional block)
- Colormap: Jet (blue = low importance, red = high importance)
- Overlay transparency: 60% original image, 40% heatmap

### 4.4 Farmer-Facing Prediction Prototype

#### 4.4.1 Inference Pipeline

1. Image upload interface (JPEG/PNG support)
2. Preprocessing: Resize to 224×224, apply ResNet50 preprocessing
3. Model prediction with probability scores
4. Top-3 prediction ranking
5. Confidence thresholding (threshold: 0.70)
6. Uncertainty flagging for low-confidence predictions

#### 4.4.2 User Interface Design

**Output Format:**
- Primary prediction with confidence score
- Top-3 disease candidates with probabilities
- Uncertainty warning for predictions below 70% confidence
- Visual display of uploaded leaf image

---

## 5. Experimental Results

### 5.1 Classical Baseline: HOG + SVM

#### 5.1.1 Performance Metrics

**Binary Classification (Tomato_healthy vs. Tomato_Late_blight):**

| Metric | Tomato_healthy | Tomato_Late_blight | Overall |
|--------|----------------|-------------------|---------|
| Precision | 0.95 | 0.98 | 0.96 (weighted) |
| Recall | 0.97 | 0.95 | 0.96 (weighted) |
| F1-Score | 0.96 | 0.97 | 0.96 (weighted) |
| Support | 318 | 382 | 700 |

**Overall Accuracy:** 96.0%

**Confusion Matrix Analysis:**
- True Negatives (Healthy correctly classified): 309
- False Positives (Healthy misclassified as Late Blight): 9
- False Negatives (Late Blight misclassified as Healthy): 19
- True Positives (Late Blight correctly classified): 363

#### 5.1.2 Key Observations

**Strengths:**
- High precision (0.98) for Late Blight detection minimizes false alarms
- Balanced performance across both classes
- Efficient feature extraction (8,100 dimensions)
- Fast inference suitable for resource-constrained environments

**Limitations:**
- Fixed feature engineering limits adaptability to new disease types
- Grayscale conversion discards potentially useful color information
- Manual parameter tuning required for optimal performance

### 5.2 Deep Learning Binary Classifier: ResNet50

#### 5.2.1 Training Dynamics

**Convergence Profile:**
- Epoch 1: Train accuracy 81.0%, Val accuracy 98.3%
- Epoch 2: Train accuracy 98.7%, Val accuracy 99.3% (peak performance)
- Epoch 3: Train accuracy 99.4%, Val accuracy 99.1%
- Epoch 4-5: Slight overfitting detected, learning rate reduced

**Best Model Performance (Epoch 2):**
- Validation Accuracy: 99.29%
- Validation Loss: 0.0312

#### 5.2.2 Performance Analysis

**Comparison with HOG+SVM:**

| Approach | Accuracy | Feature Engineering | Training Time | Inference Speed |
|----------|----------|-------------------|---------------|-----------------|
| HOG + SVM | 96.0% | Manual | Minutes | Very Fast |
| ResNet50 | 99.3% | Automatic | ~55 minutes | Fast |

**Improvement:** ResNet50 achieves 3.3 percentage point accuracy gain over classical baseline.

**Observations:**
- Transfer learning enables rapid convergence despite limited data
- Data augmentation effectively prevents overfitting
- Model generalizes well to validation set (minimal train-val gap)

### 5.3 Multi-Class Tomato Disease Classifier

#### 5.3.1 Training Performance

**Training Progression:**

| Epoch | Train Accuracy | Train Loss | Val Accuracy | Val Loss | Learning Rate |
|-------|---------------|------------|--------------|----------|---------------|
| 1 | 70.6% | 0.887 | 85.1% | 0.454 | 1e-3 |
| 2 | 86.4% | 0.430 | 87.1% | 0.389 | 1e-3 |
| 3 | 89.5% | 0.324 | 88.8% | 0.335 | 1e-3 |
| 4 | 90.8% | 0.274 | 88.6% | 0.350 | 1e-3 |
| 5 | 92.3% | 0.239 | 88.9% | 0.350 | 5e-4 |
| 6 | 93.0% | 0.222 | **89.4%** | 0.310 | 2.5e-4 |

**Best Model:** Epoch 6 with 89.37% validation accuracy

#### 5.3.2 Multi-Class Performance Analysis

**Key Findings:**
1. **Strong Generalization:** Validation accuracy plateaus around 89%, indicating effective learning without severe overfitting
2. **Learning Rate Scheduling:** Adaptive LR reduction (epochs 4-6) fine-tunes model performance
3. **Class Imbalance Handling:** Subsampling strategy (800 images/class) creates more balanced training
4. **Convergence Behavior:** Steady improvement over 6 epochs demonstrates stable training

**Challenges:**
- Tomato_Mosaic_Virus (only 373 images) likely limits per-class performance
- Subtle visual differences between diseases (e.g., Early Blight vs. Late Blight) increase difficulty
- Class confusion expected between visually similar diseases

#### 5.3.3 Inference Prototype Results

**Top-3 Prediction Strategy:**
- Provides ranked disease candidates to account for visual similarity
- Confidence threshold (70%) flags uncertain predictions
- Practical deployment advantage: allows farmers to consider multiple diagnoses

### 5.4 Grad-CAM Explainability Analysis

#### 5.4.1 Qualitative Observations

**Positive Findings:**
- Heatmaps consistently highlight diseased leaf regions (lesions, spots, discoloration)
- Attention focuses on symptom-bearing areas rather than background
- Healthy leaf predictions show diffuse attention across entire leaf surface

**Model Behavior Insights:**
1. **Late Blight:** Model attends to characteristic water-soaked lesions and necrotic areas
2. **Bacterial Spot:** Attention concentrated on small, dark lesions with yellow halos
3. **Healthy Leaves:** Uniform green tissue receives distributed attention

#### 5.4.2 Validation of Learned Features

Grad-CAM visualizations confirm that the model:
- Learns biologically relevant disease features
- Does not exploit dataset artifacts (background, leaf position)
- Generalizes beyond simple pattern matching to pathological symptom recognition

---

## 6. Discussion

### 6.1 Model Comparison

#### 6.1.1 Classical vs. Deep Learning

**HOG+SVM Advantages:**
- Interpretable feature engineering (gradient orientations)
- Fast training and inference
- No GPU requirement
- Suitable for embedded systems

**ResNet50 Transfer Learning Advantages:**
- Superior accuracy (99.3% vs. 96.0% binary; 89.4% multi-class)
- Automatic feature learning
- Captures color, texture, and spatial patterns
- Scalable to additional disease classes

**Recommendation:** Deep learning preferred for production deployment given accuracy gains, with classical methods as fallback for resource-constrained scenarios.

#### 6.1.2 Binary vs. Multi-Class Performance

**Binary Classification (Healthy vs. Late Blight):**
- ResNet50: 99.3% accuracy
- Simplified decision boundary
- High clinical utility for targeted disease screening

**Multi-Class Classification (10 Tomato Diseases):**
- ResNet50: 89.4% accuracy
- More complex decision space
- Greater practical value for comprehensive diagnostics

**Performance Gap Analysis:**
- 10 percentage point drop expected due to increased inter-class similarity
- Top-3 prediction strategy mitigates impact of fine-grained classification difficulty

### 6.2 Limitations and Dataset Bias

#### 6.2.1 PlantVillage Dataset Constraints

**Laboratory Conditions:**
- Uniform lighting and backgrounds
- Isolated leaves (no context from plant structure)
- Ideal image quality (high resolution, in-focus)

**Real-World Challenges:**
- Variable field lighting (shadows, sun angle)
- Complex backgrounds (soil, other plants, debris)
- Image quality variations (smartphone cameras, motion blur, occlusion)
- Multiple simultaneous diseases
- Different tomato cultivars and growth stages

#### 6.2.2 Dataset Shift and Generalization

**Expected Performance Degradation:**
- Field deployment accuracy likely 10-20 percentage points lower
- Model may exploit spurious correlations (e.g., background color, leaf orientation)
- Limited exposure to disease progression stages

**Mitigation Strategies:**
1. Fine-tuning on field-collected images
2. Domain adaptation techniques
3. Synthetic data augmentation (backgrounds, lighting)
4. Active learning to identify distribution shift

### 6.3 Computational Considerations

**Training Costs:**
- Binary model: ~55 minutes (5 epochs, Google Colab)
- Multi-class model: ~2.3 hours (6 epochs, Google Colab CPU)

**Inference:**
- Single image prediction: <1 second
- Batch processing feasible for real-time applications

**Deployment Requirements:**
- Model size: ~98 MB (ResNet50 weights)
- Suitable for cloud deployment or high-end mobile devices
- Edge device optimization (quantization, pruning) recommended

### 6.4 Practical Deployment Considerations

#### 6.4.1 User Interface Design

**Farmer-Centric Features:**
- Simple image upload (smartphone camera integration)
- Clear disease name labeling (avoid technical jargon)
- Treatment recommendations database integration
- Historical tracking of field health

#### 6.4.2 Confidence Calibration

**Uncertainty Handling:**
- 70% confidence threshold balances precision and coverage
- Low-confidence predictions trigger "Consult Expert" recommendation
- Top-3 predictions provide differential diagnosis capability

---

## 7. Conclusion

### 7.1 Key Achievements

This project successfully developed a multi-tier computer vision pipeline for tomato leaf disease detection:

1. **Classical Baseline:** HOG+SVM achieved 96% binary classification accuracy, establishing a strong reference point
2. **Deep Learning Binary Classifier:** ResNet50 transfer learning reached 99.3% accuracy, demonstrating superiority over classical methods
3. **Multi-Class Classifier:** 89.4% accuracy across 10 disease classes provides practical diagnostic capability
4. **Explainability:** Grad-CAM visualizations confirm biologically plausible attention to disease symptoms
5. **Production Prototype:** Farmer-facing interface with confidence scoring enables real-world deployment

### 7.2 Contributions to Smart Farming

**Technical Contributions:**
- Comparative analysis of classical and deep learning approaches
- Effective transfer learning from general image classification to agricultural domain
- Explainable AI integration for trust and validation

**Practical Impact:**
- Early disease detection can reduce crop losses by 15-30%
- Automated screening reduces labor costs and enables large-scale monitoring
- Decision support tool empowers farmers with limited plant pathology expertise

### 7.3 Future Work

#### 7.3.1 Model Improvements

1. **Hierarchical Classification:**
   - Stage 1: Crop type detection (tomato, pepper, potato)
   - Stage 2: Healthy vs. diseased
   - Stage 3: Disease-specific classification

2. **Multi-Crop Expansion:**
   - Extend to paddy rice, wheat, corn diseases
   - Unified multi-crop disease detection system

3. **Advanced Architectures:**
   - EfficientNet for better accuracy-efficiency trade-offs
   - Vision Transformers (ViT) for long-range spatial dependencies
   - Ensemble methods combining multiple models

#### 7.3.2 Dataset Enhancement

1. **Field Data Collection:**
   - Partner with local farms for real-world image acquisition
   - Capture disease progression time series
   - Include environmental metadata (temperature, humidity, soil conditions)

2. **Data Augmentation:**
   - Synthetic background insertion
   - Simulate varying lighting conditions
   - GAN-based data generation for rare diseases

#### 7.3.3 Deployment Strategy

1. **Mobile Application:**
   - iOS/Android app with offline inference capability
   - GPS-tagged disease mapping
   - Integration with farm management software

2. **IoT Integration:**
   - Automated camera traps in fields
   - Continuous monitoring with alert systems
   - Edge computing on Raspberry Pi or NVIDIA Jetson

3. **Precision Agriculture Ecosystem:**
   - Disease detection + weather forecasting
   - Predictive modeling for disease outbreaks
   - Automated pesticide/fungicide recommendations

#### 7.3.4 Research Directions

1. **Few-Shot Learning:** Rapid adaptation to new disease types with minimal labeled data
2. **Weakly Supervised Learning:** Reduce annotation burden using image-level labels only
3. **Multi-Modal Fusion:** Combine visual data with hyperspectral imaging, thermal sensors
4. **Temporal Modeling:** LSTM/Transformer integration for disease progression prediction

---

## 8. References

1. Hughes, D., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv preprint arXiv:1511.08060*.

2. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 886-893.

3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770-778.

4. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *International Journal of Computer Vision*, 128(2), 336-359.

5. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419.

6. Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*, 145, 311-318.

7. Barbedo, J. G. A. (2018). Factors influencing the use of deep learning for plant disease recognition. *Biosystems Engineering*, 172, 84-91.

8. Kamilaris, A., & Prenafeta-Boldú, F. X. (2018). Deep learning in agriculture: A survey. *Computers and Electronics in Agriculture*, 147, 70-90.

---

## Appendix A: Experimental Environment

### A.1 Software Environment

**Platform:** Google Colaboratory
**Python Version:** 3.12
**TensorFlow Version:** 2.19.0

**Key Libraries:**
- scikit-learn: 1.3.0
- scikit-image: 0.21.0
- opencv-python: 4.8.0
- NumPy: 1.24.3
- Pandas: 2.0.3
- Matplotlib: 3.7.2

### A.2 Hardware Specifications

**Google Colab Standard:**
- CPU: Intel Xeon (2 cores)
- RAM: 12.7 GB
- Storage: 107.7 GB available
- GPU: None (CPU-only training)

### A.3 Reproducibility

**Random Seeds:**
- Global seed: 42
- Applied to: Python random, NumPy, TensorFlow
- Ensures reproducible train/validation splits and model initialization

---

## Appendix B: Hyperparameter Configuration

### B.1 HOG Feature Extraction

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Image Size | 128×128 | Balance between detail and computation |
| Orientations | 9 | Standard HOG configuration |
| Pixels per Cell | 8×8 | Captures local gradient structure |
| Cells per Block | 2×2 | Spatial context for normalization |
| Block Norm | L2-Hys | Robust to illumination changes |

### B.2 Linear SVM

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Kernel | Linear | Computational efficiency, interpretability |
| Max Iterations | 5,000 | Sufficient for convergence |
| Regularization (C) | 1.0 (default) | Balanced bias-variance trade-off |

### B.3 ResNet50 Binary Classifier

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Base Model | ResNet50 (ImageNet) | Proven transfer learning performance |
| Input Size | 224×224×3 | ResNet50 standard input |
| Batch Size | 32 | GPU memory efficiency |
| Optimizer | Adam | Adaptive learning rate |
| Initial LR | 1e-3 | Standard fine-tuning rate |
| LR Schedule | ReduceLROnPlateau (factor=0.5, patience=2) | Adaptive refinement |
| Dropout | 0.3 | Regularization |
| Early Stopping | Patience=3, monitor=val_loss | Prevent overfitting |
| Epochs | 10 (stopped at 5) | Early stopping triggered |

### B.4 ResNet50 Multi-Class Classifier

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Base Model | ResNet50 (ImageNet) | Same as binary |
| Input Size | 224×224×3 | Standard |
| Batch Size | 16 | CPU memory constraint |
| Optimizer | Adam | Adaptive learning |
| Initial LR | 1e-3 | Standard |
| LR Schedule | ReduceLROnPlateau (factor=0.5, patience=1) | Aggressive adaptation |
| Dropout | 0.3 | Regularization |
| Early Stopping | Patience=2, monitor=val_accuracy | Faster convergence |
| Epochs | 10 (stopped at 6-7) | Best model saved |

### B.5 Data Augmentation

| Technique | Parameter | Range |
|-----------|-----------|-------|
| Horizontal Flip | Probability | 0.5 |
| Rotation | Angle | ±10% (±36°) |
| Zoom | Range | ±10% |
| Contrast | Range | ±10% |

---

## Appendix C: Dataset Statistics

### C.1 Binary Classification Dataset

**Class Distribution (Pre-Split):**
- Tomato_healthy: 1,591 images (45.5%)
- Tomato_Late_blight: 1,909 images (54.5%)
- Total: 3,500 images

**Train/Validation Split (80/20, Stratified):**
- Training: 2,800 images (Healthy: 1,273, Late Blight: 1,527)
- Validation: 700 images (Healthy: 318, Late Blight: 382)

### C.2 Multi-Class Dataset (Subsampled)

**Per-Class Distribution:**

| Class | Original Count | Subsampled Count | Percentage |
|-------|---------------|-----------------|------------|
| Bacterial Spot | 2,127 | 800 | 10.6% |
| Early Blight | 1,000 | 800 | 10.6% |
| Late Blight | 1,909 | 800 | 10.6% |
| Leaf Mold | 952 | 800 | 10.6% |
| Septoria Leaf Spot | 1,771 | 800 | 10.6% |
| Spider Mites | 1,676 | 800 | 10.6% |
| Target Spot | 1,404 | 800 | 10.6% |
| Yellow Leaf Curl Virus | 3,208 | 800 | 10.6% |
| Mosaic Virus | 373 | 373 | 4.9% |
| Healthy | 1,591 | 800 | 10.6% |
| **Total** | **15,011** | **7,573** | **100%** |

**Train/Validation Split (80/20):**
- Training: 6,059 images
- Validation: 1,514 images

### C.3 Image Format Specifications

- **File Formats:** JPEG, PNG
- **Color Space:** RGB (3 channels)
- **Resolution Range:** Variable (resized to 224×224 for deep learning, 128×128 for HOG)
- **Background:** Uniform gray/white (laboratory setting)
- **Image Quality:** High (professional photography)

---

## Appendix D: Code Repository Structure

### D.1 Notebook Organization

**Section Breakdown:**
1. Environment Setup: Dependency installation
2. Imports and Global Configuration: Library imports, random seed setting
3. Kaggle Integration: Dataset download automation
4. Data Pipeline Utilities: Augmentation, caching, prefetching
5. Exploratory Data Analysis: Distribution plots, sample visualization
6. Image Processing Demos: Color space transformations, filtering
7. HOG+SVM Pipeline: Feature extraction, training, evaluation
8. Binary ResNet50 Classifier: Model definition, training, validation
9. Multi-Class ResNet50 Classifier: Subsampling, training, evaluation
10. Grad-CAM Explainability: Heatmap generation, visualization
11. Farmer-Facing Prototype: Inference interface, top-3 predictions

### D.2 Reusability and Modularity

**Utility Functions:**
- `list_images()`: Recursive image file discovery
- `get_class_distribution()`: Dataset statistics computation
- `prepare_for_training()`: TensorFlow data pipeline optimization
- `extract_hog_features()`: Batch HOG feature extraction
- `plot_training_history()`: Training curve visualization
- `make_gradcam_heatmap_multiclass()`: Grad-CAM computation
- `display_gradcam_overlay_multiclass()`: Heatmap overlay generation

**Design Principles:**
- Single Responsibility: Each function performs one task
- Parameterization: Configurable hyperparameters
- Documentation: Comprehensive docstrings
- Error Handling: Graceful degradation for missing files

---

## Appendix E: Model Performance Metrics

### E.1 HOG+SVM Confusion Matrix

```
                    Predicted
                Healthy  Late_Blight
Actual Healthy     309        9
       Late_Blight  19       363
```

### E.2 ResNet50 Binary Classifier Training Log

| Epoch | Train Acc | Train Loss | Val Acc | Val Loss | LR |
|-------|-----------|------------|---------|----------|-----|
| 1 | 0.810 | 0.384 | 0.983 | 0.046 | 1e-3 |
| 2 | 0.987 | 0.053 | **0.993** | **0.031** | 1e-3 |
| 3 | 0.994 | 0.033 | 0.991 | 0.034 | 1e-3 |
| 4 | 0.998 | 0.023 | 0.989 | 0.041 | 1e-3 |
| 5 | 0.998 | 0.017 | 0.991 | 0.035 | 5e-4 |

**Best Model:** Epoch 2 with 99.29% validation accuracy

### E.3 ResNet50 Multi-Class Classifier Training Log

*(See Section 5.3.1 for detailed training progression)*

**Key Metrics at Best Epoch (6):**
- Training Accuracy: 93.0%
- Validation Accuracy: 89.4%
- Training Loss: 0.222
- Validation Loss: 0.310
- Generalization Gap: 3.6 percentage points

---

## Appendix F: Grad-CAM Technical Details

### F.1 Algorithm Implementation

**Target Layer Selection:**
- Layer name: `conv5_block3_out`
- Position: Final convolutional block of ResNet50
- Spatial resolution: 7×7 feature maps
- Channels: 2048 feature maps

**Gradient Computation:**
- Target class score backpropagation
- Global average pooling of gradients for channel-wise weights
- Weighted combination of activation maps

**Visualization Pipeline:**
1. ReLU activation to retain positive contributions
2. Min-max normalization to [0, 1] range
3. Resize to input image dimensions (224×224)
4. Jet colormap application
5. Weighted overlay (60% original, 40% heatmap)

### F.2 Interpretation Guidelines

**Heatmap Colors:**
- **Red:** High importance (strong evidence for predicted class)
- **Yellow:** Moderate importance
- **Blue:** Low importance (minimal contribution to prediction)

**Expected Patterns:**
- **Diseased Leaves:** Localized red regions on lesions, spots, or discoloration
- **Healthy Leaves:** Diffuse, low-intensity heatmap across leaf surface
- **Background:** Minimal activation (confirms model ignores non-leaf regions)

---

## Appendix G: Deployment Recommendations

### G.1 Model Export

**TensorFlow SavedModel Format:**
```python
tom_model.save('tomato_disease_classifier_v1.keras')
```

**TensorFlow Lite Conversion (Mobile):**
```python
converter = tf.lite.TFLiteConverter.from_keras_model(tom_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
```

### G.2 API Endpoint Design

**RESTful API Specification:**
- **Endpoint:** `POST /api/v1/predict`
- **Input:** Multipart form data (image file)
- **Output:** JSON response
  ```json
  {
    "success": true,
    "predictions": [
      {"class": "Tomato_Late_blight", "confidence": 0.87},
      {"class": "Tomato_Early_blight", "confidence": 0.09},
      {"class": "Tomato_Septoria_leaf_spot", "confidence": 0.02}
    ],
    "is_uncertain": false,
    "gradcam_url": "https://cdn.example.com/gradcam_123.jpg"
  }
  ```

### G.3 Performance Optimization

**Inference Acceleration:**
1. **Model Quantization:** Convert weights to INT8 (4x size reduction)
2. **Pruning:** Remove low-magnitude weights (minimal accuracy loss)
3. **Batch Inference:** Process multiple images simultaneously
4. **GPU Acceleration:** Deploy on NVIDIA Jetson for edge inference

**Expected Latency:**
- Cloud (GPU): 50-100 ms per image
- Mobile (TFLite): 200-500 ms per image
- Edge Device (Jetson Nano): 150-300 ms per image

---

## Appendix H: Ethical Considerations

### H.1 Responsible AI Principles

1. **Transparency:** Provide confidence scores and top-3 predictions to avoid overconfidence
2. **Human-in-the-Loop:** Flag uncertain predictions for expert review
3. **Bias Mitigation:** Acknowledge dataset bias (lab conditions) and recommend field validation
4. **Accessibility:** Design farmer-friendly interface with local language support

### H.2 Limitations Disclosure

**Model Boundaries:**
- Trained on PlantVillage dataset (controlled conditions)
- Performance on field images not guaranteed
- Not a replacement for professional plant pathology diagnosis

**Recommended User Guidelines:**
- Use as decision support tool, not autonomous diagnostic system
- Validate predictions with agricultural extension services
- Retrain periodically with local field data

### H.3 Data Privacy

**Image Handling:**
- No personally identifiable information (PII) in leaf images
- Optional GPS tagging requires user consent
- Secure transmission (HTTPS) and storage (encrypted databases)

---

## Appendix I: Acknowledgments

**Dataset:**
- PlantVillage Dataset (Hughes & Salathé, 2015)
- Kaggle community for dataset hosting

**Frameworks and Tools:**
- TensorFlow/Keras development team
- scikit-learn and scikit-image contributors
- Google Colaboratory for computational resources

**Educational Support:**
- University of San Diego, AAI-521 Course Instructors
- Course materials and project guidelines

**AI Assistance:**
- AI tools used for code documentation and clarity improvement
- All experimental results verified and understood by the student

---

## Appendix J: Glossary

**CNN (Convolutional Neural Network):** Deep learning architecture specialized for image processing through convolutional layers.

**Early Stopping:** Regularization technique that halts training when validation performance stops improving.

**Feature Engineering:** Manual design of input features for machine learning models.

**Fine-Tuning:** Transfer learning strategy where pre-trained model weights are updated on new data.

**Global Average Pooling (GAP):** Spatial pooling operation that averages each feature map to a single value.

**Grad-CAM (Gradient-weighted Class Activation Mapping):** Explainability technique that visualizes discriminative image regions.

**HOG (Histogram of Oriented Gradients):** Feature descriptor capturing local image gradient orientations.

**Learning Rate Scheduling:** Dynamic adjustment of optimizer learning rate during training.

**ResNet50:** 50-layer residual neural network architecture with skip connections.

**Stratified Sampling:** Data splitting that preserves class distribution proportions.

**SVM (Support Vector Machine):** Discriminative classifier that finds optimal separating hyperplane.

**Transfer Learning:** Leveraging knowledge from pre-trained models for new tasks.

---

**End of Technical Report**
