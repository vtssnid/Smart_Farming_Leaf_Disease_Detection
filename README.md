# Smart Farming Leaf Disease Detection

**Author:** Vikrant Tiwari (GitHub: vtssnid)  
**Course:** AAI-521 – Applied Computer Vision for AI  
**University of San Diego – MS Applied Artificial Intelligence**

**Refer to youtube video for presentation** - https://youtu.be/HD4IlcArzUQ 

---

## Project Overview

This repository contains my final project for AAI-521.  
The focus is on developing a Smart Farming solution that uses computer vision to detect diseases in tomato leaves.

The project implements both classical computer vision and deep learning approaches:

- **HOG + SVM baseline classifier**  
- **ResNet50 binary classifier** (Healthy vs Late Blight)  
- **ResNet50 multi-class tomato disease classifier**  
- **Grad-CAM for explainability**  
- **Farmer-facing prediction tool** with:
  - Top-3 predictions  
  - Confidence scores  
  - Uncertainty thresholding

This demonstrates the challenges of real-world agricultural AI, including dataset bias, generalization issues, and safety considerations.

---

## Repository Structure

AAI_521_Final_Project/

│

├── notebooks/

│   └── AAI_521_FinalProject.ipynb

│

├── src/

│   └── tomato_multiclass_training.py

│

├── figures/

│   ├── gradcam_examples.png

│   ├── resnet_training_curves.png

│   └── hog_svm_results.png

│

├── reports/

│   └── final_report.md

│

├── requirements.txt

├── .gitignore

└── README.md

---

## Models Included

### 1. HOG + SVM Baseline
- Uses Histogram of Oriented Gradients (HOG)  
- Linear SVM classifier  
- Approximately 96% accuracy on curated dataset  
- Serves as a classical CV baseline

### 2. ResNet50 Binary Classifier
- Transfer learning using ImageNet weights  
- Detects Healthy vs Late Blight  
- High accuracy on PlantVillage validation set  
- Demonstrates failure on real-world images due to distribution shift

### 3. ResNet50 Multi-Class Tomato Classifier
Supports all tomato leaf classes from the dataset, including:

- Tomato_healthy  
- Tomato_Late_blight  
- Tomato_Early_blight  
- Tomato_Septoria_leaf_spot  
- Tomato_Bacterial_spot  
- Tomato_Tomato_YellowLeaf_Curl_Virus  
- Tomato_Spider_mites_Two_spotted_spider_mite  
- Tomato_Target_Spot

This is the main model used in the farmer-facing prototype.

---

## Farmer-Facing Prototype

The notebook includes an interactive prediction tool with:

- Multi-class disease detection  
- Top-3 prediction ranking  
- Confidence-based uncertainty detection  
- Grad-CAM visualization to show model attention

This demonstrates a realistic and safe approach to deploying computer vision in agriculture.

---

## Dataset Instructions

The dataset is not included in this repository.

Download the dataset from Kaggle:  
https://www.kaggle.com/datasets/emmarex/plantdisease

In Google Colab, after uploading `kaggle.json`, run:

!kaggle datasets download -d emmarex/plantdisease
!unzip plantdisease.zip -d plantdisease

The notebook will automatically create:

- `plantdisease_filtered_binary`  
- `plantdisease_tomato_only`  

---

## How to Run the Notebook

1. Open Google Colab  
2. Upload and open: notebooks/VTiwari_AAI521_FinalProject.ipynb

3. Install dependencies:pip install -r requirements.txt
4. Download and extract the dataset  
5. Run all notebook cells in order:
   - EDA  
   - HOG + SVM  
   - Binary ResNet50  
   - Multi-class ResNet50  
   - Grad-CAM  
   - Farmer-facing inference tool

---

## Learning Outcomes Aligned with AAI-521

This project directly applies core modules of AAI-521:

- Classical computer vision (filters, HOG, SVM)  
- Deep learning for vision (CNNs, ResNet50, data augmentation)  
- Visual pipelines (`tf.data`, batching, preprocessing)  
- Explainable AI for vision (Grad-CAM)  
- Ethical considerations (uncertainty, dataset shift)  
- Deployment thinking (farmer-facing tool)

---

## Limitations

- PlantVillage dataset is laboratory-like; field images have different conditions  
- Binary classifier does not generalize to real-world late blight  
- Multi-class model requires more diverse, real farm data  
- Project currently supports only tomato leaves

---

## Future Enhancements

- Add hierarchical model:
  - Step 1: Crop classifier  
  - Step 2: Disease classifier  
- Use real-world farm images for training  
- Deploy using TensorFlow Lite on mobile devices  
- Integrate with IoT smart farming systems

---

## Contact

**Author:** Vikrant Tiwari  
**GitHub:** https://github.com/vtssnid  
**Email:** vtiwari@sandiego.edu
