# Pneumonia Detection Using Deep Learning and PyTorch

## Overview

This project explores deep learning approaches for binary classification of chest X-ray images into two categories: **Normal** and **Pneumonia**.

Three neural network architectures were implemented, trained, and evaluated using PyTorch:

- Multi-Layer Perceptron (MLP)
- Convolutional Neural Network (CNN)
- ResNet18

The main objective is to compare these architectures and evaluate their performance on the PneumoniaMNIST dataset.

## Dataset

- **Dataset:** PneumoniaMNIST
- **Image type:** Grayscale chest X-ray images
- **Image size:** 28 × 28 pixels
- **Number of classes:** 2
  - `0`: Normal
  - `1`: Pneumonia
- **Training images:** 4,708
- **Validation images:** 524
- **Test images:** 624

## Project Structure

```text
Pneumonia-Classification/
├── mlp/
│   ├── 01_explore_dataset.py
│   ├── 02_visualize_data.py
│   ├── 03_prepare_data.py
│   ├── mlp_model.py
│   ├── train_mlp.py
│   ├── test_mlp.py
│   └── best_mlp_model.pth
├── cnn/
│   ├── cnn_model.py
│   ├── train_cnn.py
│   ├── test_cnn.py
│   └── best_cnn_model.pth
├── resnet/
│   ├── resnet_model.py
│   ├── train_resnet.py
│   ├── test_resnet.py
│   └── best_resnet_model.pth
├── results/
│   ├── compare_models.py
│   ├── compare_confusion_matrices.py
│   ├── model_comparison.md
│   ├── model_comparison.png
│   └── confusion_matrices.png
├── .gitignore
├── requirements.txt
└── README.md
```

## Models

### 1. Multi-Layer Perceptron (MLP)

A fully connected neural network used as a baseline for image classification.

### 2. Convolutional Neural Network (CNN)

A CNN that uses convolutional and pooling layers to extract spatial features from images.

### 3. ResNet18

A residual neural network adapted to accept grayscale images and perform binary classification.

## Evaluation Metrics

The models were evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Results

### Test Set Performance

| Metric | MLP | CNN | ResNet18 |
|---|---:|---:|---:|
| Test Accuracy | 84.29% | 86.22% | **86.54%** |
| Weighted Precision | 0.86 | 0.88 | 0.88 |
| Weighted Recall | 0.84 | 0.86 | **0.87** |
| Weighted F1-score | 0.83 | 0.86 | 0.86 |

### Best Validation Accuracy

| Model | Best Validation Accuracy |
|---|---:|
| MLP | 95.42% |
| CNN | 96.76% |
| ResNet18 | **97.33%** |

### Conclusion

ResNet18 achieved the highest test accuracy (86.54%) and best validation accuracy (97.33%) among the three models.

CNN achieved a test accuracy of 86.22%, showing performance close to ResNet18.

All three models achieved high recall for the Pneumonia class (0.98), while recall for the Normal class was lower. This indicates that distinguishing Normal images remains a challenge for these models.

## Visual Results

### Model Performance Comparison

![Model Performance Comparison](results/model_comparison.png)

### Confusion Matrices

![Confusion Matrices](results/confusion_matrices.png)

## Technologies Used

- Python
- PyTorch
- Torchvision
- MedMNIST
- NumPy
- Matplotlib
- Scikit-learn

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Donyadev/Pneumonia-Classification.git
cd Pneumonia-Classification
```

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Run the training scripts:

```bash
python mlp/train_mlp.py
python cnn/train_cnn.py
python resnet/train_resnet.py
```

4. Run the testing scripts:

```bash
python mlp/test_mlp.py
python cnn/test_cnn.py
python resnet/test_resnet.py
```

5. Generate the comparison plots:

```bash
python results/compare_models.py
python results/compare_confusion_matrices.py
```

The PneumoniaMNIST dataset is loaded through the MedMNIST package.

## Limitations

- PneumoniaMNIST contains low-resolution 28 × 28 pixel images.
- The models were developed and evaluated for educational and experimental purposes.
- The results do not establish clinical reliability or demonstrate suitability for real-world medical use.

## Disclaimer

This project is intended for educational and research purposes only. It is not designed or validated for clinical diagnosis or medical decision-making.

## Author

**Donya Hamidi**

GitHub: [@Donyadev](https://github.com/Donyadev)