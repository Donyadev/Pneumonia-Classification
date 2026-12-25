
# Model Performance Comparison

## Dataset
PneumoniaMNIST - Binary Classification

Classes: Normal and Pneumonia

## Results

| Metric | MLP | CNN | ResNet18 |
|---|---:|---:|---:|
| Test Accuracy | 84.29% | 86.22% | 86.54% |
| Weighted Precision | 0.86 | 0.88 | 0.88 |
| Weighted Recall | 0.84 | 0.86 | 0.87 |
| Weighted F1-score | 0.83 | 0.86 | 0.86 |

## Best Validation Accuracy

- MLP: 95.42%
- CNN: 96.76%
- ResNet18: 97.33%

## Confusion Matrices

### MLP
```text
[[142  92]
 [  6 384]]
```

### CNN
```text
[[154  80]
 [  6 384]]
```

### ResNet18
```text
[[159  75]
 [  9 381]]
```

## Conclusion

ResNet18 achieved the highest test accuracy
(86.54%) and best validation accuracy (97.33%)
among the three models.

CNN and ResNet18 achieved the same
rounded weighted F1-score (0.86).

All three models achieved high recall
for the Pneumonia class (0.98).

However, recall for the Normal class
was lower across all models.

These results are for educational purposes
and are not intended for clinical diagnosis.
