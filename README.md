This project is a deep learning framework for predicting the mechanical behavior of fiber-reinforced composites from microstructure images.

The model takes the RVE microstructure image as input and simultaneously performs:

1. Crack propagation prediction
2. Stress-strain curve prediction


## Main Functions

### 1. Microstructure Image Analysis

Input:

- Fiber composite microstructure image

The model extracts:

- Fiber morphology information
- Interface features
- Damage-related features


---

### 2. Crack Segmentation

The model predicts crack distribution from the microstructure image.

Output:

- Crack location map
- Crack propagation region


Evaluation metrics:

- Dice
- IoU
- Precision
- Recall
- F1-score


---

### 3. Stress-Strain Curve Prediction

The model predicts the complete mechanical response curve.

Output:

- Strain curve
- Stress curve


Evaluation metrics:

- R²
- MAE
- Initial stiffness
- Peak stress
- Peak strain
- Toughness


---

### 4. Bridge Feature Transfer

The Bridge module connects the crack prediction branch and mechanical prediction branch.

Function:

- Extract crack-related spatial features
- Transfer damage information
- Improve stress-strain prediction accuracy


Supported methods:

- SAP (Spatial Attention Pooling)
- GAP (Global Average Pooling)
- GMP (Global Max Pooling)


---

### 5. Multi-task Learning