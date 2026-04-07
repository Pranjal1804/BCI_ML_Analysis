# P300 Signal Detection: Project Overview and Model Evolution

## Executive Summary
This project focuses on the precise detection of P300 Event-Related Potentials (ERPs) in electroencephalography (EEG) data using the BNCI2014_008 dataset. The primary objective was to overcome traditional signal-to-noise ratio (SNR) challenges to achieve an accuracy exceeding 85% and an F1-score approaching 0.60. Through iterative development, we transitioned from standard convolutional neural networks to advanced Riemannian geometric ensembles. Our final evaluation proved that **Subject-Specific Geometric Models** consistently outperform generalized Cross-Subject Deep Learning models, yielding an average accuracy of **86.04%** across all 8 subjects.

## Project Evolution and Development Journey

### Phase 1: Deep Learning Baselines & Single-Subject CNNs
The initial approach centered on using Convolutional Neural Networks (CNNs) to extract features directly from raw EEG time-series data. 
*   **Initial Baseline**: A basic P300Net was implemented. While it could identify the general timing of the wave, it suffered from a high false-positive rate.
*   **EEGNet Integration**: We implemented EEGNet, the gold standard for BCI deep learning. This improved stability but highlighted the limitation of neural networks when dealing with limited, noisy trial data for a single subject.

### Phase 2: Spatial Filtering and Riemannian Geometry
Recognizing that raw EEG is too noisy for high-precision detection, we shifted our focus to **Signal Enhancement**.
*   **XDAWN Filtering**: We introduced Xdawn spatial filters to reduce the 8 recording channels into highly concentrated components that maximize the P300 signal.
*   **Manifold Learning**: We moved away from time-series classification to the **Euclidean Tangent Space of the Riemannian Manifold**. By calculating the covariance matrices of brain states, we treated the detection task as a geometric problem rather than a pattern-matching one.

### Phase 3: Cross-Subject GPU Acceleration vs. Subject-Specific Precision
In our final phase, we addressed "Data Starvation" by pooling all 33,600 trials from all 8 subjects.
*   **Cross-Subject EEGNet (GPU Accelerated)**: Using PyTorch, we trained a universal model to find generalized P300 features across different brains. While this ran incredibly fast and achieved an AUC of 0.826, the generalized nature dropped the Target F1-Score to 0.52 due to high interpersonal brain variability (skull thickness, latency shifts).
*   **The Paradigm Shift**: We concluded that the industry gold standard is **Subject-Specific Modeling**. We refactored our best single-subject geometric pipeline to loop over all 8 subjects individually, proving that tailored geometric thresholds are vastly superior.

---

## Architecture 1: Subject-Specific Riemannian Ensemble (Top Result)

This architecture represents the peak performance achieved during the project. It uses a fusion of spatial geometry and ensemble bagging, tailored to the specific brain wave timing of the individual user.

### Technical Specification
*   **Signal Processing**: Surgical band-pass filtering (1.0 - 10.0 Hz) to isolate the core P300 hump.
*   **Spatial Sync**: Uses `XdawnCovariances` (6 filters, lwf estimator) projected into Riemannian Tangent Space.
*   **Classifier**: An ensemble of 50 **Bagged Linear Discriminant Analysis (LDA)** experts using LSQR solver and automatic shrinkage. This creates an extremely stable probability boundary.
*   **Thresholding**: Precision-Recall calibrated thresholding specifically targeting the highest F1-score zero-false-positive zone.

### Final Multi-Subject Validation Performance (8 Subjects)
*   **Average AUC-ROC**:  0.848 (±0.047)
*   **Average F1-Score**: 0.586 (±0.079)
*   **Average Accuracy**: 86.04% (±3.18%)
*   **Peak Subject (Subject 8)**: AUC 0.934 | F1 0.727 | Acc 90.95%

---

## Architecture 2: XDAWN + CNN Feature Fusion (GPU Accelerated)

To push the limits of deep learning, we fused traditional spatial filtering with modern neural networks.

### Technical Specification
*   **Front-end Processing**: Signal enhancement via XDAWN to extract 4 pure P300 components from the 8 raw EEG channels.
*   **Custom CNN CNN Block**: A streamlined PyTorch CNN focusing strictly on temporal wave-shapes, as spatial mapping was already solved by XDAWN.
*   **Loss Function**: Adjusted Focal Loss to heavily penalize missing the minority "Target" class.

### Performance Results (Global 8-Subject Pool)
*   **Accuracy**: 81.52%
*   **F1-Score (Target)**: 0.52
*   **AUC-ROC**: 0.818

## Prerequisites and Dependencies

To reproduce the project results or run the notebook, you will need the following libraries:
- `mne`: For EEG data processing and analysis.
- `moabb`: Mother of All BCI Benchmarks, used to download and handle the BNCI2014_008 dataset.
- `pyriemann`: For Riemannian geometry operations (covariance matrices, tangent space projection).
- `torch`, `torchvision`: For implementing and training CNNs and EEGNet.
- `scikit-learn`: For traditional machine learning algorithms (LDA, Ensembles) and evaluation metrics.
- `numpy`, `pandas`, `matplotlib`: For data manipulation and visualization.

Install the dependencies via pip:
```bash
pip install mne torch torchvision numpy pandas matplotlib scikit-learn moabb pyriemann
```

## Project Structure

*   `p300cnn.ipynb`: The main comprehensive Jupyter Notebook containing all phases of the project, including data fetching, signal processing (XDAWN), Riemannian Geometry modeling, EEGNet training in PyTorch, and multi-subject evaluation loops.
*   `test_eegnet.py`: A standalone Python script used for testing the PyTorch `EEGNet` model architecture and verifying its flatten dimensions calculation.
*   `data/`: Directory where the BNCI2014_008 dataset downloaded by MOABB will be cached to avoid re-downloading.

## Usage

1.  **Clone the repository**.
2.  Install all the requirements listed above.
3.  **Launch the Jupyter Notebook**:
    ```bash
    jupyter notebook p300cnn.ipynb
    ```
4.  Run the cells sequentially. The notebook will automatically download the dataset (approx. 21.5MB per session) via `moabb` and cache it in the `mne_data/` format on your disk.

## Conclusion
The development lifecycle proved the most notorious rule in Brain-Computer Interfaces: **The "Average Brain" does not exist**. When dealing with low-resolution EEG (8 channels), mathematically pooling different subjects smears the decision boundary boundaries. **Subject-Specific Feature Fusion in Geometric Space** remains the undisputed king, yielding robust mid-80s accuracy and high precision across all evaluated subjects.
