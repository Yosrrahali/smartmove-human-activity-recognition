# Dataset

This project uses **Human Activity Recognition Using Smartphones** (UCI Machine Learning Repository).
The dataset is not stored in this repository because of its size.

1. Download it from https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
2. Extract the archive (if it contains `UCI HAR Dataset.zip`, extract that one too).
3. Place it so that the layout is:

```
data/raw/UCI HAR Dataset/
├── activity_labels.txt
├── features.txt
├── train/  (X_train.txt, y_train.txt, subject_train.txt)
└── test/   (X_test.txt, y_test.txt, subject_test.txt)
```

The `Inertial Signals` folders are not used.

License: CC BY 4.0. Citation: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013).
*Human Activity Recognition Using Smartphones* [Dataset]. https://doi.org/10.24432/C54S4K

The sample files `reports/app_samples*.csv` contain a few observations derived from this dataset.
