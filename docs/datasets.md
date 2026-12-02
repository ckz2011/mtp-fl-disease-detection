# Candidate evaluation datasets

Public chest X-ray datasets that can be used to test how well the model generalises beyond its training data. Each must be arranged into `NORMAL/` and `PNEUMONIA/` sub-folders before running `scripts/evaluate.py`.
1. **ChestX-ray14**:
   - This dataset is provided by the National Institutes of Health (NIH) and contains over 112,000 X-ray images with 14 different disease labels.
   - [Link to Dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC)

2. **CheXpert**:
   - CheXpert is a large dataset with over 224,000 chest radiographs of 65,000 patients. The dataset is labeled for 14 observations as well.
   - [Link to Dataset](https://stanfordmlgroup.github.io/competitions/chexpert/)

3. **MIMIC-CXR**:
   - This is part of the MIMIC-III dataset, containing de-identified chest radiographs associated with MIMIC-III patient data.
   - [Link to Dataset](https://physionet.org/content/mimic-cxr/2.0.0/)

4. **RSNA Pneumonia Detection Challenge**:
   - This dataset was used for a Kaggle competition and contains chest X-ray images with pneumonia annotations.
   - [Link to Dataset](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge)

5. **COVIDx**:
   - Although primarily focused on COVID-19, this dataset contains chest X-ray images that include pneumonia cases.
   - [Link to Dataset](https://github.com/lindawangg/COVID-Net)

## Notes on each dataset

### 1. ChestX-ray14

This dataset contains images from over 30,000 unique patients. It's a comprehensive dataset that includes a variety of diseases, making it useful for evaluating general performance on chest X-rays.

### 2. CheXpert

CheXpert is known for its large size and detailed labeling. It also provides uncertainty labels, which can be useful for more advanced modeling techniques.

### 3. MIMIC-CXR

MIMIC-CXR is integrated with the broader MIMIC-III clinical dataset, allowing for more detailed studies that combine imaging data with clinical data.

### 4. RSNA Pneumonia Detection Challenge

This dataset specifically targets pneumonia detection, making it a great choice for directly comparing your model's performance against pneumonia-specific tasks.

### 5. COVIDx

COVIDx focuses on COVID-19 but also includes pneumonia and normal cases. It can be useful for models designed to differentiate between COVID-19 and other types of pneumonia.


## Evaluating on one of them

```bash
python scripts/evaluate.py --model models/pneumonia_model.keras data/rsna/val --out results/rsna.csv
```
