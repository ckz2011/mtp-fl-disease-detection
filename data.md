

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

Here is a brief description of each dataset and how you might use it to evaluate your model:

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

### Example: Using the RSNA Pneumonia Detection Challenge Dataset

Here is an example of how you can use the RSNA Pneumonia Detection Challenge dataset to evaluate your model:

1. **Download the Dataset**:
   - You can download the dataset from Kaggle.

2. **Prepare the Data**:
   - Load the images and corresponding labels.
   - Preprocess the images similar to your current dataset (e.g., rescaling).

3. **Evaluate the Model**:
   - Use the same evaluation script with the new dataset.

```python
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Load the model
model = load_model('pneumonia_model.h5')

# Define validation data generator
validation_datagen = ImageDataGenerator(rescale=1./255)
validation_data_dir = '/path_to_your_rsna_dataset/val/'

validation_generator = validation_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# Evaluate F1 Score over multiple iterations
def calculate_f1_score(iterations=10):
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for i in range(iterations):
        print(f"Iteration {i+1}/{iterations}")
        
        # Reset validation generator
        validation_generator.reset()
        
        true_labels = []
        predictions = []

        for batch in validation_generator:
            images, labels = batch
            # Get predictions for the batch
            pred = model.predict(images)
            pred = (pred > 0.5).astype('int32')  # Convert probability to binary class (0 or 1)

            true_labels.extend(labels)
            predictions.extend(pred)

            if len(true_labels) >= validation_generator.samples:
                break

        # Convert lists to numpy arrays
        true_labels = np.array(true_labels)
        predictions = np.array(predictions)

        # Calculate precision, recall, and F1 score
        precision = precision_score(true_labels, predictions)
        recall = recall_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions)

        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

        print(f'Iteration {i+1} - Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}')

    # Calculate average scores
    avg_precision = np.mean(precision_scores)
    avg_recall = np.mean(recall_scores)
    avg_f1 = np.mean(f1_scores)

    print(f'\nAverage Precision: {avg_precision:.4f}')
    print(f'Average Recall: {avg_recall:.4f}')
    print(f'Average F1 Score: {avg_f1:.4f}')

# Call the function to calculate F1 score over multiple iterations
calculate_f1_score(iterations=10)
``