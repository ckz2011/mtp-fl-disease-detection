from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Load the model
model = load_model('pneumonia_model.h5')
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# List of validation data directories
validation_data_dirs = [
    '/Users/bala.krishana/Downloads/chest_xray/chest_xray/train',
    '/Users/bala.krishana/Downloads/chest_xray/chest_xray/val',
    '/Users/bala.krishana/Downloads/dataset2',
    '/Users/bala.krishana/Downloads/dataset3',
    '/Users/bala.krishana/Downloads/dataset4',
    '/Users/bala.krishana/Downloads/dataset5'
]

# Define validation data generator
validation_datagen = ImageDataGenerator(rescale=1./255)

# Function to calculate F1 Score over multiple iterations
def calculate_f1_score(validation_dir, iterations=1):
    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary',
        shuffle=False
    )
    
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for i in range(iterations):
        print(f"Iteration {i+1}/{iterations} for {validation_dir}")
        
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

    print(f'\nAverage Precision for {validation_dir}: {avg_precision:.4f}')
    print(f'Average Recall for {validation_dir}: {avg_recall:.4f}')
    print(f'Average F1 Score for {validation_dir}: {avg_f1:.4f}')
    
    # Number of images evaluated
    num_images = len(true_labels)

    return avg_precision, avg_recall, avg_f1, num_images

# Store results
results = []

# Iterate over each validation data directory
for validation_data_dir in validation_data_dirs:
    avg_precision, avg_recall, avg_f1, num_images = calculate_f1_score(validation_data_dir, iterations=1)
    results.append({
        'Dataset': validation_data_dir,
        'Average Precision': avg_precision,
        'Average Recall': avg_recall,
        'Average F1 Score': avg_f1,
        'Number of Images': num_images
    })

# Convert results to a DataFrame and print
results_df = pd.DataFrame(results)
print(results_df)
