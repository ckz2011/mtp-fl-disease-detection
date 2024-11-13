from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
from PIL import Image
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
import h5py
import numpy as np

app = Flask(__name__)

def create_pneumonia_model(input_shape):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dropout(0.5),
        Dense(512, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    return model

def create_transfer_learning_model(input_shape):
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)

    for layer in base_model.layers:
        layer.trainable = False

    model = Sequential([
        base_model,
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

model_input_shape = (224, 224, 3)  # Assuming images are resized to 224x224 pixels
pneumonia_model = create_transfer_learning_model(model_input_shape)

# Load the pre-trained model if it exists
if os.path.exists('dummy/pneumonia_model.h5'):
    pneumonia_model = load_model('dummy/pneumonia_model.h5')

# Data Augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(rescale=1./255)

train_data_dir = '/Users/bala.krishana/Downloads/Data/chest_xray/chest_xray/train/'
validation_data_dir = '/Users/bala.krishana/Downloads/Data/chest_xray/chest_xray/val/'

train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

validation_generator = validation_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# Check if model needs training
if not os.path.exists('dummy/pneumonia_model.h5'):
    pneumonia_model.compile(optimizer=Adam(learning_rate=1e-4), loss='binary_crossentropy', metrics=['accuracy'])

    # Train the model
    history = pneumonia_model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // validation_generator.batch_size,
        epochs=5
    )

    # Save the trained model
    pneumonia_model.save('dummy/pneumonia_model.h5')

def preprocess_image(image_path):
    img = Image.open(image_path)
    img = img.resize((224, 224))
    if img.mode == 'RGBA':
        img = img.convert('RGB')
    img_array = np.array(img)
    if img_array.shape[-1] != 3:
        img_array = np.stack((img_array,) * 3, axis=-1)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        filename = secure_filename(file.filename)
        img_path = os.path.join('images/', filename)

        # Create the images directory if it doesn't exist
        if not os.path.exists('images'):
            os.makedirs('images')

        file.save(img_path)

        allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}
        if '.' not in filename or filename.split('.')[-1].lower() not in allowed_extensions:
            os.remove(img_path)
            return jsonify({'error': 'Unsupported file format'}), 403

        try:
            img = preprocess_image(img_path)
        except Exception as e:
            os.remove(img_path)
            return jsonify({'error': 'Invalid image: ' + str(e)}), 403

        try:
            prediction = pneumonia_model.predict(img)[0][0]
            confidence = round(prediction * 100, 2)
            result = 'Pneumonia Detected' if prediction > 0.5 else 'No Pneumonia Detected'
        except Exception as e:
            os.remove(img_path)
            return jsonify({'error': 'Error in prediction: ' + str(e)}), 403

        os.remove(img_path)
        return jsonify({'result': result, 'confidence': confidence}), 200

@app.route('/update_weights', methods=['POST'])
def update_model_weights():
    data = request.get_json()  # Get JSON data from the request body
    
    if not data or 'weights_path' not in data:
        return jsonify({'error': 'Incomplete data. Please provide the path to the new model weights.'}), 400
    
    # For simplicity, we are assuming 'weights_path' is a key with model weights as JSON
    weights_data = data['weights_path']
    
    print(weights_data)
    print("Type of weights_data:", type(weights_data))
    
    # If you are expecting to save the weights to a file:
    # weights_file_path = '/Users/bala.krishana/Desktop/Projects/mtp-fl-disease-detection/new_weights.json'
    
    weights_file_path = '/Users/bala.krishana/Desktop/Projects/mtp-fl-disease-detection/new_weights.h5'
    
    
    # weights_data = {
    #     'conv2d': [np.random.rand(3, 3, 3, 32), np.random.rand(32)],  # Kernel and bias for Conv2D layer
    #     'flatten': [],  # Flatten layer does not have weights
    #     'dense': [np.random.rand(25088, 512), np.random.rand(64)],  # Kernel and bias for dense layer
    #     'dropout': [],  # Dropout layer does not have weights
    #     'dense_1': [np.random.rand(512, 1), np.random.rand(1)]  # Kernel and bias for dense_1 layer
    # }
    
    weights_data = {
        'vgg16': [
            np.random.rand(3, 3, 3, 32),  # Example shapes for VGG16 layer 1 weights (this is just an example, adjust based on actual shapes)
            np.random.rand(32)  # Example shapes for VGG16 layer 1 biases
        ],  # Add all other layers for VGG16 if needed
        'flatten': [],  # Flatten layer does not have weights
        'dense': [
            np.random.rand(25088, 512),  # Kernel weights for the dense layer
            np.random.rand(512)  # Bias weights for the dense layer
        ],
        'dropout': [],  # Dropout layer does not have weights
        'dense_1': [
            np.random.rand(512, 1),  # Kernel weights for the dense_1 layer
            np.random.rand(1)  # Bias weights for the dense_1 layer
        ]
    }
    
    pneumonia_model.summary()
    
    for layer in pneumonia_model.layers:
        print(f"Layer {layer.name} weights shapes: {[w.shape for w in layer.get_weights()]}")

    
    try:
        with h5py.File(weights_file_path, 'w') as f:
            for layer_name, weights in weights_data.items():
                for i, weight in enumerate(weights):
                    f.create_dataset(f"{layer_name}_{i}", data=weight)
    
    # try:
    #     with open(weights_file_path, 'w') as f:
    #         json.dump(weights_data, f)  # Save weights to file (or process as needed)
        
        # Optionally, load the model and update the weights here:
        # pneumonia_model.load_weights(weights_file_path)
        
        with h5py.File(weights_file_path, 'r') as f:
            for layer in pneumonia_model.layers:
                layer_weights = []
                i = 0
                while f"{layer.name}_{i}" in f:
                    layer_weights.append(np.array(f[f"{layer.name}_{i}"]))
                    i += 1
                if layer_weights:
                    layer.set_weights(layer_weights)


    except Exception as e:
        print(e)
        return jsonify({'error': f'Failed to load new weights: {str(e)}'}), 500
    
    return jsonify({'message': 'Model weights updated successfully'}), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5002)
