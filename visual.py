from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

# Load the model from the .h5 file
model = load_model('pneumonia_model.h5')

# Plot the model and save the image to a file
plot_model(model, to_file='model_architecture.png', show_shapes=True, show_layer_names=True)

# This will save a PNG image of the model architecture with labels showing layer names and shapes
print("Model architecture saved as 'model_architecture.png'")
