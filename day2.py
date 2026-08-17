#Image classifier using keras and tensorflow

#tensorflow= full deep learning framework
#keras= high-level API inside tensorFlow that makes building neural networks easier

import numpy as np #lib for num ops in python
import tensorflow as tf #deep learning lib to build and train CNN
from tensorflow.keras import datasets, layers, models #keras simplifies NN creation
from tensorflow.keras.utils import to_categorical #converts labels to one-hot encoded->necessary for classification tasks
import matplotlib.pyplot as plt

#load MNIST dataset
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data() #==> loads MNIST and splits it into two tuples: one for training, one for testing......each tuple contains both images and labels, so we end up with four variables......labels =digits 0-9

#preprocessing: Normalizing(divide each pixel by 255 to scale values btw 0 and 1)
train_images = train_images / 255.0
test_images = test_images / 255.0

#reshape images to (28, 28, 1) as they are grayscale....MNIST imgs are grayscale(has only 1 channel) but CNN expects each img in 3d shape, so convert it ....(height, width, channel)
train_images = train_images.reshape((train_images.shape[0],28,28,1)) #test_images.shape[0]= num of img's=1000 default
test_images = test_images.reshape((test_images.shape[0],28,28,1)) 

#convert labels to one-hot encoded format->required for multi-class classification w/ categorical cross entropy loss
train_labels = to_categorical(train_labels)
test_labels = to_categorical(test_labels)

#Build the CNN model
model = models.Sequential() #initializes sequential model, allowing layers to be stacked linearly

#First convolutional layer 
model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1))) #Conv layer-learns to detect patterns in img's; 32=num of filters; 3x3=size of each pixel; activation func sets neg values to 0; input shape specifies input dimension for 1st layer
model.add(layers.MaxPooling2D((2,2))) #reduces dim's of output by taking max value in each 2x2 block, decreasing computational load and helps detect important features

#Second Convolutional Layer 
model.add(layers.Conv2D(64, (3,3), activation='relu')) #64 filters
model.add(layers.MaxPooling2D((2,2)))

#Third convolutional layer
model.add(layers.Conv2D(64, (3,3), activation='relu')) #no pooling applied here, allowing it to reserve spacial dimensions for flattening

#Flatten 3D output to 1D and add a Dense Layer; 
model.add(layers.Flatten()) #converts 3d output of prev layer to 1d, allowing it to connect to fully connected dense layers; dense layers cant use 3D, only one long vector expected
model.add(layers.Dense(64, activation='relu')) #creates a fully connected layer w/ 64 neurons; dense layer-> decision-making part of the network; 1st dense layer ->learns meaning

#Output layer with 10 neurons (for 10 digit classes)
model.add(layers.Dense(10, activation='softmax')) #creates final layer with 10 units for each digit (0-9); softmax converts output to probablilities, helping the model classify each digit; 2nd dense layer->makes decision/chooses digit

#Compile the model (set the learning strategy)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy']) #adam optimizer for adaptive learning-updates the model’s weights during training; loss function(measures error) for multiclass classification with one-hot encoded labels; metrics tracks model accuracy during training and testing

#Train the model
model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_data=(test_images, test_labels)) #epochs=num of times model will see entire training dataset.......batch_size=# of samples processed b4 updating any model parameters.....validation_data=>used to eval model performance during training process

#Evaluate the model on test data
test_loss, test_acc = model.evaluate(test_images, test_labels)  #evaluates model performance on test data, determining loss and accuracy
print(f"Test accuracy: {test_acc * 100:.2f}%") 

#Make predictions on test images
predictions = model.predict(test_images) #runs the trained CNN on the test images and returns probability predictions for digits 0–9
print(f"Prediction for first test image: {np.argmax(predictions[0])}") #np.argmax finds index with the highest prob in the first prediction which corresponds to the predicted digit

#to see the data in real time and see which img it predicted:
plt.imshow(test_images[0].reshape(28,28), cmap='gray')
plt.title(f"Predicted Label: {predictions[0].argmax()}")
plt.show()

  
