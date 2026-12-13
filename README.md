# mnist-neural-network-from-scratch
MNIST Neural Network from Scratch
A fully connected neural network built from scratch using NumPy to recognize handwritten digits (0–9). This project implements forward propagation, backpropagation and mini-batch gradient descent manually, without using PyTorch or TensorFlow for model training. An interactive Gradio application allows users to draw digits and obtain predictions.
Results
Metric	Result
Training accuracy	100%
Test accuracy	97.81%
Test cross-entropy loss	0.104913
Generalization gap	2.19 percentage points
Correct test predictions	9,781 / 10,000
Trainable parameters	109,386
Compressed model size	Approximately 820 KiB


These are the reported results from the completed notebook experiment. The model was trained across notebook runs; the final reported run comprised 40 epochs of continued training, and the total training duration in epochs is not established.
Dataset and preprocessing
MNIST contains 70,000 grayscale images of handwritten digits, each measuring 28 × 28 pixels. The standard split contains 60,000 training images and 10,000 test images.
- Load MNIST using sklearn.datasets.fetch_openml.
- Normalize pixel intensities by dividing by 255.
- Arrange examples in columns, with 784 features per image.
- One-hot encode labels into ten classes.
Network architecture
Input (784 pixels)
        |
Dense (128) + ReLU
        |
Dense (64) + ReLU
        |
Dense (10) + Softmax
        |
Predicted digit (0–9)
Parameter	Shape	Count
W1	(128, 784)	100,352
b1	(128, 1)	128
W2	(64, 128)	8,192
b2	(64, 1)	64
W3	(10, 64)	640
b3	(10, 1)	10
Total		109,386


Implementation
The network uses He-style weight initialization, ReLU in both hidden layers, numerically stabilized Softmax in the output layer, and categorical cross-entropy loss. Backpropagation is implemented using the chain rule and NumPy matrix operations.

The training procedure shuffles examples each epoch and uses mini-batch gradient descent. The provided training configuration uses a learning rate of 0.1 and batch size of 128. The final reported run used 40 epochs of continued training.
Evaluation and error analysis
The model achieved 97.81% accuracy on the standard MNIST test set. The classification report showed rounded macro and weighted F1-scores of 0.98.

The confusion matrix revealed common errors including 5 predicted as 3, 4 predicted as 9, and 9 predicted as 4. Digit 2 had the lowest recall (approximately 97%).

Confidence analysis across the 219 incorrect test predictions:
- Mean predicted confidence: 84.82%.
- Maximum incorrect confidence: approximately 99.99996%.
- Incorrect predictions with confidence above 90%: 112 (51.14% of errors).
These results highlight the difference between accuracy and prediction confidence. They motivate further calibration analysis, but do not by themselves establish overall calibration quality.
Interactive application
The Gradio application accepts a handwritten digit, converts it to grayscale, inverts the drawing to match the MNIST convention, crops empty margins, resizes while preserving aspect ratio, centers the digit on a 28 × 28 canvas, and applies the trained NumPy network. It displays the predicted class and Softmax scores.

The application was successfully launched and used in Google Colab. Accuracy on manually drawn digits has not been independently measured and may differ from MNIST test accuracy.
Getting started
Suggested repository structure:
mnist-neural-network-from-scratch/
├── README.md
├── mnist_neural_network_from_scratch.ipynb
└── mnist_model.npz
1. Open the notebook in Google Colab or Jupyter.
2. Install any missing dependencies:
   pip install numpy matplotlib scikit-learn seaborn pillow gradio
3. Run the dataset preparation, training and evaluation cells in order. Alternatively, upload the saved mnist_model.npz file and run the inference/application cells with its path configured correctly.
4. Run the Gradio launch cell to draw digits and test the model. If share=True is used, the temporary link is publicly accessible while the app is running.
The trained model is saved using np.savez_compressed and contains all six weight and bias arrays. Download the model from Colab before the runtime expires.
Learning outcomes
- Multiclass classification and one-hot encoding
- Dense neural network architecture and parameter dimensions
- He initialization, ReLU and Softmax
- Categorical cross-entropy and manual backpropagation
- Mini-batch training and generalization assessment
- Confusion matrices, error analysis and prediction confidence
- Model serialization and interactive deployment
Limitations and future improvements
- Introduce a separate validation set for architecture selection and early stopping.
- Explore regularization and data augmentation to reduce the generalization gap.
- Measure calibration and fit temperature scaling on validation data.
- Compare the NumPy implementation against PyTorch and convolutional architectures.
- Evaluate robustness on independently collected handwritten digits.
This is an educational machine learning project, not a production-validated recognition system.
