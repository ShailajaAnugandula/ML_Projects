import pandas as pd
import numpy as np
# -------------------------------------------------------------------
# Input Data Generation (Synthetic Customer Tier Classification - 60 Records)
# Features: [Normalized Monthly Spend, App Usage Hours, Support Tickets, Account Age Rank]
# Multi-Class Targets: Tier 0 = Basic, Tier 1 = Pro, Tier 2 = Enterprise
# -------------------------------------------------------------------
np.random.seed(42)

X_raw = np.array([
    [0.15,  2, 0, 1], [0.85, 35, 4, 3], [0.95, 80, 8, 4], [0.10,  1, 0, 1], [0.78, 28, 3, 3],
    [0.98, 92, 9, 4], [0.20,  3, 0, 1], [0.82, 30, 4, 3], [0.92, 75, 7, 4], [0.18,  2, 0, 1],
    [0.88, 33, 3, 3], [0.99, 88, 8, 4], [0.12,  1, 0, 1], [0.80, 29, 3, 3], [0.96, 82, 8, 4],
    [0.22,  4, 0, 1], [0.84, 32, 4, 3], [0.91, 78, 7, 4], [0.19,  2, 0, 1], [0.86, 34, 3, 3],
    [0.94, 85, 8, 4], [0.14,  1, 0, 1], [0.81, 31, 3, 3], [0.97, 90, 9, 4], [0.25,  5, 0, 1],
    [0.83, 33, 4, 3], [0.93, 81, 7, 4], [0.16,  2, 0, 1], [0.87, 36, 3, 3], [0.90, 76, 7, 4],
    [0.21,  3, 0, 1], [0.79, 27, 3, 3], [0.98, 89, 8, 4], [0.11,  1, 0, 1], [0.85, 35, 4, 3],
    [0.95, 84, 8, 4], [0.23,  4, 0, 1], [0.82, 32, 3, 3], [0.92, 79, 7, 4], [0.17,  2, 0, 1],
    [0.89, 37, 4, 3], [0.99, 91, 9, 4], [0.13,  1, 0, 1], [0.80, 30, 3, 3], [0.94, 83, 8, 4],
    [0.24,  4, 0, 1], [0.86, 34, 4, 3], [0.96, 86, 8, 4], [0.18,  2, 0, 1], [0.88, 35, 3, 3],
    [0.91, 77, 7, 4], [0.15,  1, 0, 1], [0.83, 31, 3, 3], [0.97, 88, 8, 4], [0.20,  3, 0, 1],
    [0.85, 33, 4, 3], [0.93, 80, 7, 4], [0.12,  1, 0, 1], [0.81, 29, 3, 3], [0.95, 85, 8, 4]
])

# Normalize feature scales
X_mean = X_raw.mean(axis=0)
X_std = X_raw.std(axis=0) + 1e-8
X_data = (X_raw - X_mean) / X_std

# Target class labels (0 = Basic, 1 = Pro, 2 = Enterprise)
y_raw = np.array([
    0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
    1, 2, 0, 1, 2, 0, 1, 2, 0, 1,
    2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
    0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
    1, 2, 0, 1, 2, 0, 1, 2, 0, 1,
    2, 0, 1, 2, 0, 1, 2, 0, 1, 2
])

# One-hot encoding targets (60, 3)
num_classes = 3
y_data = np.zeros((y_raw.size, num_classes))
y_data[np.arange(y_raw.size), y_raw] = 1.0


#TASK 1 — Multi-Class Activation Engine (T2): Implement ReLU, its derivative, and a numerically stabilized Softmax activation function.

def relu(x):
  return np.maximum(0,x)
def relu_derivative(x):
  return np.array(x>0).astype(float)

# Softmax is an activation function mainly used in the output layer of a multi-class classification neural network.
# It converts the raw output scores into probabilities, where all class probabilities add up to 1.
# The class with the highest probability is selected as the predicted class.
def softmax(x):
  exp_x=np.exp(x-np.max(x,axis=1,keepdims=True)) #this subtraction doesn't change the final Softmax probabilities, but prevents np.exp() from producing extremely large values.
  return exp_x/np.sum(exp_x,axis=1,keepdims=True)

softmax_test=np.array([[1.0,2.0,3.0]])
s_output=softmax(softmax_test)
print(f"[TASK 1 SUCCESS] Multi-Class Activation Engine Verified:")
print(f"ReLU(-2.5) = {relu(-2.5):.4f}| ReLU'(2.5) = {relu_derivative(2.5):.4f}")
print(f"Softmax Probabilities Sum: {np.sum(s_output):.4f} | Sample Output: {np.round(s_output[0],4).tolist()}")

#TASK 2 — Modular Layer Architecture Engine (T1): Construct a self-contained Dense Layer module tracking weights, biases, activations, and velocity vectors for Momentum optimization.
class DenseLayer:
  def __init__(self,input_size,output_size,initialization):
    if initialization=='he':
      self.weights=(
          np.random.randn(input_size,output_size)
          *np.sqrt(2/input_size)
      )
    elif initialization=='xavier':
      self.weights=(
          np.random.randn(input_size,output_size)
          *np.sqrt(1/input_size)
      )
    self.biases=np.zeros((1,output_size))

    self.velocity_w=np.zeros_like(self.weights)
    self.velocity_b=np.zeros_like(self.biases)

    self.input=None
    self.z=None
    self.output=None
np.random.seed(42)
layer1=DenseLayer(4,16,'he')
layer2=DenseLayer(16,3,'xavier')
# layer3=DenseLayer(8,3,'xavier')

print(f"[TASK 2 SUCCESS] Dense Layer Initialized:")
print(f"Layer 1 (He Init) Weights Shape: {layer1.weights.shape} | Biases Shape: {layer1.biases.shape}")
print(f"Layer 2 (Xavier Init) Weights Shape: {layer2.weights.shape} | Biases Shape:{layer2.biases.shape}")

# TASK 3 — Arbitrary N-Layer Modular Forward Pass (T3): Construct an N-Layer network wrapper executing dynamic forward operations through hidden ReLU layers to a final Softmax output layer.

np.random.seed(42)
layer1=DenseLayer(4,16,'he')
layer2=DenseLayer(16,8,'he')
layer3=DenseLayer(8,3,'xavier')

layers=[layer1,layer2,layer3]

class NeuralNetwork:
  def __init__(self,layers):
    self.layers=layers
  def forward(self,X):
    output=X
    for i,layer in enumerate(self.layers):
      layer.input=output
      layer.z= output @ layer.weights + layer.biases

      if i == len(self.layers)-1:
        layer.output=softmax(layer.z)
      else:
        layer.output=relu(layer.z)
      output=layer.output
    return output

network=NeuralNetwork(layers)
predictions=network.forward(X_data)

print(f"[TASK 3 SUCCESS] Dynamic Forward Propagation Complete:")
print(f"Output Prediction Matrix Shape: {predictions.shape}")
print(f"Sample Class Probabilities (First 3): {np.round(predictions[:3],4)}")

# TASK 4 — Categorical Cross-Entropy (CCE) Loss Engine (T2): Calculate Categorical Cross-Entropy Loss with log-clipping (1e-15) for multi-class targets.

def CCE(y_true,y_pred):
  y_pred=np.clip(y_pred,1e-15,1 - 1e-15)
  loss= -np.mean(
      np.sum(y_true * np.log(y_pred),axis=1)
  )
  return loss

cce=CCE(y_data,predictions)

print(f"[TASK 4 SUCCESS] Initial CCE Loss Engine Computed:")
print(f"Initial Un-optimized Loss: {cce:.4f}")

# TASK 5 — Generalized Dynamic Backpropagation Engine (T3): Compute automated backpropagation gradients backwards across arbitrary hidden layers using unified Softmax + CCE derivative (dZ = A - Y).

def backward(y_true,y_pred,layers):
  N=y_true.shape[0]
  dZ=y_pred-y_true

  gradients=[None]*len(layers)
  for i in range(len(layers)-1,-1,-1):
    layer=layers[i]
    dW =  (layer.input.T @ dZ) / N
    db = np.sum(dZ,axis=0,keepdims=True) / N
    gradients[i]={
        "dW":dW,
        "db":db
    }

    if i>0:
      dA_prev = dZ @ layer.weights.T
      dZ=(dA_prev * relu_derivative(layers[i-1].z))
  return gradients

gradients=backward(y_data,predictions,layers)

dW1=gradients[0]["dW"]
dW2=gradients[1]["dW"]
dW3=gradients[2]["dW"]

print(f"[TASK 5 SUCCESS] Backpropagation Engine Execution:")
print(f"Output Layer Gradient dW Shape: {dW3.shape} | Hidden Layer 1 Gradient dW Shape: {dW1.shape}")
print(f"Layer 1 Gradient Norm: {np.linalg.norm(dW1):.4f} | Layer 3 Gradient Norm: {np.linalg.norm(dW3):.4f}")

# TASK 6 — Momentum SGD Optimization Engine (T4): Apply velocity-based SGD updates (v = beta * v + (1 - beta) * dW, W = W - lr * v) to accelerate convergence.
def momentum_update(layers,gradients,learning_rate=0.01,beta=0.9):
  for i,layer in enumerate(layers):
    dW=gradients[i]["dW"]
    db=gradients[i]["db"]

    layer.velocity_w = beta * layer.velocity_w + (1-beta) * dW
    layer.velocity_b = beta * layer.velocity_b + (1-beta) * db

    layer.weights = layer.weights - learning_rate * layer.velocity_w
    layer.biases = layer.biases - learning_rate * layer.velocity_b
momentum_update(layers,gradients,learning_rate=0.01,beta=0.9)

print(f"[TASK 6 SUCCESS] Momentum SGD Optimizer Applied:")
print(f"Layer 1 Velocity Norm: {np.linalg.norm(layers[0].velocity_w):.6f}")
print(f"Layer 1 Weight Delta Norm: {np.linalg.norm(0.01 * layers[0].velocity_w):.6f}")
print(f"Velocity Integration Confirmed: {np.any(layers[0].velocity_w!=0)}")


# TASK 7 — End-to-End Modular Training Execution (T1-T4): Train an architecture [4, 16, 8, 3] for 120 epochs using learning rate lr = 0.1 and momentum beta = 0.9.

epochs = 120
learning_rate=0.1
beta=0.9
print(f"[TASK 7 SUCCESS] Modular Neural Network Training Progress:")
for epoch in range(1,epochs+1):
  predictions=network.forward(X_data)
  loss=CCE(y_data,predictions)
  gradients=backward(y_data,predictions,layers)
  momentum_update(layers,gradients,learning_rate=learning_rate,beta=beta)

  if epoch == 1 or epoch % 30 == 0:
    print(f"Epoch {epoch:03d}/{epochs} | CCE Loss: {loss:.4f}")


# TASK 8 — Argmax Multi-Class Decision Thresholding (T5): Convert raw Softmax probability distributions into discrete multi-class target predictions using argmax.

predictions=network.forward(X_data)
predicted_classes=np.argmax(predictions,axis=1)

print(f"[TASK 8 SUCCESS] Argmax Classification Thresholding Applied:")
print(f"Discrete Class Predictions Shape: {predicted_classes.shape}")
print(f"Predicted Class Distribution -> Basic (0): {np.sum(predicted_classes==0)} | Pro (1): {np.sum(predicted_classes==1)} | Enterprise (2): {np.sum(predicted_classes==2)}")


# TASK 9 — Multi-Class Model Evaluation Engine (T5): Compute categorical accuracy score comparing predicted classes against ground truth.
true_classes=np.argmax(y_data,axis=1)
correct=np.sum(predicted_classes==true_classes)
accuracy_score=(correct/len(true_classes))*100
print(f"[TASK 9 SUCCESS] Categorical Accuracy Evaluated:")
print(f"Training Classification Accuracy: {accuracy_score:.2f}%")
print(f"Correct Classifications: {correct} / {len(true_classes)} Samples")

# TASK 10 — Multi-Class Real-Time Single-Sample Inference Engine (T5): Build a real-time prediction pipeline that accepts new raw sample vectors and returns confidence scores and assigned class labels.
X_new_raw=np.array([[0.95, 80.0, 8.0, 4.0]])
X_new=(X_new_raw-X_mean)/X_std
new_predictions=network.forward(X_new)
new_predicted_classes=np.argmax(new_predictions,axis=1)[0]
tier_labels={
    0:"BASIC",
    1:"PRO",
    2:"ENTERPRISE"
}
predicted_label=tier_labels[new_predicted_classes]
print(f"[TASK 10 SUCCESS] Single-Sample Inference Execution:")
print(f"Raw Sample Input: {X_new_raw}")
print(f"Normalized Vector: {X_new}")
print(f"Class Probabilities -> Basic: {new_predictions[0,0]:.4f} | Pro: {new_predictions[0,1]:.4f} | Enterprise: {new_predictions[0,2]:.4f}")
print(f"Assigned Tier Label: {predicted_label}")

# Overall Output Summary
# -------------------------
print(f"========== WEEK 5 DAY 22: MODULAR DEEP LEARNING ENGINE COMPLETE ==========")

print(f"Architecture Parameters:")
print(f"- Total Network Layers       : {len(layers)} Parameterized Layers")
print(f"- Layer Dimensions          : {[layers[0].weights.shape[0]]+[layer.weights.shape[1] for layer in layers]}")
print(f"- Hidden Activation         : ReLU (He Initialized)")
print(f"- Output Activation         : Softmax (Xavier Initialized)")
print(f"- Dataset Records           : {len(X_data)} Samples ({len(tier_labels)} Classes)")

print(f"Training Initialization:")
print(f"- Loss Function             : Categorical Cross-Entropy (CCE)")
print(f"- Optimizer                 : Momentum SGD (Beta = {beta})")
print(f"- Initial Loss (Epoch 1)    : {cce:.4f}")
print(f"- Learning Rate (Alpha)     : {learning_rate}")

print(f"Optimization Progress:")
epochs = 120
learning_rate=0.1
beta=0.9
for epoch in range(1,epochs+1):
  predictions=network.forward(X_data)
  loss=CCE(y_data,predictions)
  gradients=backward(y_data,predictions,layers)
  momentum_update(layers,gradients,learning_rate=learning_rate,beta=beta)

  if epoch % 30 == 0:
    print(f"- Epoch {epoch} Loss             : {loss:.4f}")

print(f"Evaluation Metrics:")
print(f"- Final Training Loss       : {loss:.4f}")
print(f"- Categorical Accuracy      : {accuracy_score:.2f}%")
print(f"- Decision Engine           : Multi-Class Argmax")

print(f"Engine Outcome: Modular N-Layer Engine with Momentum SGD built and verified successfully.")
