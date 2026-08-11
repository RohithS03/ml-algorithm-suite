import numpy as np

def run():
    print("\n--- ARTIFICIAL NEURAL NETWORK (BACKPROPAGATION) ---")
    inputs = np.array([[0,0], [0,1], [1,0], [1,1]])
    outputs = np.array([[0], [1], [1], [0]])
    w_hidden = np.random.rand(2, 4)
    w_output = np.random.rand(4, 1)
    def sigmoid(x): return 1 / (1 + np.exp(-x))
    def sigmoid_deriv(x): return x * (1 - x)
    for _ in range(2000):
        h_layer = sigmoid(np.dot(inputs, w_hidden))
        o_layer = sigmoid(np.dot(h_layer, w_output))
        d_output = (outputs - o_layer) * sigmoid_deriv(o_layer)
        d_hidden = d_output.dot(w_output.T) * sigmoid_deriv(h_layer)
        w_output += h_layer.T.dot(d_output) * 0.1
        w_hidden += inputs.T.dot(d_hidden) * 0.1
    print("Trained ANN Output:")
    print(o_layer)
