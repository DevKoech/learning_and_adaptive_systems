class MLP:
    def __init__(self, input_size, hidden_size, output_size, lr=0.01):
        self.lr = lr
        # Initialize weights systematically (Xavier init)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_deriv(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)  # Output for binary classification
        return self.a2
    
    def backward(self, X, y, output):
        m = X.shape[0]
        # Output layer error
        d_z2 = output - y
        d_W2 = (1/m) * np.dot(self.a1.T, d_z2)
        d_b2 = (1/m) * np.sum(d_z2, axis=0, keepdims=True)
        
        # Hidden layer error
        d_a1 = np.dot(d_z2, self.W2.T)
        d_z1 = d_a1 * self.sigmoid_deriv(self.z1)
        d_W1 = (1/m) * np.dot(X.T, d_z1)
        d_b1 = (1/m) * np.sum(d_z1, axis=0, keepdims=True)
        
        # Update weights systematically
        self.W2 -= self.lr * d_W2
        self.b2 -= self.lr * d_b2
        self.W1 -= self.lr * d_W1
        self.b1 -= self.lr * d_b1
    
    def fit(self, X, y, epochs=1000, verbose=False):
        for epoch in range(epochs):
            out = self.forward(X)
            self.backward(X, y, out)
            if verbose and epoch % 100 == 0:
                loss = np.mean((out - y)**2)
                print(f"Epoch {epoch}, Loss: {loss:.6f}")
    
    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int)

# Example usage
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])  # XOR problem

mlp = MLP(input_size=2, hidden_size=4, output_size=1, lr=0.5)
mlp.fit(X, y, epochs=5000, verbose=True)
print("Predictions:", mlp.predict(X).flatten())
