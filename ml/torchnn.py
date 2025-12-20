from torch import nn, save, load
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor

# Load dataset
trainDataset = datasets.MNIST(root="data", train=True, download=True, transform=ToTensor())
dataset = DataLoader(trainDataset, 32)

class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, (3, 3)), # 28x28 -> 26x26
            nn.ReLU(),
            nn.Conv2d(32, 64, (3, 3)), # 26x26 -> 24x24
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 24 * 24, 10) # Corrected size: 64 * 24 * 24
        )

    def forward(self, x):
        return self.model(x)

# Initialize model, optimizer, and loss function
clf = ImageClassifier().to('cpu')
opt = Adam(clf.parameters(), lr=0.001)
lossFN = nn.CrossEntropyLoss()

if __name__ == "__main__":
    print("Starting training...")
    for epoch in range(10):
        for batch in dataset:
            X, y = batch
            X, y = X.to('cpu'), y.to('cpu')
            yhat = clf(X)
            loss = lossFN(yhat, y)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
        
        print(f"Epoch: {epoch}, Loss: {loss.item()}")
    
    # Save the model
    with open('modelState.pt', 'wb') as f:
        save(clf.state_dict(), f)
    print("Model saved to modelState.pt")
