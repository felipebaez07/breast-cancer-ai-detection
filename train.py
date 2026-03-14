import torch
import torch.nn as nn
import torch.optim as optim

from data.prepare_data import load_data
from app.model import BreastCancerNN

# cargar datos
X_train, X_test, y_train, y_test, scaler = load_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1,1)

# crear modelo
model = BreastCancerNN()

# función de pérdida
criterion = nn.BCELoss()

# optimizador
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 100

for epoch in range(epochs):

    optimizer.zero_grad()

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch} Loss: {loss.item()}")

# guardar modelo
torch.save(model.state_dict(), "breast_cancer_model.pth")

print("Modelo entrenado y guardado correctamente")

