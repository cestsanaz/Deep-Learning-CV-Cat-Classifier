import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    print("currently using CUDA :D")



# baraye inke hameye ax ha 1 size beshan va be tensor tabdil beshan
# baraye transfer learning 224x224 khoobe
basic_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(root="/home/sanaz/PythonCodes/ML_cat_project/CatBreedsRefined-v2", transform=basic_transform)

TotalSize = len(dataset)
print(f"length of dataset: {TotalSize}")
TrainSize = int(0.8 * TotalSize)
DevSize = int(0.1 * TotalSize)
TestSize = TotalSize - TrainSize - DevSize

generator = torch.Generator().manual_seed(42)
train_dataset, dev_dataset, test_dataset = random_split(dataset, [TrainSize, DevSize, TestSize], generator=generator)


train_loader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)
dev_loader = DataLoader(dataset=dev_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=32, shuffle=True)
# print(f"train: {len(train_dataset)} - dev: {len(dev_dataset)} - test: {len(test_dataset)}")

# length of dataset: 7000
# train: 5600 - dev: 700 - test: 700




model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(dataset.classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.0001)
step_lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size= 7, gamma = 0.1)


num_epochs = 50

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    train_correct = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        y_pred = model(images)
        loss = criterion(y_pred, labels)
        loss.backward()
        optimizer.step()

        #baraye inke meangin kole loss ha ro be dast biyaram va i/m poshtesh ro hazf konam chon momkene batch akhar size motefaveti dashte bashe
        train_loss += loss.item() * images.size(0)
        #images.size(0) tedaad image haye 1 batch ro mide

        predictions = y_pred.argmax(dim=1)

        train_correct += (predictions == labels).sum().item()
        #.item() normal python int mide va tensor nemide

    train_loss /= len(train_dataset)
    train_accuracy = train_correct / len(train_dataset)

    step_lr_scheduler.step()


    # CROSS VALIDATION

    #evaluation -> mean & variance freeze mishan, age dropout dashte bashim inactive mishe
    model.eval()
    dev_loss = 0.0
    dev_correct = 0

    with torch.no_grad():
        for images, labels in dev_loader:
            images, labels = images.to(device), labels.to(device)

            y_pred = model(images)
            loss = criterion(y_pred, labels)

            dev_loss += loss.item() * images.size(0)
            predictions = y_pred.argmax(dim=1)
            dev_correct += (predictions == labels).sum().item()

    dev_loss /= len(dev_dataset)
    dev_accuracy = dev_correct / len(dev_dataset)

    print(f"epoch {epoch+1}")
    print(f"train loss: {train_loss}  -  train accuracy: {train_accuracy}")
    print(f"dev loss: {dev_loss}  -  dev accuracy: {dev_accuracy}")

