import torch
import torch.nn as nn
from torchvision import datasets, transforms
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

dataset = datasets.ImageFolder(root="~/sanaz/PythonCodes/ML_cat_project/CatCode.py", transform=basic_transform)
dataloader = DataLoader(dataset=dataset, batch_size=20, shuffle=True)
dataiter = iter(dataloader)
data = next(dataiter)
features, labels = data













#GOT THIS FROM AI SO THAT I CAN USE GPU


# # Move model parameters to GPU
# model = YourCNNModel().to(device)

# # Inside your training loop:
# for images, labels in train_loader:
#     images = images.to(device, non_blocking=True)
#     labels = labels.to(device, non_blocking=True)