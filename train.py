import matplotlib.pyplot as plt
import torch
from torch import nn
from torch import optim
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from collections import OrderedDict
from PIL import Image
import numpy as np
import argparse
import os


def load_data(data_dir="data"):
        
    train_dir = os.path.join(data_dir, "train")
    valid_dir = os.path.join(data_dir, "valid")
    test_dir = os.path.join(data_dir, "test")
    
    train_transforms = transforms.Compose([transforms.RandomResizedCrop(224),
                                       transforms.RandomHorizontalFlip(),
                                       transforms.ToTensor(),
                                       transforms.Normalize([0.485, 0.456, 0.406],
                                                            [0.229, 0.224, 0.225])])

    valid_transforms = transforms.Compose([transforms.Resize(255),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize([0.485, 0.456, 0.406],
                                                            [0.229, 0.224, 0.225])])

    test_transforms = transforms.Compose([transforms.Resize(255),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize([0.485, 0.456, 0.406],
                                                            [0.229, 0.224, 0.225])])

    # Load the datasets with ImageFolder
    train_data = datasets.ImageFolder(train_dir, transform=train_transforms)
    valid_data = datasets.ImageFolder(valid_dir, transform=valid_transforms)
    test_data = datasets.ImageFolder(test_dir, transform=test_transforms)

    # Using the image datasets and the trainforms, define the dataloaders
    trainloader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
    validloader = torch.utils.data.DataLoader(valid_data, batch_size=64)
    testloader = torch.utils.data.DataLoader(test_data, batch_size=64)
    
    return trainloader, validloader, testloader, train_data.class_to_idx


def build_model(arch='vgg16', dropout=0.5, hidden_layer=1024):
    if arch == 'vgg16':
        model = models.vgg16(pretrained=True)
        input_size = 25088
    elif arch == 'densenet121':
        model = models.densenet121(pretrained=True)
        input_size = 1024
    elif arch == 'alexnet':
        model = models.alexnet(pretrained=True)
        input_size = 9216
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    for param in model.parameters():
        param.requires_grad = False

    classifier = nn.Sequential(OrderedDict([
        ('fc1', nn.Linear(input_size, hidden_layer)),
        ('relu', nn.ReLU()),
        ('dropout', nn.Dropout(dropout)),
        ('fc2', nn.Linear(hidden_layer, 256)),
        ('output', nn.LogSoftmax(dim = 1))
    ]))

    model.classifier = classifier

    return model


def train(model, trainloader, validloader, epochs, print_every, criterion, optimizer, arch="vgg16", device='cuda'):
    
    steps = 0
    running_loss = 0
    
    #change to train mode
    model.train()
    # change to cuda
    model.to(device)

    for epoch in range(epochs):
        for inputs, labels in trainloader:
            steps += 1
            # Move input and label tensors to the default device
            inputs, labels = inputs.to(device), labels.to(device)
        
            optimizer.zero_grad()
        
            logps = model.forward(inputs)
            loss = criterion(logps, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        
            if steps % print_every == 0:
                valid_loss = 0
                accuracy = 0
                model.eval()
                with torch.no_grad():
                    for inputs, labels in validloader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        logps = model.forward(inputs)
                        batch_loss = criterion(logps, labels)
                    
                        valid_loss += batch_loss.item()
                    
                        # Calculate accuracy
                        ps = torch.exp(logps)
                        top_p, top_class = ps.topk(1, dim=1)
                        equals = top_class == labels.view(*top_class.shape)
                        accuracy += torch.mean(equals.type(torch.FloatTensor)).item()
                    
                print(f"Epoch {epoch+1}/{epochs}.. "
                      f"Train loss: {running_loss/print_every:.3f}.. "
                      f"Validation loss: {valid_loss/len(validloader):.3f}.. "
                      f"Validation accuracy: {accuracy/len(validloader):.3f}")
                running_loss = 0
                model.train()

                
def test_data_runner(model, criterion, test_loader, device="cuda"):
    test_loss = 0
    accuracy = 0
    model.eval()
    model.to(device)
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logps = model.forward(inputs)
            batch_loss = criterion(logps, labels)
                    
            test_loss += batch_loss.item()
                    
            # Calculate accuracy
            ps = torch.exp(logps)
            top_p, top_class = ps.topk(1, dim=1)
            equals = top_class == labels.view(*top_class.shape)
            accuracy += torch.mean(equals.type(torch.FloatTensor)).item()
        print(f"Test accuracy: {accuracy/len(testloader) * 100:.3f}")

                
def save_model(model, lr, hidden_layer, epochs, dropout, class_to_idx, arch, save_file='checkpoint.pth'):
    model.class_to_idx = class_to_idx
    
    checkpoint = {'lr': lr,
              'hidden_layer': hidden_layer,
              'epochs': epochs,
              'dropout': dropout,
              'state_dict': model.state_dict(),
              'class_to_idx': class_to_idx,
              'classifier': model.classifier,
               'arch' : arch}
    torch.save(checkpoint, save_file)
    
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", help="Directory with the dataset.",
                    default="data", nargs="?")

    ARCH_OPTIONS = ("vgg16", "densenet121", "alexnet")
    ap.add_argument("--arch", help="Choose model architecture from Torchvision. (default: vgg16)", choices=ARCH_OPTIONS,
                    default=ARCH_OPTIONS[0])

    ap.add_argument("--hidden_units", help="Number of hidden layer units. (default: 4096)",
                    default=4096, type=int)

    ap.add_argument("--learning_rate", help="Learning rate for Adam optimizer. (default: 0.001)",
                    default=0.001, type=float)

    ap.add_argument("--epochs", help="Number of iterations over the dataset. (default: 3)",
                    default=3, type=int)

    ap.add_argument("--gpu", help="Use GPU or CPU for training",
                    action="store_true")
    
    ap.add_argument('--save_dir', type=str, default='./checkpoint.pth', 
                    help='Choose directory for saving models')
    
    ap.add_argument('--dropout', type=float, default=0.5,
                    help='Define dropout rate for hidden layers')

    args = vars(ap.parse_args())

    # prepare train, validation and test datasets
    (train_loader, valid_loader, test_loader, class_idx_mapping) = load_data(data_dir=args["data_dir"])
    
    # prepare model to train
    model = build_model(arch=args["arch"],
                        dropout=args["dropout"],
                        hidden_layer=args["hidden_units"])

    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=args["learning_rate"])

    if args["gpu"] and torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif args["gpu"] and not torch.cuda.is_available():
        print("CUDA not found. Using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    
    # Train selected model
    train(model=model, 
        trainloader=train_loader, 
        validloader=valid_loader,
        epochs=args["epochs"], 
        print_every=20, 
        criterion=criterion,
        optimizer=optimizer,
        arch=args["arch"],
        device=device)
    
    # Get accuracy of test data set
    test_data_runner(model=model, criterion=criterion, test_loader=test_loader,device=device)
    
    # Save model
    save_model(model=model,
               lr=args["learning_rate"],
               hidden_layer=args["hidden_units"],
               epochs=args["epochs"],
               dropout=args["dropout"],
               class_to_idx=class_idx_mapping,
               arch=args["arch"],
               save_file=args["save_dir"])

if __name__ == '__main__':
    main()
    