import numpy as np
from torchvision import models, transforms
import torch
import argparse
import json
from PIL import Image
import pandas as pd


def process_image(image):
    ''' Scales, crops, and normalizes a PIL image for a PyTorch model,
        returns a torch tensor
    '''
    img = Image.open(image)
    transform = transforms.Compose([transforms.Resize(256),
                                    transforms.CenterCrop(224), 
                                    transforms.ToTensor(),
                                    transforms.Normalize([0.485, 0.456, 0.406],
                                                         [0.229, 0.224, 0.225])])
    tensor = transform(img).float()
    return tensor


def load_model(model_path, device=torch.device("cpu")):
    # load model from checkpoint
    checkpoint = torch.load(model_path)
    
    arch = checkpoint['arch']
    
    if arch == 'vgg16':
        model = models.vgg16(pretrained=True)
    elif arch == 'densenet121':
        model = models.densenet121(pretrained=True)
    elif arch == 'alexnet':
        model = models.alexnet(pretrained=True)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
        
    model.load_state_dict(checkpoint['state_dict'])
    model.class_to_idx = checkpoint['class_to_idx']
    model.classifier = checkpoint['classifier']
    
    for param in model.parameters():
        param.requires_grad = False
               
    return model

def predict(image_path, model_path, topk=5, device=torch.device("cpu")):
    ''' Predict the class (or classes) of an image using a trained deep learning model.
    '''    
    #Build the model from the checkpoint
    model = load_model(model_path, device=device)

    model.to(device)
    
    model.eval()
    #Process image
    image = process_image(image_path)
    image = image.float().unsqueeze_(0)
    
    image = image.to(device)
    
    with torch.no_grad():
        logps = model(image)
        ps = torch.exp(logps)
        
        # Top-K probs and indices
        top_p, top_class_idx = ps.topk(topk, dim=1)
    
    # top_p and top_class_idx are tensors of shape [1, topk]
    top_p = top_p.squeeze(0).cpu().numpy()
    top_class_idx = top_class_idx.squeeze(0).cpu().numpy()
    
    # Map from indices back to class labels (strings used in ImageFolder)
    # model.class_to_idx should be a dict like {'1': 0, '2': 1, ...}
    idx_to_class = {v: k for k, v in model.class_to_idx.items()}
    top_classes = [idx_to_class[i] for i in top_class_idx]
    
    return top_p, top_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image-path", help="Path of the image to be classified.")

    ap.add_argument("checkpoint-path", help="Checkpoint path to load the model from. ")
    
    ap.add_argument("--top_k", help="Specify number of K most likely classes to display", default=5, type=int)

    ap.add_argument("--category_names", help="Map categories to real names. (default: cat_to_name.json)", 
                    default="cat_to_name.json")

    ap.add_argument("--gpu", help="Use GPU or CPU for inference", action="store_true")
    args = vars(ap.parse_args())

    print(args)

    if args["gpu"] and torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif args["gpu"] and not torch.cuda.is_available():
        print("CUDA not found. Using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    probs, classes = predict(image_path=args["image-path"], 
                             model_path=args["checkpoint-path"], 
                             topk=args["top_k"],
                             device=device)

    with open(args["category_names"], 'r') as f:
        cat_to_name = json.load(f)
    class_names = [cat_to_name[c] for c in classes]


    df = pd.DataFrame(
    list(zip(class_names, probs)),
    columns=["Class Name", "Probability"]
    )
    
    print(df)

if __name__ == '__main__':
    main()