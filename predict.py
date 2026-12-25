
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.pth"

IMAGE_SIZE = 128

# Model variables
_model = None
_class_names = None
_torch = None
_transforms = None


def load_model():
    global _model, _class_names, _torch, _transforms

    if _model is not None:
        return

    import torch
    import torch.nn as nn
    from torchvision import transforms

    # Limit CPU usage
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    # CNN architecture (must match train.py)
    class PlantDiseaseCNN(nn.Module):
        def __init__(self, num_classes):
            super().__init__()

            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )

            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 16 * 16, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, num_classes)
            )

        def forward(self, x):
            x = self.features(x)
            return self.classifier(x)

    # Load trained model
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    class_names = checkpoint["class_names"]

    model = PlantDiseaseCNN(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    _torch = torch
    _model = model
    _class_names = class_names
    _transforms = transform


def predict_image(image_path):
    from PIL import Image

    # Load model when first prediction is requested
    load_model()

    # Open and process image
    with Image.open(image_path) as img:
        image = img.convert("RGB")

    image.thumbnail((128, 128))
    image = _transforms(image).unsqueeze(0)

    # Make prediction
    with _torch.inference_mode():
        outputs = _model(image)

        probabilities = _torch.softmax(outputs, dim=1)

        confidence, predicted = _torch.max(
            probabilities, dim=1
        )

    disease = _class_names[predicted.item()]
    confidence = confidence.item() * 100

    return disease, confidence
