import torch
import joblib

from pathlib import Path
from torchvision.models import resnet50, ResNet50_Weights

# find main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# location of Sam's TF-IDF vectorizer
TFIDF_PATH = (
    BASE_DIR / "data" / "processed" / "features" / "tfidf_vectorizer.joblib"
)

# load pretrained ResNet-50 model
weights = ResNet50_Weights.DEFAULT
transform = weights.transforms()

model = resnet50(weights=weights)

# Remove the final classification layer
# ResNet now produces 2048 image features
model.fc = torch.nn.Identity()
model.eval()

# load the fitted TF-IDF vectorizer
vectorizer = joblib.load(TFIDF_PATH)

# Extract 2048 image features from a clothing photograph
def extract_image_features(image):
    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():
        features = model(image_tensor)
    return features.cpu().numpy()[0]

# Convert clothing description into 256 text features
def extract_text_features(description):
    text_vector = vectorizer.transform(
        [description]
    ).toarray()[0]
    return text_vector

# Prepare one clothing item for compatibility prediction
def featurize_photo(image, description):
    image_vector = extract_image_features(image)
    text_vector = extract_text_features(description)
    return{
        "image": image_vector,
        "text": text_vector
    }