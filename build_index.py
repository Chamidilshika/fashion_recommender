import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from transformers import CLIPProcessor, CLIPModel
import faiss

# Paths
dataset_dir = "dataset"
index_file = "fashion.index"
filenames_file = "filenames.npy"
categories_file = "categories.npy"

# Model setup
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

embeddings = []
filenames = []
categories = []

# Iterate through subfolders (categories)
for category in os.listdir(dataset_dir):
    category_path = os.path.join(dataset_dir, category)
    if not os.path.isdir(category_path):
        continue

    for file in tqdm(os.listdir(category_path), desc=f"Processing {category}"):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(category_path, file)
            try:
                image = Image.open(img_path).convert("RGB")
                inputs = processor(images=image, return_tensors="pt").to(device)
                with torch.no_grad():
                    features = model.get_image_features(**inputs)
                features = features / features.norm(dim=-1, keepdim=True)
                embeddings.append(features.cpu().numpy().astype("float32"))
                filenames.append(os.path.join(category, file))
                categories.append(category)
            except Exception as e:
                print(f"⚠️ Error with {file}: {e}")

# Combine & save
embeddings = np.concatenate(embeddings, axis=0)
filenames = np.array(filenames)
categories = np.array(categories)

# Build FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

# Save index + metadata
faiss.write_index(index, index_file)
np.save(filenames_file, filenames)
np.save(categories_file, categories)

print("✅ Index built successfully!")
print(f"Total images indexed: {len(filenames)}")
