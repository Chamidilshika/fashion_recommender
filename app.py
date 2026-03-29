from flask import Flask, render_template, request, send_from_directory
import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import faiss
import os

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
DATASET_FOLDER = "dataset"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and FAISS data
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

faiss_index = faiss.read_index("fashion.index")
filenames = np.load("filenames.npy")
categories = np.load("categories.npy")

def embed_image(image):
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy().astype("float32")


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            image = Image.open(filepath).convert("RGB")
            query_emb = embed_image(image)

            # Find top matches
            D, I = faiss_index.search(query_emb, k=10)
            similar_images = [filenames[i] for i in I[0]]

            # Get detected category
            detected_category = categories[I[0][0]]

            # Filter only within the same category
            same_cat_imgs = [img for img, cat in zip(filenames, categories) if cat == detected_category]
            rec_imgs = [img for img in similar_images if img in same_cat_imgs][:6]

            # Fix slashes for URLs
            rec_imgs = [img.replace("\\", "/") for img in rec_imgs]

            return render_template("index.html",
                                   query=file.filename,
                                   results=rec_imgs,
                                   category=detected_category)

    return render_template("index.html")


# ✅ Serve dataset images
@app.route("/dataset/<path:filename>")
def serve_dataset(filename):
    return send_from_directory(DATASET_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)
