import streamlit as st
import pickle
import tensorflow
import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
from PIL import Image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from numpy.linalg import norm
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
part1 = np.load(BASE_DIR / "embeddings_1.npz")["emb"]
part2 = np.load(BASE_DIR / "embeddings_2.npz")["emb"]
feature_list = np.concatenate([part1, part2], axis=0).astype(np.float32)

with open(BASE_DIR / "filenames.pkl", "rb") as f:
  filenames = pickle.load(f)
model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False

model = tensorflow.keras.Sequential([
    model,
    GlobalMaxPooling2D()
])
def save_uploaded_file(uploaded_file):
  try:
    upload_dir = BASE_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    with open(upload_dir / uploaded_file.name, "wb") as f:
      f.write(uploaded_file.getbuffer())
    return 1
  except Exception as e:
    st.error(f"Upload error: {e}")
    return 0

def feature_extraction(image_path,model):
    img = image.load_img(image_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img).flatten()
    normalised_result=result/norm(result)
    return normalised_result
def recommend(featuires,features_list):
    neighbors = NearestNeighbors(n_neighbors=5, algorithm='brute', metric='euclidean')
    neighbors.fit(feature_list)
    distance, indices = neighbors.kneighbors([features])
    return indices


st.title('Fashion-Recommender-System')
#steps
#file upload->save
uploaded_file=st.file_uploader("choose an image")
if uploaded_file is not None:
   if save_uploaded_file(uploaded_file):
    # display the file
    display_image=Image.open(uploaded_file)
    st.image(display_image)
    #feature extract
    features=feature_extraction(os.path.join("uploads",uploaded_file.name),model)
    #st.text(features)

    # recommendation
    indices = recommend(features, feature_list)


    # show
    def get_local_image_path(stored_path):
        p = Path(str(stored_path))
        candidates = [
            p,
            BASE_DIR / p,
            BASE_DIR / "images" / p.name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return None


    col1, col2, col3, col4, col5 = st.columns(5)


   def show_recommended_image(col, idx):
       img_path = get_local_image_path(filenames[indices[0][idx]])
       with col:
           if img_path:
               st.image(img_path)
           else:
               st.caption(Path(str(filenames[indices[0][idx]])).name)


   show_recommended_image(col1, 0)
   show_recommended_image(col2, 1)
   show_recommended_image(col3, 2)
   show_recommended_image(col4, 3)
   show_recommended_image(col5, 4)






