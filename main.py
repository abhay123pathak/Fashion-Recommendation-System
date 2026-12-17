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
        if os.path.exists(stored_path):
            return stored_path
        return os.path.join("images", os.path.basename(stored_path))


    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.image(get_local_image_path(filenames[indices[0][0]]))
    with col2:
        st.image(get_local_image_path(filenames[indices[0][1]]))
    with col3:
        st.image(get_local_image_path(filenames[indices[0][2]]))
    with col4:
        st.image(get_local_image_path(filenames[indices[0][3]]))
    with col5:
        st.image(get_local_image_path(filenames[indices[0][4]]))

   else:
       st.header("some error occured in file upload")





