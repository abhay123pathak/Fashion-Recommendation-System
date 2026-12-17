import pickle
import numpy as np
from numpy.linalg import norm
import tensorflow
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
import cv2

feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
filenames=pickle.load(open('filenames.pkl', 'rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False

model = tensorflow.keras.Sequential([
    model,
    GlobalMaxPooling2D()
])

img = image.load_img('sample/images.jpeg', target_size=(224, 224))
img_array=image.img_to_array(img)
expanded_img_array=np.expand_dims(img_array,axis=0)
preprocessed_img=preprocess_input(expanded_img_array)
result=model.predict(preprocessed_img).flatten()
normalised_result=result/norm(result)

neighbors=NearestNeighbors(n_neighbors=5,algorithm='brute',metric='euclidean')
neighbors.fit(feature_list)
distance, indices = neighbors.kneighbors([normalised_result])
print(indices)

import os

for file in indices[0][1:6]:
    raw_path = filenames[file]
    img_path = raw_path if os.path.exists(raw_path) else os.path.join('images', os.path.basename(raw_path))
    temp_img = cv2.imread(img_path)
    if temp_img is None:
        print("Missing:", raw_path, "-> tried:", img_path)
        continue
    cv2.imshow('output', cv2.resize(temp_img, (224, 224)))
    cv2.waitKey(0)

cv2.destroyAllWindows()




