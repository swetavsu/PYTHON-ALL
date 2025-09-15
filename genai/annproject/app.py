import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

#load trained model

model=tf.keras.model.load_model('model.h5')

#laod the trained model
from tensorflow.keras.models import load_model
model=load_model('model.h5')

#load the encoder and scalar
with open('onehot_encoder_geo.pkl','rb') as file:
    onehot_encoder_geo=pickle.load(file)

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender=pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)

#streamlit app
st.title('customer churn prediction')
#user input
geogr