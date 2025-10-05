import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras.models import load_model

## Load the imdb datasets word index
words_index= imdb.get_word_index()
reverse_words_index={value:key for key,value in words_index.items()}

## Load the pre-trained model with relu activation
model=load_model('model/simple_rnn_imdb.h5')

## step 2: Helper Function
## Function to decode reviews

def decode_review(encoded_review):
    return' '.join([reverse_words_index.get(i - 3, '?')for i in encoded_review])

## Function to preprocess user input
def preprocess_text(text):
    words=text.lower().split()
    encoded_review =[words_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

## Prediction Function 
def predict_sentiment(review):
    preprocessed_input=preprocess_text(review)
    prediction=model.predict(preprocessed_input)
    sentiment='positive' if prediction[0][0]>0.5 else 'Negative'
    return sentiment, prediction[0][0]

## Streamlit app

import streamlit as st

st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative. ')

## User input 
user_input= st.text_area('Movie Review')

if st.button('Classify'):
    preprocessed_input=preprocess_text(user_input)

    ## Make Prediction
    prediction=model.predict(preprocessed_input)
    sentiment='Positive' if prediction[0][0] > 0.5 else 'Negative'

    ## Display the Results
    st.write(f'Sentiment:{sentiment}')
    st.write(f'Prediction:{prediction[0][0]}')
else:
    st.write('Please enter a movie review')
    
