import numpy as np
import nltk
import json
import pickle
import random
from nltk.stem import WordNetLemmatizer
# from tensorflow.keras.models import load_model
import tensorflow as tf
model = tf.keras.models.load_model('chatbotmodel.h5')

# Ensure necessary NLTK data
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt_tab')

# Initialize
lemmatizer = WordNetLemmatizer()
intents = json.loads(open('intents.json').read())

# Load trained data
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

# Clean and tokenize user sentence
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

# Bag of words
def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1
    return np.array(bag)

# Predict class
def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]))[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    return return_list

# Get chatbot response
def get_response(intents_list, intents_json):
    if not intents_list:
        return "I'm not sure I understand that. Can you rephrase?"
    tag = intents_list[0]["intent"]
    list_of_intents = intents_json["intents"]
    for i in list_of_intents:
        if i["tag"] == tag:
            result = random.choice(i["responses"])
            break
    return result

# --- Chatbot Interaction ---
print("+-----------------------------------------------------------------------------+")
print("|                             Welcome to the AI Chatbot                       |")
print("|     Our knowledgeable AI Assistant is here to help you. Feel free to ask!   |")
print("|                ================= Ask your question =================         |")
print("+-----------------------------------------------------------------------------+")

while True:
    message = input("| You: ")
    if message.lower() in ["quit", "exit", "bye"]:
        print("| AI ChatBot: Goodbye! 👋")
        break
    ints = predict_class(message)
    res = get_response(ints, intents)
    print("| AI ChatBot:", res)
