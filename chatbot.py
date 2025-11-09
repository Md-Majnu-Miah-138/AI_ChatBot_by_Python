import json
import nltk
from nltk.chat.util import Chat, reflections

# Load intents from JSON
with open("intents.json", "r") as f:
    intents = json.load(f)

pairs = []

# Convert intents JSON to NLTK Chat format
for intent in intents['intents']:
    patterns = [p.lower() for p in intent['patterns']]  # lowercase for matching
    responses = intent['responses']
    pairs.append([r"(?i)(" + "|".join(patterns) + r")", responses])

print("🤖 Chatbot is running! Type 'quit' to exit.\n")

chat = Chat(pairs, reflections)
chat.converse()
