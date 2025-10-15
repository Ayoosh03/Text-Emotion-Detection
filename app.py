from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

# Load pre-trained model
model = joblib.load('emotion_classifier_lr.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.json['text']
    prediction = model.predict([text])[0]
    return jsonify({'emotion': prediction})

if __name__ == '__main__':
    app.run(debug=True)
