from django.shortcuts import render
from .models import SpamMessage
import joblib

try:
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except:
    model = None
    vectorizer = None

def home(request):

    prediction = None

    if request.method == "POST" and model and vectorizer:

        message = request.POST.get("message")

        vector = vectorizer.transform([message])

        prediction = model.predict(vector)[0]

        SpamMessage.objects.create(
            message=message,
            prediction=prediction
        )

    return render(
        request,
        "index.html",
        {
            "prediction": prediction
        }
    )