from flask import Flask,render_template,request
import pandas as pd
import joblib

app=Flask(__name__)
model=joblib.load("crop_model.pkl")

@app.route("/",methods=["GET","POST"])
def home():
    prediction=None
    crop_image=None
    if request.method=="POST":
        N=float(request.form["N"])
        P=float(request.form["P"])
        K=float(request.form["K"])
        temperature=float(request.form["temperature"])
        humidity=float(request.form["humidity"])
        ph=float(request.form["ph"])
        rainfall=float(request.form["rainfall"])
        print(N,P,K,temperature,humidity,ph,rainfall)
        new_data=pd.DataFrame([
          {  
            "N":N,
            "P":P,
            "K":K,
            "temperature":temperature,
            "humidity":humidity,
            "ph":ph,
            "rainfall":rainfall
            }
        ])

        prediction=model.predict(new_data)[0]
        crop_images={
            "rice":"rice.jpeg",
            "maize":"maize.jpg",
            "chickpea":"chickpea.jpg",
            "kidneybeans":"kidneybeans.jpg",
            "pigeonpeas":"pigeonpeas.jpg",
            "mothbeans":"mothbeans.jpg",
            "mungbean":"mungbean.jpg",
            "blackgram":"blackgram.jpg",
            "lentil":"lentil.jpg",
            "pomegranate":"pomegranate.jpg",
            "banana":"banana.jpg",
            "mango":"mango.jpg",
            "grapes":"grapes.jpg",
            "watermelon":"watermelon.jpg",
            "muskmelon":"muskmelon.jpg",
            "apple":"apple.jpg",
            "orange":"orange.jpg",
            "papaya":"papaya.jpg",
            "coconut":"coconut.jpg",
            "cotton":"cotton.jpg",
            "jute":"jute.jpg",
            "coffee":"coffee.jpg"
        }
        crop_image=crop_images[prediction]
        print("Recommended Crop:",prediction)
        print("Crop Image:",crop_image)
    return render_template("index.html",prediction=prediction,crop_image=crop_image)