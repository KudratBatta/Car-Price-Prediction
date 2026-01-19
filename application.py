from flask import Flask, render_template,request
from flask_cors import CORS,cross_origin
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')
import pickle
import pandas as pd
import numpy as np

app=Flask(__name__)
cors=CORS(app)
model = pickle.load(open('Linear_Regression_Model.pkl','rb'))


car = pd.read_csv('clean car.csv')

@app.route('/',methods=['GET','POST'])
def index():
    Companies = sorted(car['company'].unique())
    Models = sorted(car['name'].unique())
    Year = sorted(car['year'].unique(), reverse=True)
    Fuel_Type = car['fuel_type'].unique()
    Seller_Type = car['Seller_Type'].unique()
    Transmission = car['Transmission'].unique()
    Owner = car['Owner'].unique()
    Companies.insert(0,"Select Comapny")
    
    return render_template(
        'index.html',
        Companies=Companies,
        Car_Models=Models,
        Years=Year,
        Fuel_Type=Fuel_Type,
        Seller_Type=Seller_Type,
        Transmission=Transmission,
        Owner=Owner
        
    )
@app.route('/predict',methods=['POST'])
@cross_origin()
def predict():
        Company=request.form.get('Company')
        Car_Model=request.form.get('Car_Model')
        Year=request.form.get('year')
        Fuel_Type=request.form.get('fuel')
        Kms_Driven=int(request.form.get('kilo_driven'))
        Seller=request.form.get('seller')
        Transmission=request.form.get('transmission')
        Owner=request.form.get('owner')
        prediction=model.predict(pd.DataFrame(columns=['name','company','year','kms_driven','fuel_type','Seller_Type','Transmission','Owner'],
        data=np.array([Car_Model,Company,Year,Kms_Driven,Fuel_Type,Seller,Transmission,Owner]).reshape(1, 8)))
        return str(np.round(prediction[0],2))

if __name__ == '__main__':
    app.run()
    