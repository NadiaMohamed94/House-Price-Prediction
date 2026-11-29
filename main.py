
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import joblib
import pandas as pd

app = FastAPI(title="House Price Prediction")

# Load the trained model
model = joblib.load("house_price_model.pkl")


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>House Price Prediction</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 600px;
                margin: 40px auto;
                padding: 20px;
                background: #f4f6f8;
            }
            .container {
                background: white;
                padding: 25px;
                border-radius: 12px;
            }
            h1 { text-align: center; color: #2457a7; }
            label {
                display: block;
                margin-top: 15px;
                font-weight: bold;
            }
            input {
                width: 100%;
                box-sizing: border-box;
                padding: 10px;
                margin-top: 6px;
                border: 1px solid #ccc;
                border-radius: 6px;
            }
            button {
                width: 100%;
                padding: 12px;
                margin-top: 22px;
                background: #2457a7;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 16px;
                cursor: pointer;
            }
            button:hover { background: #173d78; }
        </style>
    </head>
    <body>
      <div class="container">
        <h1>House Price Prediction</h1>
        <form action="/predict" method="post">

          <label>House Area (Square Footage)</label>
          <input type="number" name="Square_Footage"
                 min="0" step="any" value="1500" required>

          <label>Number of Bedrooms</label>
          <input type="number" name="Num_Bedrooms"
                 min="0" step="1" value="3" required>

          <label>Number of Bathrooms</label>
          <input type="number" name="Num_Bathrooms"
                 min="0" step="any" value="2" required>

          <label>Year Built</label>
          <input type="number" name="Year_Built"
                 min="1800" max="2100" value="2010" required>

          <label>Lot Size</label>
          <input type="number" name="Lot_Size"
                 min="0" step="any" value="0.5" required>

          <label>Garage Size</label>
          <input type="number" name="Garage_Size"
                 min="0" step="1" value="1" required>

          <label>Neighborhood Quality</label>
          <input type="number" name="Neighborhood_Quality"
                 min="0" step="1" value="5" required>

          <button type="submit">Predict Price</button>
        </form>
      </div>
    </body>
    </html>
    """


@app.post("/predict", response_class=HTMLResponse)
def predict(
    Square_Footage: float = Form(...),
    Num_Bedrooms: int = Form(...),
    Num_Bathrooms: float = Form(...),
    Year_Built: int = Form(...),
    Lot_Size: float = Form(...),
    Garage_Size: int = Form(...),
    Neighborhood_Quality: int = Form(...)
):
    input_data = pd.DataFrame([{
        "Square_Footage": Square_Footage,
        "Num_Bedrooms": Num_Bedrooms,
        "Num_Bathrooms": Num_Bathrooms,
        "Year_Built": Year_Built,
        "Lot_Size": Lot_Size,
        "Garage_Size": Garage_Size,
        "Neighborhood_Quality": Neighborhood_Quality
    }])

    prediction = float(model.predict(input_data)[0])

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Prediction Result</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {{
                font-family: Arial, sans-serif;
                max-width: 600px;
                margin: 50px auto;
                padding: 20px;
                background: #f4f6f8;
            }}
            .result {{
                background: white;
                padding: 30px;
                border-radius: 12px;
                text-align: center;
            }}
            h1 {{ color: #2457a7; }}
            .price {{
                font-size: 28px;
                font-weight: bold;
                color: #16803c;
            }}
            a {{ color: #2457a7; }}
        </style>
    </head>
    <body>
      <div class="result">
        <h1>Prediction Result</h1>
        <p>Predicted House Price</p>
        <div class="price">{prediction:,.2f}</div>
        <p><a href="/">Back to the form</a></p>
      </div>
    </body>
    </html>
    """
