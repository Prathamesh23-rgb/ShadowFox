from flask import Flask, request, render_template, redirect, url_for, session, flash
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64
import datetime
import sqlite3
import os
from functools import wraps

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Set your secret key for sessions
model = joblib.load("car_price_model.pkl")

def init_db():
    conn = sqlite3.connect('predictions.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS car_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            present_price REAL,
            kms_driven INTEGER,
            owner INTEGER,
            fuel_type TEXT,
            seller_type TEXT,
            transmission TEXT,
            car_age INTEGER,
            predicted_price REAL,
            prediction_time TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# --- Login Required Decorator ---
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# --- Login Route ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        # Simple hardcoded credentials
        if username == 'admin' and password == 'password123':
            session['logged_in'] = True
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    predicted_price = None
    plot_data = None

    if request.method == 'POST':
        try:
            present_price = float(request.form['present_price'])
            kms_driven = int(request.form['kms_driven'])
            owner = int(request.form['owner'])
            fuel_type = request.form['fuel_type']
            seller_type = request.form['seller_type']
            transmission = request.form['transmission']
            purchase_year = int(request.form['year'])
            car_age = datetime.datetime.now().year - purchase_year

            input_df = pd.DataFrame([{
                'Present_Price': present_price,
                'Kms_Driven': kms_driven,
                'Owner': owner,
                'Fuel_Type': fuel_type,
                'Seller_Type': seller_type,
                'Transmission': transmission,
                'car_age': car_age
            }])

            predicted_price = round(model.predict(input_df)[0], 2)

            conn = sqlite3.connect('predictions.db')
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO car_predictions (
                    present_price, kms_driven, owner,
                    fuel_type, seller_type, transmission,
                    car_age, predicted_price, prediction_time
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                present_price, kms_driven, owner,
                fuel_type, seller_type, transmission,
                car_age, predicted_price,
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))
            conn.commit()
            conn.close()

            plt.style.use('seaborn-v0_8-whitegrid')
            fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
            labels = ['Showroom Price', 'Predicted Price', 'Difference']
            values = [present_price, predicted_price, abs(present_price - predicted_price)]
            colors = ['#007bff', '#28a745', '#dc3545']
            bars = ax.bar(labels, values, color=colors, width=0.6, edgecolor='black')
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height + 0.2,
                        f'{height:.2f}', ha='center', va='bottom')
            ax.set_title("Car Price Prediction Breakdown")
            ax.set_ylabel("Price (Lakhs)")
            plt.tight_layout()

            buf = io.BytesIO()
            plt.savefig(buf, format='png')
            plot_data = base64.b64encode(buf.getvalue()).decode('utf-8')
            buf.close()
            plt.close()

        except Exception as e:
            predicted_price = f"Error: {e}"

    return render_template("index.html", predicted_price=predicted_price, plot_data=plot_data)

@app.route('/history')
@login_required
def history():
    conn = sqlite3.connect('predictions.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM car_predictions ORDER BY id DESC')
    records = cursor.fetchall()
    conn.close()
    return render_template("history.html", records=records)

@app.route('/download_csv')
@login_required
def download_csv():
    conn = sqlite3.connect('predictions.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM car_predictions ORDER BY id DESC')
    rows = cursor.fetchall()
    columns = [description[0] for description in cursor.description]
    conn.close()

    df = pd.DataFrame(rows, columns=columns)

    # Convert DataFrame to CSV
    csv_data = df.to_csv(index=False)

    # Send file as downloadable response
    return (
        csv_data,
        200,
        {
            'Content-Type': 'text/csv',
            'Content-Disposition': 'attachment; filename=car_price_predictions.csv'
        }
    )

if __name__ == '__main__':
    app.run(debug=True)