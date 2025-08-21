# Boston House price prediction: Using the provided dataset
# containing features such as a number of rooms, crime rates, and
# other relevant factors, design and implement a regression model to
# accurately predict Boston house prices. Your solution should
# involve data preprocessing, model selection, training, and
# evaluation:
# https://drive.google.com/drive/folders/1F6S2FMjuggMnHPCDyhR wNVrAAM VSihcV?usp=drive_link
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
try:
    df = pd.read_csv(r"C:\Users\prathamesh\Downloads\internship sample\Beginner 3rd task\HousingData.csv")
except FileNotFoundError:
    raise FileNotFoundError("❌ 'HousingData.csv' not found in the project directory.")

df.dropna(inplace=True)

# Prepare data
X = df.drop("MEDV", axis=1)
y = df["MEDV"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)


# Plot functions
def plot_coefficients():
    coefs = model.coef_
    features = X.columns
    plt.figure(figsize=(7, 3))
    colors = ['#1f77b4' if c < 0 else '#ff7f0e' for c in coefs]
    sns.barplot(x=coefs, y=features, palette=colors)
    plt.xlabel("Coefficient Value")
    plt.title("Feature Coefficients")
    plt.tight_layout()
    return plt.gcf()


def plot_predictions(new_input):
    X_new_test = X_test.copy()
    if new_input:
        try:
            input_scaled = scaler.transform([new_input])
            X_new_test[0] = input_scaled[0]
        except:
            pass
    preds = model.predict(X_new_test)
    plt.figure(figsize=(6, 3.5))
    plt.scatter(y_test, preds, alpha=0.6, color='teal')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Actual Price (in Lakhs)")
    plt.ylabel("Predicted Price (in Lakhs)")
    plt.title("Actual vs Predicted Prices")
    plt.tight_layout()
    return plt.gcf()


# Prediction + Plot Update
def predict_and_update(*inputs):
    try:
        input_scaled = scaler.transform([inputs])
        pred = model.predict(input_scaled)[0]
        return f"₹ {round(pred, 2)} Lakhs", plot_coefficients(), plot_predictions(inputs)
    except Exception as e:
        return f"Error: {str(e)}", None, None


# Gradio GUI
default_vals = df.drop("MEDV", axis=1).mean().to_dict()

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🏠 Boston House Price Prediction System")

    with gr.Row():
        input_components = []
        for i in range(0, len(X.columns), 5):
            with gr.Row():
                for col in X.columns[i:i + 5]:
                    inp = gr.Number(label=col, value=round(default_vals[col], 2), interactive=True)
                    input_components.append(inp)

    predict_btn = gr.Button(" Predict", variant="primary")
    output_text = gr.Textbox(label="Predicted Price 💰", interactive=False)

    with gr.Row():
        coef_plot = gr.Plot(label="📉 Feature Coefficients")
        pred_plot = gr.Plot(label="📈 Actual vs Predicted")

    predict_btn.click(fn=predict_and_update, inputs=input_components, outputs=[output_text, coef_plot, pred_plot])

demo.launch()
# python "Beginner 3rd task\BostonHouse.py"