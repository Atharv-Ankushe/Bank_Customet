import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the Random Forest model
MODEL_PATH = "Random_Forest_2.pkl"
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    model = None

# HTML Template with beautiful Tailwind CSS theme embedded directly
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Credit Risk & Churn Analytics Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        }
        .glass-panel {
            background: rgba(255, 255, 255, 0.03);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px rgba(255, 255, 255, 0.08) solid;
        }
        .glass-input {
            background: rgba(15, 23, 42, 0.6);
            border: 1px rgba(255, 255, 255, 0.15) solid;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .glass-input:focus {
            border-color: #818cf8;
            box-shadow: 0 0 15px rgba(129, 140, 248, 0.2);
            outline: none;
        }
    </style>
</head>
<body class="min-h-screen text-slate-100 antialiased selection:bg-indigo-500/30 selection:text-indigo-200">

    <div class="container mx-auto px-4 py-12 max-w-5xl">
        <header class="text-center mb-12 animate-fade-in">
            <div class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-indigo-500/10 border border-indigo-500/20 text-indigo-400 text-xs font-semibold uppercase tracking-wider mb-4">
                <span class="w-2 h-2 rounded-full bg-indigo-400 animate-pulse"></span> Predictive Engine v1.6.1
            </div>
            <h1 class="text-4xl md:text-5xl font-bold tracking-tight text-transparent bg-clip-text bg-gradient-to-r from-white via-slate-200 to-indigo-300">
                Customer Churn Intelligence Portal
            </h1>
            <p class="mt-3 text-slate-400 max-w-xl mx-auto text-sm md:text-base">
                Input customer metrics into our certified Random Forest framework to forecast retention probabilities instantly.
            </p>
        </header>

        {% if error %}
        <div class="mb-8 p-4 rounded-xl border border-rose-500/20 bg-rose-500/10 text-rose-300 text-sm flex items-center gap-3">
            <svg class="w-5 h-5 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>
            <div>{{ error }}</div>
        </div>
        {% endif %}

        <div class="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            <main class="lg:col-span-7 glass-panel rounded-3xl p-6 md:p-8 shadow-2xl">
                <h2 class="text-xl font-semibold text-white mb-6 flex items-center gap-2">
                    <svg class="w-5 h-5 text-indigo-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-3 7h3m-3 4h3m-6-4h.01M9 16h.01"/></svg>
                    Demographics & Profile Inputs
                </h2>
                
                <form method="POST" action="/" class="space-y-5">
                    <div class="grid grid-cols-1 sm:grid-cols-2 gap-5">
                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Credit Score</label>
                            <input type="number" name="credit_score" required min="300" max="850" value="{{ inputs.get('credit_score', 650) }}" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm">
                            <span class="text-[10px] text-slate-500 mt-1 block">Valid range: 300 - 850</span>
                        </div>

                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Age</label>
                            <input type="number" name="age" required min="18" max="100" value="{{ inputs.get('age', 38) }}" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm">
                            <span class="text-[10px] text-slate-500 mt-1 block">Valid range: 18 - 100</span>
                        </div>

                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Country</label>
                            <select name="country" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm appearance-none bg-slate-900">
                                <option value="0" {% if inputs.get('country') == '0' %}selected{% endif %}>France</option>
                                <option value="1" {% if inputs.get('country') == '1' %}selected{% endif %}>Germany</option>
                                <option value="2" {% if inputs.get('country') == '2' %}selected{% endif %}>Spain</option>
                            </select>
                        </div>

                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Gender</label>
                            <select name="gender" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm appearance-none bg-slate-900">
                                <option value="1" {% if inputs.get('gender') == '1' %}selected{% endif %}>Male</option>
                                <option value="0" {% if inputs.get('gender') == '0' %}selected{% endif %}>Female</option>
                            </select>
                        </div>

                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Tenure (Years)</label>
                            <input type="number" name="tenure" required min="0" max="20" value="{{ inputs.get('tenure', 5) }}" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm">
                        </div>

                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Products Owned</label>
                            <input type="number" name="products_number" required min="1" max="4" value="{{ inputs.get('products_number', 2) }}" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm">
                        </div>

                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Account Balance ($)</label>
                            <input type="number" step="0.01" name="balance" required min="0" value="{{ inputs.get('balance', 50000.00) }}" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm">
                        </div>

                        <div>
                            <label class="block text-xs font-medium text-slate-300 uppercase tracking-wider mb-1.5">Estimated Salary ($)</label>
                            <input type="number" step="0.01" name="estimated_salary" required min="0" value="{{ inputs.get('estimated_salary', 85000.00) }}" class="w-full px-4 py-2.5 rounded-xl text-white glass-input text-sm">
                        </div>
                    </div>

                    <div class="grid grid-cols-2 gap-4 pt-2">
                        <label class="flex items-center gap-3 p-3 rounded-xl bg-slate-900/40 border border-slate-800 cursor-pointer hover:bg-slate-900/70 transition">
                            <input type="checkbox" name="credit_card" value="1" {% if inputs.get('credit_card') == '1' or not inputs %}checked{% endif %} class="w-4 h-4 rounded text-indigo-600 focus:ring-indigo-500 bg-slate-900 border-slate-700">
                            <span class="text-xs text-slate-300 font-medium">Has Credit Card</span>
                        </label>
                        <label class="flex items-center gap-3 p-3 rounded-xl bg-slate-900/40 border border-slate-800 cursor-pointer hover:bg-slate-900/70 transition">
                            <input type="checkbox" name="active_member" value="1" {% if inputs.get('active_member') == '1' or not inputs %}checked{% endif %} class="w-4 h-4 rounded text-indigo-600 focus:ring-indigo-500 bg-slate-900 border-slate-700">
                            <span class="text-xs text-slate-300 font-medium">Active Member</span>
                        </label>
                    </div>

                    <button type="submit" class="w-full mt-4 py-3 px-6 rounded-xl bg-gradient-to-r from-indigo-500 to-purple-600 hover:from-indigo-600 hover:to-purple-700 text-white font-semibold text-sm shadow-lg shadow-indigo-500/20 transition-all duration-300 transform hover:-translate-y-0.5 active:translate-y-0 cursor-pointer">
                        Run Diagnostics Prediction
                    </button>
                </form>
            </main>

            <div class="lg:col-span-5 space-y-6">
                <div class="glass-panel rounded-3xl p-6 md:p-8 text-center min-h-[360px] flex flex-col justify-center items-center shadow-2xl relative overflow-hidden">
                    {% if prediction is not none %}
                        <div class="absolute -top-24 -right-24 w-48 h-48 rounded-full {% if prediction == 1 %}bg-rose-500/10{% else %}bg-emerald-500/10{% endif %} blur-3xl"></div>
                        
                        <span class="text-xs font-semibold text-slate-400 tracking-widest uppercase mb-2">Analysis Verdict</span>
                        
                        {% if prediction == 1 %}
                            <div class="w-20 h-20 rounded-full bg-rose-500/10 border border-rose-500/30 flex items-center justify-center text-rose-400 mb-6 animate-bounce">
                                <svg class="w-10 h-10" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>
                            </div>
                            <h3 class="text-3xl font-bold text-rose-400 tracking-tight">High Churn Risk</h3>
                            <p class="text-slate-300 text-xs px-4 mt-3 max-w-sm leading-relaxed">
                                System forecasts this account exhibits behaviors indicating high probabilities of departure. Intervention advised.
                            </p>
                        {% else %}
                            <div class="w-20 h-20 rounded-full bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center text-emerald-400 mb-6 animate-pulse">
                                <svg class="w-10 h-10" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
                            </div>
                            <h3 class="text-3xl font-bold text-emerald-400 tracking-tight">Customer Retained</h3>
                            <p class="text-slate-300 text-xs px-4 mt-3 max-w-sm leading-relaxed">
                                Profile demonstrates safe thresholds. Account behavior aligns reliably with continuing retention trends.
                            </p>
                        {% endif %}

                        <div class="w-full bg-slate-900/60 rounded-xl p-4 border border-slate-800 mt-8">
                            <div class="flex justify-between text-xs font-semibold mb-1">
                                <span class="text-slate-400">Churn Likelihood Score</span>
                                <span class="{% if prediction == 1 %}text-rose-400{% else %}text-emerald-400{% endif %}">{{ proba }}%</span>
                            </div>
                            <div class="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
                                <div class="h-full rounded-full transition-all duration-1000 {% if prediction == 1 %}bg-gradient-to-r from-rose-500 to-orange-500{% else %}bg-gradient-to-r from-emerald-500 to-teal-500{% endif %}" style="width: {{ proba }}%"></div>
                            </div>
                        </div>
                    {% else %}
                        <div class="text-slate-500 flex flex-col items-center">
                            <div class="w-16 h-16 rounded-2xl border border-dashed border-slate-700 flex items-center justify-center text-slate-400 mb-4">
                                <svg class="w-8 h-8 opacity-60" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M19.428 15.428a2 2 0 00-1.022-.547l-2.387-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z"/></svg>
                            </div>
                            <p class="text-sm font-medium text-slate-400">Awaiting Telemetry Data</p>
                            <p class="text-xs text-slate-500 max-w-[200px] mt-1 leading-normal">
                                Click prediction action to process neural feature arrays.
                            </p>
                        </div>
                    {% endif %}
                </div>
            </div>
        </div>
    </div>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    if not model:
        return render_template_string(
            HTML_TEMPLATE, 
            prediction=None, 
            inputs={}, 
            error="Core Framework Error: 'Random_Forest_2.pkl' not found locally on system directory path."
        )
    
    prediction = None
    proba = None
    inputs = {}
    
    if request.method == "POST":
        try:
            # Construct standard array metrics exactly matching pickle model's expected 10 input columns:
            # [credit_score, country, gender, age, tenure, balance, products_number, credit_card, active_member, estimated_salary]
            inputs = {
                "credit_score": float(request.form.get("credit_score", 0)),
                "country": float(request.form.get("country", 0)),
                "gender": float(request.form.get("gender", 0)),
                "age": float(request.form.get("age", 0)),
                "tenure": float(request.form.get("tenure", 0)),
                "balance": float(request.form.get("balance", 0)),
                "products_number": float(request.form.get("products_number", 0)),
                "credit_card": float(request.form.get("credit_card", 0)),
                "active_member": float(request.form.get("active_member", 0)),
                "estimated_salary": float(request.form.get("estimated_salary", 0))
            }
            
            # Map clean input values vector list matching pipeline specs
            features = [
                inputs["credit_score"],
                inputs["country"],
                inputs["gender"],
                inputs["age"],
                inputs["tenure"],
                inputs["balance"],
                inputs["products_number"],
                inputs["credit_card"],
                inputs["active_member"],
                inputs["estimated_salary"]
            ]
            
            features_array = np.array([features])
            
            # Compute classification models criteria outputs
            prediction = int(model.predict(features_array)[0])
            probabilities = model.predict_proba(features_array)[0]
            # Convert float probability to percentage format dynamically
            proba = round(probabilities[prediction] * 100, 1) if len(probabilities) > 1 else 100.0

        except Exception as e:
            return render_template_string(HTML_TEMPLATE, prediction=None, inputs=request.form, error=f"Prediction Fault: {str(e)}")

    return render_template_string(HTML_TEMPLATE, prediction=prediction, proba=proba, inputs=inputs, error=None)

if __name__ == "__main__":
    app.run(debug=True)
