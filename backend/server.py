from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import pandas as pd
import time
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from logger import log_message, LOG_MESSAGES
from app import (
    load_and_clean_data, create_training_data, train_ml_model,
    recommend_with_ml, check_interaction_nlp
)

app = Flask(__name__)
CORS(app)

model = None
df = None

def initialize_model():
    global model, df
    try:
        # Make sure this path is correct for your project folder structure
        filepath = "data/testtt01.csv" 
        df = load_and_clean_data(filepath)
        if df is None:
            log_message("❌ Failed to load dataset")
            return False
        # For performance, we can skip retraining the model on every server restart
        # if a model already exists. For now, we retrain each time.
        training_df = create_training_data(df)
        if training_df is None:
            log_message("❌ Failed to create training data")
            return False
        model = train_ml_model(training_df)
        log_message("✅ Model initialized successfully.")
        return True
    except Exception as e:
        log_message(f"❌ Error initializing model: {e}")
        return False

# --- ALL API ENDPOINTS ---

@app.route('/api/log-stream')
def log_stream():
    def generate():
        processed_logs_count = 0
        while True:
            if len(LOG_MESSAGES) > processed_logs_count:
                for msg in LOG_MESSAGES[processed_logs_count:]:
                    yield f"data: {msg}\n\n"
                processed_logs_count = len(LOG_MESSAGES)
            time.sleep(0.5)
    return Response(generate(), mimetype='text/event-stream')

@app.route('/api/drugs', methods=['GET'])
def get_drugs():
    """Provides the list of all drugs for the dropdown menus."""
    if df is None:
        return jsonify({'error': 'Dataset not loaded'}), 500
    try:
        drugs_list = df.to_dict('records')
        for drug in drugs_list:
            for key, value in drug.items():
                if pd.isna(value):
                    drug[key] = None
        return jsonify({'drugs': drugs_list, 'total_count': len(drugs_list)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/drug-stats', methods=['GET'])
def get_drug_stats():
    """Provides the numbers for the KPI cards at the top of the dashboard."""
    if df is None:
        return jsonify({'error': 'Dataset not loaded'}), 500
    try:
        stats = {
            'total_drugs': len(df),
            'avg_pmpm': float(df['pmpm_cost'].mean()) if 'pmpm_cost' in df.columns else 0,
            'therapeutic_classes': df['therapeutic_class'].nunique() if 'therapeutic_class' in df.columns else 0,
            'states_covered': df['state'].nunique() if 'state' in df.columns else 0,
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommend', methods=['POST'])
def get_recommendations():
    """Handles the main recommendation logic."""
    if model is None or df is None:
        return jsonify({'error': 'Model or dataset not loaded'}), 500
    try:
        data = request.get_json()
        drug_names = [name.strip().upper() for name in data.get('drug_names', [])]
        if not drug_names:
            return jsonify({'error': 'No drug names provided'}), 400
        
        original_drugs = df[df['drug_name'].isin(drug_names)]
        if original_drugs.empty:
            return jsonify({'error': f"Could not find the drug(s): {', '.join(drug_names)} in the dataset."}), 404
        
        recommended_drugs = recommend_with_ml(model, original_drugs.to_dict('records'), df)
        
        if recommended_drugs is None:
            return jsonify({
                'error': f"No suitable alternative could be found for '{drug_names[0]}'. This can happen if the drug has a TE Code of 'NA'.",
                'original_drugs': original_drugs.to_dict('records')
            }), 200
            
        result = {'original_drugs': original_drugs.to_dict('records'), 'recommended_drugs': recommended_drugs, 'analysis': {}}
        
        if len(recommended_drugs) == 1:
            orig = original_drugs.iloc[0]
            rec = recommended_drugs[0]
            cost_saving = float(orig['pmpm_cost'] - rec['pmpm_cost'])
            percentage_saving = (cost_saving / orig['pmpm_cost']) * 100 if orig['pmpm_cost'] > 0 else 0
            result['analysis'] = {
                'type': 'single_drug',
                'cost_saving_per_member': cost_saving,
                'percentage_saving': percentage_saving
            }
        elif len(recommended_drugs) >= 2:
            orig1, orig2 = original_drugs.iloc[0], original_drugs.iloc[1]
            rec1, rec2 = recommended_drugs
            total_orig_cost = float(orig1['pmpm_cost'] + orig2['pmpm_cost'])
            total_rec_cost = float(rec1['pmpm_cost'] + rec2['pmpm_cost'])
            total_saving = total_orig_cost - total_rec_cost
            percentage_saving = (total_saving / total_orig_cost) * 100 if total_orig_cost > 0 else 0
            interaction_risk, interaction_desc = check_interaction_nlp(rec1, rec2)
            result['analysis'] = {
                'type': 'combination',
                'total_cost_saving': total_saving,
                'percentage_saving': percentage_saving,
                'interaction_risk': interaction_risk,
                'interaction_description': interaction_desc
            }
        return jsonify(result)
    except Exception as e:
        log_message(f"SERVER ERROR on /api/recommend: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    log_message("🚀 Starting PBM ML Server...")
    if initialize_model():
        log_message("✅ Server ready!")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        log_message("❌ Failed to initialize server.")