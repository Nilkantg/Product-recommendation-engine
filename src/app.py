from flask import Flask, render_template, request, jsonify 
import pandas as pd
import json
import os
from openai import OpenAI 
import logging
from google.cloud import bigquery
from google.oauth2 import service_account
from google.cloud.exceptions import GoogleCloudError
from dotenv import load_dotenv
load_dotenv()

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)

# --- API Key and OpenAI Client Configuration ---
api_key = os.environ.get("OPENAI_API_KEY")
credentials_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
project_id = os.environ.get("PROJECT_ID")

client = None
if not api_key:
    logging.warning("OPENAI_API_KEY environment variable is not set. The application will not be able to connect to the model.")
else:
    try:
        client = OpenAI(api_key=api_key) 
        logging.info("OpenAI client configured successfully.")
    except Exception as e:
        logging.error(f"Error configuring OpenAI client: {e}", exc_info=True)
        client = None

# Initialize BigQuery client
client_bq = None
if not credentials_path:
    logging.error("GOOGLE_APPLICATION_CREDENTIALS environment variable is not set. The application will not be able to connect to BigQuery.")
else:
    try:
        credentials = service_account.Credentials.from_service_account_file(credentials_path)
        client_bq = bigquery.Client(credentials=credentials, project=credentials.project_id)
        logging.info("BigQuery client configured successfully.")
    except GoogleCloudError as e:
        logging.error(f"Error configuring BigQuery client: {e}", exc_info=True)
        client_bq = None

# --- Data Loading (Cluster Metrics) ---
cluster_descriptions = {}
try:
    current_dir = "Metrics"
    with open(os.path.join(current_dir, 'cluster_description.json'), 'r') as f:
        cluster_descriptions = json.load(f)
    logging.info("Successfully loaded cluster description data.")
except FileNotFoundError:
    logging.error("FATAL: 'cluster_description.json' not found. The application cannot start without it.", exc_info=True)
    raise
except json.JSONDecodeError:
    logging.error("FATAL: 'cluster_description.json' is not a valid JSON file.", exc_info=True)
    raise

# Cluster Mapping with full BigQuery table paths
cluster_map = {
    "high_earners": {
        "name": "High Earners and Highly Educated",
        "cluster_id": "Cluster3",
        "table_name": "arched-champion-471307-d6.customer_clusters.high_earners"
    },
    "skilled_labours": {
        "name": "Retires and Skilled Labours",
        "cluster_id": "Cluster1",
        "table_name": "arched-champion-471307-d6.customer_clusters.skilled_labours"
    },
    "low_earners": {
        "name": "Services and Admin Low Earners",
        "cluster_id": "Cluster2",
        "table_name": "arched-champion-471307-d6.customer_clusters.low_earners"
    }
}

@app.route('/')
def index():
    """Renders the main page of the application (index.html)."""
    logging.info("Serving index.html")
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    """Generates product recommendations based on the selected customer cluster using BigQuery."""
    if not client:
        logging.error("A recommendation was requested, but the OpenAI client is not configured.")
        return jsonify({'error': 'Generative AI model is not configured. The API key may be missing or invalid.'}), 500
    if not client_bq:
        logging.error("A recommendation was requested, but the BigQuery client is not configured.")
        return jsonify({'error': 'BigQuery client is not configured.'}), 500

    try:
        data = request.get_json()
        cluster_key = data.get('cluster')
        logging.info(f"Received recommendation request for cluster: '{cluster_key}'")

        if not cluster_key or cluster_key not in cluster_map:
            logging.warning("Recommendation request received with invalid or no cluster selected.")
            return jsonify({'error': 'Invalid cluster selection.'}), 400

        cluster_info = cluster_map[cluster_key]
        cluster_name = cluster_info["name"]
        cluster_id = cluster_info["cluster_id"]
        table_name = cluster_info["table_name"]

        # Query BigQuery for cluster data 
        query = f"""
        SELECT age, job, education, balance, housing
        FROM `{table_name}`
        LIMIT 2000
        """
        logging.info(f"Executing BigQuery query for table: {table_name}")
        query_job = client_bq.query(query)
        cluster_data = query_job.to_dataframe()
        logging.info(f"Successfully fetched data for '{cluster_key}' from BigQuery.")

        # Extract metrics for this cluster
        cluster_metrics = {key: value.get(f"{cluster_id} (%)", "N/A") for key, value in cluster_descriptions.items()}

        prompt = f"""
        You are an expert marketing analyst. Your task is to recommend 5 specific financial or consumer products for a customer segment based on the provided data.

        **Customer Segment:** {cluster_name}

        **Segment Data Sample (first 5 rows):**
        ```
        {cluster_data.to_string()}
        ```

        **Key Metrics for This Cluster:**
        ```
        {json.dumps(cluster_metrics, indent=2)}
        ```

        **Instructions:**
        Based on all the provided data, analyze the '{cluster_name}' segment. 
        Recommend a list of 5 specific products tailored to this group. 
        For each product, provide a brief (1-2 sentence) justification for why it's a good fit for these customers.
        Format the output as a JSON object with a 'recommendations' key containing a list of objects, each with 'product' and 'justification' fields.
        """

        logging.info(f"Sending prompt to OpenAI for model 'gpt-5-nano-2025-08-07'.")
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        recommendation_text = response.choices[0].message.content
        recommendations = json.loads(recommendation_text)
        logging.info(f"Successfully generated recommendation for cluster: '{cluster_key}'.")

        return jsonify(recommendations)

    except GoogleCloudError as e:
        logging.error(f"BigQuery error: {e}", exc_info=True)
        return jsonify({'error': f'Error fetching data from BigQuery: {str(e)}'}), 500
    except Exception as e:
        logging.error(f"An internal error occurred while generating recommendations: {e}", exc_info=True)
        return jsonify({'error': 'An internal error occurred while generating recommendations.'}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    logging.info(f"Starting Flask app for local development on port {port}")
    app.run(host='0.0.0.0', port=port, debug=False)
