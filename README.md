# BUAIIR Intern Deployment Example

A lightweight machine learning deployment example demonstrating how to serve a trained Iris classification model (`iris_model.joblib`) via a REST API using **FastAPI**.

---

## Project Structure

```text
buaiir_intern_deployment_example/
├── .gitignore
├── inference.py          # FastAPI application and prediction endpoints
├── iris_model.joblib     # Serialized scikit-learn Iris classification model
└── requirment.txt        # Python dependencies
```

---

## Prerequisites

- Python 3.8+
- `pip` (Python package installer)

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd buaiir_intern_deployment_example
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Linux/macOS
   venv\Scripts\activate           # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirment.txt
   ```

---

## Running the API

Start the FastAPI server using Uvicorn:

```bash
uvicorn inference:app --reload
```

Once running, the API will be available at `http://127.0.0.1:8000`.

### Interactive API Documentation
FastAPI automatically generates interactive documentation where you can test endpoints directly in your browser:
- **Swagger UI:** [http://127.0.0](http://127.0.0)
- **ReDoc:** [http://127.0.0](http://127.0.0)

---

## Example Usage

Send a `POST` request to the prediction endpoint (update the route and feature names to match your `inference.py` schema):

```bash
curl -X POST "http://127.0.0" \
     -H "Content-Type: application/json" \
     -d '{
           "sepal_length": 5.1,
           "sepal_width": 3.5,
           "petal_length": 1.4,
           "petal_width": 0.2
         }'
```

---

## License

This project is open-source and available for educational and internship training purposes.
