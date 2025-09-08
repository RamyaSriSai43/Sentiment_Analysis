
#!/bin/bash
# Optional helper to set up virtual env and run the app locally
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd app
streamlit run app.py
