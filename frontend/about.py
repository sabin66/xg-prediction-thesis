import streamlit as st
from PIL import Image
icon = Image.open('icon.png')
st.title("About the project")
st.image(icon, width=400)

st.markdown("""
This app estimates **Expected Goals (xG)**, the probability that a shot
results in a goal, from a single photo of a shot situation.

It was built as an engineering thesis in Computer Science at the
West Pomeranian University of Technology in Szczecin.

Feel free to submit more functionality ideas [here](https://github.com/sabin66/xg-prediction-thesis/issues/new). 
Already working on automatic detection of goalkeeper position, and taking this position into account
for the xG prediction model.

### How it works
1. **Detection:** a YOLO model finds the ball in the uploaded image.
2. **Calibration:** pixel positions are mapped to real pitch coordinates.
3. **Geometry:** shot distance and angle are calculated.
4. **Prediction:** a model trained on historical shots returns the xG value.
**Note:** For calibration to work properly, try to attach an image with broadcast or similar camera view.

### Data
Shot data comes from [StatsBomb Open Data](https://github.com/statsbomb/open-data).

### Tech stack
Python, scikit-learn, YOLO, MLflow, Streamlit, Docker, Terraform, AWS
""")