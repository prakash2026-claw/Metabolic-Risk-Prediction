import pandas as pd
from pycaret.classification import load_model, predict_model
import streamlit as st
import streamlit.components.v1 as components

# Set page configurations
st.set_page_config(page_title="Metabolic Risk Predictor", layout="wide")

# 1. Load the trained PyCaret model (cached so it only loads once)
@st.cache_resource
def get_model():
    # Make sure model is in the same directory as this script
    # metabolic_risk
    return load_model("metaboli_risk_v0")

model = get_model()

st.title("🏥 Metabolic Risk Prediction Dashboard")
#st.link_button("Go to kaggle completion page", "https://www.kaggle.com/competitions/prediksi-biaya-operasional-cabang-odp-b-2-2026")
st.write("Visit [Kaggle competition page](https://www.kaggle.com/competitions/ahoe-metabolic-risk-benchmark) for more details.")

metabolic_risk_sample_train = pd.read_csv("metabolic_risk_sample_train.csv")
metabolic_risk_sample_test = pd.read_csv("metabolic_risk_sample_test.csv")




with st.expander("View Sample Train Data"):
    st.info("chose rows from below selection box to test model")
    st.dataframe(metabolic_risk_sample_train, hide_index=True, use_container_width=True)

with st.expander("View Sample Unseen Data"):
    st.info("chose rows from below selection box to test model")
    st.dataframe(metabolic_risk_sample_test, hide_index=True, use_container_width=True)

# st.write("Fill out the client realted details below to check the Metabolic Risk prediction.")


# 1. Let user choose between Train or Test sample
dataset_choice = st.radio("Choose dataset:", ["Train", "Test"], horizontal=True)
sample_df = metabolic_risk_sample_train if dataset_choice == "Train" else metabolic_risk_sample_test

# sample_df = elec_gen_sample_train  #for only train case. for both cases see above.

# 2. Let the user pick a row index
selected_idx = st.selectbox("Select a row to predict:", sample_df.index)
selected_row = sample_df.loc[selected_idx]

# 1. Reserve a spot ABOVE the form
result_box0 = st.empty()

left_col, right_col = st.columns([2, 1])

with left_col:
    # 1. Reserve a spot ABOVE the form
    result_box = st.empty()

with right_col:
    # 3. Dynamically build the form with all columns from that row
    with st.form("prediction_form"):

        with result_box0.container():
            # Submit button for the form
            submit_button = st.form_submit_button(label="Predict",type="primary",icon=":material/send:",use_container_width=True)
            
        st.write("Selected data is ...",dataset_choice,", row is...",selected_idx)
        
        user_inputs = {}
        
        for col in sample_df.columns:
            val = selected_row[col]
            is_null = pd.isna(val)
            
            if pd.api.types.is_integer_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else int(val), step=1)
            elif pd.api.types.is_float_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else float(val), step=0.01)
            else:
                user_inputs[col] = st.text_input(col, value="" if is_null else str(val)) 
    
        # # Submit button for the form  #this button moved to top of form.
        # submit_button = st.form_submit_button("Predict")

# 3. Handle Prediction Logic upon form submission
if submit_button:
    # Compile the form inputs into a dictionary matching your PyCaret model's features
    # input_data = {'Gender': Gender,'Driving_License': Driving_License,'Region_Code': Region_Code,'Previously_Insured': Previously_Insured,'Vehicle_Age': Vehicle_Age,'Vehicle_Damage': Vehicle_Damage,'Policy_Sales_Channel': Policy_Sales_Channel,'Vintage': Vintage,'Age': Age,'Annual_Premium': Annual_Premium}    
    
    # Convert input dict to DataFrame
    df = pd.DataFrame([user_inputs])
    
    # with st.spinner("Calculating risk..."):
    with result_box.container():
        # Make the prediction using PyCaret
        predictions = predict_model(model, data=df,round=2,raw_score=True)
        # predictions = predict_model(model, data=df,round=2)
        prediction_label = predictions["prediction_label"].iloc[0]
        prediction_score_1 = predictions["prediction_score_1"].iloc[0]
        prediction_score_0 = predictions["prediction_score_0"].iloc[0]
        
        # Display the result to the user
        st.success("### Prediction Complete!")
        st.metric(label="Metabolic Risk Result", value=f"Response: {prediction_label}")
        # st.metric(label="Risk Status Result", value=f"Class: {prediction_label}")
        st.metric(label="Prediction Confidence Scores", value=f"Class 0 Score:{prediction_score_0}, Class 1 Score:{prediction_score_1}")
        st.info("Few useful plots:")
        st.image("metabolic_risk_feature.png")
        st.image("metabolic_risk_error.png")
        st.image("metabolic_risk_cr.png")
      
