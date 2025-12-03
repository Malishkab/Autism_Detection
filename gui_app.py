import gradio as gr
import numpy as np
import pickle

# ----------------------------
# LOAD MODEL + PREPROCESSORS
# ----------------------------
with open("asd_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("preprocessors.pkl", "rb") as f:
    prep = pickle.load(f)

oe = prep["ordinal_encoder"]
scaler = prep["scaler"]
obj_cols = prep["obj_cols"]
float_cols = prep["float_cols"]

print("Encoder categories:", oe.categories_)  # TO SEE EXACT VALUES


def predict_asd(
    gender, region, jaundice, family_asd, who_completed,
    Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8, Q9, Q10,
    age_mons, score10
):

    input_dict = {
        "Gender": gender,
        "Region": region,
        "Jaundice": jaundice,
        "Family_mem_with_ASD": family_asd,
        "Who completed the test": who_completed,

        "Q1": Q1, "Q2": Q2, "Q3": Q3, "Q4": Q4, "Q5": Q5,
        "Q6": Q6, "Q7": Q7, "Q8": Q8, "Q9": Q9, "Q10": Q10,

        "Age in Months": age_mons,
        "Score out of 10": score10
    }

    cat_vals = np.array([[input_dict[col] for col in obj_cols]])
    float_vals = np.array([[input_dict[col] for col in float_cols]])

    cat_encoded = oe.transform(cat_vals)
    float_encoded = scaler.transform(float_vals)

    final_input = np.hstack((cat_encoded, float_encoded))

    result = model.predict(final_input)[0]

    return "LOW RISK" if result == 1 else "HIGH RISK"


# GUI OPTIONS FROM THE DATASET (correct!)
gender_options = oe.categories_[0].tolist()     # ['m','f']
region_options = oe.categories_[1].tolist()     # ['middle eastern','asian',...]
jaundice_options = oe.categories_[2].tolist()   # ['yes','no']
family_options = oe.categories_[3].tolist()     # ['no','family member']
who_options = oe.categories_[4].tolist()        # ['family member', ...]

interface = gr.Interface(
    fn=predict_asd,
    inputs=[
        gr.Dropdown(gender_options, label="Gender"),
        gr.Dropdown(region_options, label="Region"),
        gr.Dropdown(jaundice_options, label="Jaundice"),
        gr.Dropdown(family_options, label="Family Member with ASD"),
        gr.Dropdown(who_options, label="Who completed the test"),

        gr.Slider(0, 1, step=1, label="Q1"),
        gr.Slider(0, 1, step=1, label="Q2"),
        gr.Slider(0, 1, step=1, label="Q3"),
        gr.Slider(0, 1, step=1, label="Q4"),
        gr.Slider(0, 1, step=1, label="Q5"),
        gr.Slider(0, 1, step=1, label="Q6"),
        gr.Slider(0, 1, step=1, label="Q7"),
        gr.Slider(0, 1, step=1, label="Q8"),
        gr.Slider(0, 1, step=1, label="Q9"),
        gr.Slider(0, 1, step=1, label="Q10"),

        gr.Number(label="Age in Months"),
        gr.Number(label="Score out of 10"),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Autism Early Screening System"
)

interface.launch()
