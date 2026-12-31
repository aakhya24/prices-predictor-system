import os

import mlflow.sklearn
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request


MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "mlruns/0/37fd669970544f8ca4bbc9dc7f821cf6/artifacts/model",
)

app = Flask(__name__)
model = mlflow.sklearn.load_model(MODEL_PATH)

preprocessor = model.named_steps.get("preprocessor")
feature_names = getattr(model, "feature_names_in_", None)
if feature_names is None and preprocessor is not None:
    feature_names = getattr(preprocessor, "feature_names_in_", None)
if feature_names is None:
    raise RuntimeError("The loaded model does not expose its input feature names")

categorical_options = {}
categorical_examples = {}
numeric_examples = {}
for name, transformer, columns in getattr(preprocessor, "transformers_", []):
    encoder = getattr(transformer, "named_steps", {}).get("onehot")
    if encoder is not None and hasattr(encoder, "categories_"):
        categorical_options.update(
            {
                column: [value for value in options if value is not None]
                for column, options in zip(columns, encoder.categories_)
            }
        )
        categorical_examples.update(
            zip(columns, transformer.named_steps["imputer"].statistics_)
        )
    elif name == "num":
        numeric_examples.update(zip(columns, transformer.statistics_))

FIELD_PRESENTATION = {
    "Order": ("Basic details", "Source record number", "Observation number in the source dataset.", "Record number"),
    "PID": ("Basic details", "Parcel ID", "Parcel identification number assigned by the assessor.", "Parcel ID"),
    "MS SubClass": ("Basic details", "Dwelling type", "Code identifying the type of dwelling sold.", "Dwelling type code"),
    "MS Zoning": ("Basic details", "Zoning classification", "General zoning classification of the sale.", "Category"),
    "Street": ("Basic details", "Road access", "Type of road access to the property.", "Category"),
    "Alley": ("Basic details", "Alley access", "Type of alley access to the property.", "Category"),
    "Lot Shape": ("Basic details", "Lot shape", "General shape of the property.", "Category"),
    "Land Contour": ("Basic details", "Land contour", "Flatness or contour of the property.", "Category"),
    "Utilities": ("Basic details", "Utilities", "Type of utilities available at the property.", "Category"),
    "Lot Config": ("Basic details", "Lot configuration", "How the lot is configured.", "Category"),
    "Land Slope": ("Basic details", "Land slope", "Slope of the property.", "Category"),
    "Neighborhood": ("Basic details", "Neighborhood", "Physical location within Ames city limits.", "Neighborhood"),
    "Condition 1": ("Basic details", "Nearby condition", "Proximity to a nearby street, railroad, or other condition.", "Category"),
    "Condition 2": ("Basic details", "Additional nearby condition", "Additional proximity condition, if one is present.", "Category"),
    "Bldg Type": ("Basic details", "Building type", "Type of dwelling building.", "Category"),
    "House Style": ("Basic details", "House style", "Style of the dwelling.", "Category"),
    "Overall Qual": ("Basic details", "Overall quality", "Rating of the house's overall material and finish.", "Rating (1-10)"),
    "Overall Cond": ("Basic details", "Overall condition", "Rating of the house's overall condition.", "Rating (1-10)"),
    "Year Built": ("Basic details", "Year built", "Year the original construction was completed.", "Year"),
    "Year Remod/Add": ("Basic details", "Year remodeled or added", "Year remodeled or added; same as the build year if unchanged.", "Year"),
    "Roof Style": ("Basic details", "Roof style", "Type of roof.", "Category"),
    "Roof Matl": ("Basic details", "Roof material", "Material used for the roof.", "Category"),
    "Exterior 1st": ("Basic details", "Main exterior covering", "Primary exterior covering on the house.", "Category"),
    "Exterior 2nd": ("Basic details", "Additional exterior covering", "Additional exterior covering, if more than one is present.", "Category"),
    "Mas Vnr Type": ("Basic details", "Masonry veneer type", "Type of masonry veneer on the house.", "Category"),
    "Exter Qual": ("Basic details", "Exterior material quality", "Quality rating of the exterior material.", "Rating"),
    "Exter Cond": ("Basic details", "Exterior material condition", "Current condition rating of the exterior material.", "Rating"),
    "Foundation": ("Basic details", "Foundation type", "Type of foundation.", "Category"),
    "Heating": ("Basic details", "Heating type", "Type of heating system.", "Category"),
    "Heating QC": ("Basic details", "Heating quality", "Quality and condition rating of the heating system.", "Rating"),
    "Central Air": ("Basic details", "Central air conditioning", "Whether the property has central air conditioning.", "Yes or no"),
    "Electrical": ("Basic details", "Electrical system", "Type of electrical system.", "Category"),
    "Lot Frontage": ("Size", "Lot frontage", "Linear length of street connected to the property.", "Feet"),
    "Lot Area": ("Size", "Lot area", "Total area of the lot.", "Square feet"),
    "Mas Vnr Area": ("Size", "Masonry veneer area", "Area of masonry veneer on the house.", "Square feet"),
    "1st Flr SF": ("Size", "First-floor area", "Area of the first floor.", "Square feet"),
    "2nd Flr SF": ("Size", "Second-floor area", "Area of the second floor.", "Square feet"),
    "Low Qual Fin SF": ("Size", "Low-quality finished area", "Low-quality finished floor area across all floors.", "Square feet"),
    "Gr Liv Area": ("Size", "Above-ground living area", "Living area above ground level.", "Square feet"),
    "Full Bath": ("Rooms", "Full bathrooms", "Full bathrooms above ground.", "Bathrooms"),
    "Half Bath": ("Rooms", "Half bathrooms", "Half bathrooms above ground.", "Bathrooms"),
    "Bedroom AbvGr": ("Rooms", "Above-ground bedrooms", "Bedrooms above ground; basement bedrooms are not included.", "Bedrooms"),
    "Kitchen AbvGr": ("Rooms", "Above-ground kitchens", "Kitchens above ground.", "Kitchens"),
    "Kitchen Qual": ("Rooms", "Kitchen quality", "Rating of the kitchen quality.", "Rating"),
    "TotRms AbvGrd": ("Rooms", "Above-ground rooms", "Total rooms above ground; bathrooms are not included.", "Rooms"),
    "Functional": ("Rooms", "Home functionality", "Functionality rating; typical unless deductions are warranted.", "Category"),
    "Fireplaces": ("Rooms", "Fireplaces", "Number of fireplaces.", "Fireplaces"),
    "Fireplace Qu": ("Rooms", "Fireplace quality", "Quality rating of the fireplace.", "Rating"),
    "Bsmt Qual": ("Basement", "Basement height rating", "Rating of the basement height.", "Category"),
    "Bsmt Cond": ("Basement", "Basement condition", "General condition rating of the basement.", "Category"),
    "Bsmt Exposure": ("Basement", "Basement exposure", "Exposure of walkout or garden-level basement walls.", "Category"),
    "BsmtFin Type 1": ("Basement", "Main finished area type", "Rating of the basement's first finished area type.", "Category"),
    "BsmtFin SF 1": ("Basement", "Main finished basement area", "Finished basement area of type 1.", "Square feet"),
    "BsmtFin Type 2": ("Basement", "Additional finished area type", "Rating of a second finished basement area type, if present.", "Category"),
    "BsmtFin SF 2": ("Basement", "Additional finished basement area", "Finished basement area of type 2.", "Square feet"),
    "Bsmt Unf SF": ("Basement", "Unfinished basement area", "Unfinished basement floor area.", "Square feet"),
    "Total Bsmt SF": ("Basement", "Total basement area", "Total basement floor area.", "Square feet"),
    "Bsmt Full Bath": ("Basement", "Basement full bathrooms", "Full bathrooms in the basement.", "Bathrooms"),
    "Bsmt Half Bath": ("Basement", "Basement half bathrooms", "Half bathrooms in the basement.", "Bathrooms"),
    "Garage Type": ("Garage", "Garage location", "Location or type of garage.", "Category"),
    "Garage Yr Blt": ("Garage", "Year garage was built", "Year the garage was built.", "Year"),
    "Garage Finish": ("Garage", "Garage interior finish", "Interior finish of the garage.", "Category"),
    "Garage Cars": ("Garage", "Garage capacity", "Garage size measured by car capacity.", "Cars"),
    "Garage Area": ("Garage", "Garage area", "Size of the garage.", "Square feet"),
    "Garage Qual": ("Garage", "Garage quality", "Quality rating of the garage.", "Rating"),
    "Garage Cond": ("Garage", "Garage condition", "Condition rating of the garage.", "Rating"),
    "Paved Drive": ("Outdoor", "Driveway surface", "Whether the driveway is paved, partly paved, or dirt/gravel.", "Category"),
    "Wood Deck SF": ("Outdoor", "Wood deck area", "Area of the wood deck.", "Square feet"),
    "Open Porch SF": ("Outdoor", "Open porch area", "Area of open porches.", "Square feet"),
    "Enclosed Porch": ("Outdoor", "Enclosed porch area", "Area of enclosed porches.", "Square feet"),
    "3Ssn Porch": ("Outdoor", "Three-season porch area", "Area of three-season porches.", "Square feet"),
    "Screen Porch": ("Outdoor", "Screened porch area", "Area of screened porches.", "Square feet"),
    "Pool Area": ("Outdoor", "Pool area", "Area of the pool.", "Square feet"),
    "Pool QC": ("Outdoor", "Pool quality", "Quality rating of the pool.", "Rating"),
    "Fence": ("Outdoor", "Fence quality", "Quality rating of the fence.", "Category"),
    "Misc Feature": ("Outdoor", "Other property feature", "Property feature not covered by the other categories.", "Category"),
    "Misc Val": ("Outdoor", "Other feature value", "Value of the miscellaneous property feature.", "US dollars"),
    "Mo Sold": ("Sale info", "Month sold", "Month the property was sold.", "Month (1-12)"),
    "Yr Sold": ("Sale info", "Year sold", "Year the property was sold.", "Year"),
    "Sale Type": ("Sale info", "Sale type", "Type of sale.", "Category"),
    "Sale Condition": ("Sale info", "Sale condition", "Condition or circumstances of the sale.", "Category"),
}

CATEGORY_LABELS = {
    "Street": {"Grvl": "Gravel", "Pave": "Paved"},
    "Alley": {"Grvl": "Gravel", "Pave": "Paved"},
    "Lot Shape": {"Reg": "Regular", "IR1": "Slightly irregular", "IR2": "Moderately irregular", "IR3": "Irregular"},
    "Land Contour": {"Lvl": "Near flat or level", "Bnk": "Banked", "HLS": "Hillside", "Low": "Depression"},
    "Utilities": {"AllPub": "All public utilities", "NoSewr": "No sewer", "NoSeWa": "No sewer or water"},
    "Lot Config": {"Inside": "Inside lot", "Corner": "Corner lot", "CulDSac": "Cul-de-sac", "FR2": "Frontage on 2 sides", "FR3": "Frontage on 3 sides"},
    "Land Slope": {"Gtl": "Gentle", "Mod": "Moderate", "Sev": "Severe"},
    "Neighborhood": {
        "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
        "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
        "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert", "Greens": "Greens",
        "GrnHill": "Green Hills", "IDOTRR": "Iowa DOT and Rail Road", "Landmrk": "Landmark",
        "MeadowV": "Meadow Village", "Mitchel": "Mitchell", "NAmes": "North Ames",
        "NPkVill": "Northpark Villa", "NWAmes": "Northwest Ames", "NoRidge": "Northridge",
        "NridgHt": "Northridge Heights", "OldTown": "Old Town", "SWISU": "South & West of Iowa State University",
        "Sawyer": "Sawyer", "SawyerW": "Sawyer West", "Somerst": "Somerset",
        "StoneBr": "Stone Brook", "Timber": "Timberland", "Veenker": "Veenker",
    },
    "Condition 1": {
        "Artery": "Adjacent to arterial street", "Feedr": "Adjacent to feeder street", "Norm": "Normal",
        "RRNn": "Within 200 ft of north-south railroad", "RRAn": "Adjacent to north-south railroad",
        "PosN": "Near positive off-site feature", "PosA": "Adjacent to positive off-site feature",
        "RRNe": "Within 200 ft of east-west railroad", "RRAe": "Adjacent to east-west railroad",
    },
    "Condition 2": {
        "Artery": "Adjacent to arterial street", "Feedr": "Adjacent to feeder street", "Norm": "Normal",
        "RRNn": "Within 200 ft of north-south railroad", "RRAn": "Adjacent to north-south railroad",
        "PosN": "Near positive off-site feature", "PosA": "Adjacent to positive off-site feature",
        "RRNe": "Within 200 ft of east-west railroad", "RRAe": "Adjacent to east-west railroad",
    },
    "Bldg Type": {
        "1Fam": "Single-family detached", "2fmCon": "Two-family conversion", "Duplex": "Duplex",
        "TwnhsE": "Townhouse end unit",
    },
    "House Style": {
        "1Story": "One story", "1.5Fin": "1.5 story, finished", "1.5Unf": "1.5 story, unfinished",
        "2Story": "Two story", "2.5Fin": "2.5 story, finished", "2.5Unf": "2.5 story, unfinished",
        "SFoyer": "Split foyer", "SLvl": "Split level",
    },
    "Roof Style": {"Flat": "Flat", "Gable": "Gable", "Gambrel": "Gambrel (barn)", "Hip": "Hip", "Mansard": "Mansard", "Shed": "Shed"},
    "Roof Matl": {
        "ClyTile": "Clay or tile", "CompShg": "Standard composite shingle", "Membran": "Membrane",
        "Metal": "Metal", "Roll": "Roll", "Tar&Grv": "Gravel and tar", "WdShake": "Wood shakes",
        "WdShngl": "Wood shingles",
    },
    "Exterior 1st": {
        "AsbShng": "Asbestos shingles", "AsphShn": "Asphalt shingles", "BrkComm": "Common brick",
        "BrkFace": "Brick face", "CBlock": "Cinder block", "CemntBd": "Cement board",
        "HdBoard": "Hard board", "ImStucc": "Imitation stucco", "MetalSd": "Metal siding",
        "Plywood": "Plywood", "PreCast": "Precast", "Stone": "Stone", "Stucco": "Stucco",
        "VinylSd": "Vinyl siding", "Wd Sdng": "Wood siding", "WdShing": "Wood shingles",
    },
    "Exterior 2nd": {
        "AsbShng": "Asbestos shingles", "AsphShn": "Asphalt shingles", "Brk Cmn": "Common brick",
        "BrkFace": "Brick face", "CBlock": "Cinder block", "CmentBd": "Cement board",
        "HdBoard": "Hard board", "ImStucc": "Imitation stucco", "MetalSd": "Metal siding",
        "Plywood": "Plywood", "PreCast": "Precast", "Stone": "Stone", "Stucco": "Stucco",
        "VinylSd": "Vinyl siding", "Wd Sdng": "Wood siding", "Wd Shng": "Wood shingles",
    },
    "Mas Vnr Type": {"BrkCmn": "Common brick", "BrkFace": "Brick face", "CBlock": "Cinder block", "Stone": "Stone"},
    "Exter Qual": {"Ex": "Excellent", "Gd": "Good", "TA": "Average or typical", "Fa": "Fair", "Po": "Poor"},
    "Exter Cond": {"Ex": "Excellent", "Gd": "Good", "TA": "Average or typical", "Fa": "Fair", "Po": "Poor"},
    "Foundation": {"BrkTil": "Brick and tile", "CBlock": "Cinder block", "PConc": "Poured concrete", "Slab": "Slab", "Stone": "Stone", "Wood": "Wood"},
    "Bsmt Qual": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical", "Fa": "Fair", "Po": "Poor"},
    "Bsmt Cond": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical", "Fa": "Fair", "Po": "Poor"},
    "Bsmt Exposure": {"Gd": "Good exposure", "Av": "Average exposure", "Mn": "Minimum exposure", "No": "No exposure"},
    "BsmtFin Type 1": {"GLQ": "Good living quarters", "ALQ": "Average living quarters", "BLQ": "Below-average living quarters", "Rec": "Average rec room", "LwQ": "Low quality", "Unf": "Unfinished"},
    "BsmtFin Type 2": {"GLQ": "Good living quarters", "ALQ": "Average living quarters", "BLQ": "Below-average living quarters", "Rec": "Average rec room", "LwQ": "Low quality", "Unf": "Unfinished"},
    "Heating": {"Floor": "Floor furnace", "GasA": "Gas forced-air furnace", "GasW": "Gas hot-water or steam", "Grav": "Gravity furnace", "OthW": "Other hot-water or steam", "Wall": "Wall furnace"},
    "Heating QC": {"Ex": "Excellent", "Gd": "Good", "TA": "Average or typical", "Fa": "Fair", "Po": "Poor"},
    "Central Air": {"N": "No", "Y": "Yes"},
    "Electrical": {"SBrkr": "Standard circuit breakers and Romex", "FuseA": "Fuse box over 60 AMP, Romex (average)", "FuseF": "60 AMP fuse box, mostly Romex (fair)", "FuseP": "60 AMP fuse box, mostly knob-and-tube (poor)", "Mix": "Mixed"},
    "Kitchen Qual": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical or average", "Fa": "Fair", "Po": "Poor"},
    "Functional": {"Typ": "Typical", "Min1": "Minor deductions 1", "Min2": "Minor deductions 2", "Mod": "Moderate deductions", "Maj1": "Major deductions 1", "Maj2": "Major deductions 2", "Sev": "Severely damaged", "Sal": "Salvage only"},
    "Fireplace Qu": {"Ex": "Excellent", "Gd": "Good", "TA": "Average", "Fa": "Fair", "Po": "Poor"},
    "Garage Type": {"2Types": "More than one garage type", "Attchd": "Attached", "Basment": "Basement garage", "BuiltIn": "Built-in", "CarPort": "Carport", "Detchd": "Detached"},
    "Garage Finish": {"Fin": "Finished", "RFn": "Rough finished", "Unf": "Unfinished"},
    "Garage Qual": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical or average", "Fa": "Fair", "Po": "Poor"},
    "Garage Cond": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical or average", "Fa": "Fair", "Po": "Poor"},
    "Paved Drive": {"Y": "Paved", "P": "Partly paved", "N": "Dirt or gravel"},
    "Pool QC": {"Ex": "Excellent", "Gd": "Good", "TA": "Average or typical", "Fa": "Fair"},
    "Fence": {"GdPrv": "Good privacy", "MnPrv": "Minimum privacy", "GdWo": "Good wood", "MnWw": "Minimum wood or wire"},
    "Misc Feature": {"Elev": "Elevator", "Gar2": "Second garage", "Othr": "Other", "Shed": "Shed over 100 sq ft", "TenC": "Tennis court"},
    "Sale Type": {
        "WD ": "Warranty deed - conventional", "CWD": "Warranty deed - cash", "VWD": "Warranty deed - VA loan",
        "New": "Newly constructed home", "COD": "Court officer deed or estate", "Con": "Contract, 15% down, regular terms",
        "ConLw": "Contract, low down payment and low interest", "ConLI": "Contract, low interest",
        "ConLD": "Contract, low down payment", "Oth": "Other",
    },
    "Sale Condition": {
        "Normal": "Normal sale", "Abnorml": "Abnormal sale (trade, foreclosure, or short sale)",
        "AdjLand": "Adjoining land purchase", "Alloca": "Allocation of linked properties",
        "Family": "Sale between family members", "Partial": "Home not completed when last assessed",
    },
}

MS_SUBCLASS_OPTIONS = [
    (20, "020 - 1-story, built 1946 or later"),
    (30, "030 - 1-story, built 1945 or earlier"),
    (40, "040 - 1-story with finished attic"),
    (45, "045 - 1.5-story, unfinished"),
    (50, "050 - 1.5-story, finished"),
    (60, "060 - 2-story, built 1946 or later"),
    (70, "070 - 2-story, built 1945 or earlier"),
    (75, "075 - 2.5-story"),
    (80, "080 - Split or multi-level"),
    (85, "085 - Split foyer"),
    (90, "090 - Duplex"),
    (120, "120 - 1-story planned development"),
    (150, "150 - 1.5-story planned development"),
    (160, "160 - 2-story planned development"),
    (180, "180 - Multi-level planned development"),
    (190, "190 - Two-family conversion"),
]

EXAMPLE_OVERRIDES = {
    "Order": "1",
    "PID": "526301100",
    "MS SubClass": MS_SUBCLASS_OPTIONS[0][1],
    "Alley": "No alley access",
    "Mas Vnr Type": "No masonry veneer",
}

NUMERIC_LIMITS = {
    "Order": {"min": 1, "max": 2930},
    "Overall Qual": {"min": 1, "max": 10},
    "Overall Cond": {"min": 1, "max": 10},
    "Year Built": {"min": 1872, "max": 2010},
    "Year Remod/Add": {"min": 1950, "max": 2010},
    "Garage Yr Blt": {"min": 1895, "max": 2010},
    "Mo Sold": {"min": 1, "max": 12},
    "Yr Sold": {"min": 2006, "max": 2010},
}

FORM_SECTIONS = [
    {"name": name, "description": description}
    for name, description in [
        ("Basic details", "A few identifiers and the property's location, style, and systems."),
        ("Size", "Lot, floor, and above-ground living areas."),
        ("Rooms", "Room counts, bathrooms, and interior features."),
        ("Basement", "Basement finish, size, quality, and bathrooms."),
        ("Garage", "Garage size, age, finish, and condition."),
        ("Outdoor", "Driveway, outdoor living space, and other features."),
        ("Sale info", "When and how the property was sold."),
    ]
]

if set(feature_names) != set(FIELD_PRESENTATION):
    missing = set(feature_names) - set(FIELD_PRESENTATION)
    extra = set(FIELD_PRESENTATION) - set(feature_names)
    raise RuntimeError(f"Form metadata does not match model features: missing={missing}, extra={extra}")

FORM_FIELDS = []
for name in feature_names:
    section, label, description, unit = FIELD_PRESENTATION[name]
    is_categorical = name in categorical_options
    options = [
        {
            "value": value,
            "label": (
                f"{value.strip()} - {CATEGORY_LABELS[name][value]}"
                if value in CATEGORY_LABELS.get(name, {})
                else value
            ),
        }
        for value in categorical_options.get(name, [])
    ]
    numeric = name in numeric_examples
    if name == "MS SubClass":
        options = [{"value": value, "label": label} for value, label in MS_SUBCLASS_OPTIONS]
        is_categorical = True
    example_value = (
        categorical_examples.get(name)
        if is_categorical and name != "MS SubClass"
        else numeric_examples.get(name)
    )
    if name == "Gr Liv Area" and example_value is not None:
        example_value = np.expm1(example_value)
    if name in EXAMPLE_OVERRIDES:
        example = EXAMPLE_OVERRIDES[name]
    elif example_value is None:
        example = options[0]["label"] if options else "Enter a value"
    elif isinstance(example_value, str):
        example = (
            f"{example_value} - {CATEGORY_LABELS.get(name, {}).get(example_value, '')}".rstrip(" -")
            if name in categorical_options
            else example_value
        )
    else:
        example = str(int(round(float(example_value))))
    limits = NUMERIC_LIMITS.get(name, {})
    if numeric and name not in ("Order", "PID"):
        limits = {"min": 0, **limits}
    FORM_FIELDS.append(
        {
            "name": name,
            "label": label,
            "description": description,
            "unit": unit,
            "section": section,
            "example": example,
            "options": options,
            "is_categorical": is_categorical,
            "is_numeric": numeric,
            "min": limits.get("min"),
            "max": limits.get("max"),
            "step": 1 if numeric else None,
        }
    )


def get_records(payload):
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object")

    if "dataframe_records" in payload:
        records = payload["dataframe_records"]
    elif "records" in payload:
        records = payload["records"]
    else:
        records = payload

    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        raise ValueError("Provide a record object or a list of records")

    return records


@app.get("/")
def index():
    return render_template("index.html", fields=FORM_FIELDS, sections=FORM_SECTIONS)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_path": MODEL_PATH})


def predict(payload):
    records = get_records(payload)
    frame = pd.DataFrame(records)

    if hasattr(model, "feature_names_in_"):
        frame = frame.reindex(columns=model.feature_names_in_)
    elif hasattr(model, "named_steps"):
        preprocessor = model.named_steps.get("preprocessor")
        if hasattr(preprocessor, "feature_names_in_"):
            frame = frame.reindex(columns=preprocessor.feature_names_in_)

    if "Gr Liv Area" in frame.columns:
        frame["Gr Liv Area"] = np.log1p(pd.to_numeric(frame["Gr Liv Area"], errors="coerce"))

    predictions = model.predict(frame)
    return jsonify({"predictions": np.asarray(predictions).tolist()})


@app.post("/predict")
def predict_endpoint():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must contain valid JSON"}), 400

    try:
        return predict(payload)
    except Exception as error:
        return jsonify({"error": str(error)}), 400


@app.post("/invocations")
def invocations():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must contain valid JSON"}), 400

    try:
        result = predict(payload)
        predictions = result.get_json()["predictions"]
        return jsonify(predictions)
    except Exception as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "10000")))
