import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import streamlit as st

df = pd.read_csv(r"C:\Users\Lenovo\Desktop\ML PROJECT\ddi_dataset_500_noisy_with_missing.csv")
# print(df.head(5))
imp_mean = SimpleImputer(strategy="most_frequent")
df[['interaction']] = imp_mean.fit_transform(df[['interaction']])
df['interaction'] = df['interaction'].round().astype(int)

imp_drug1 = SimpleImputer(strategy='constant', fill_value='UnknownDrug')
imp_drug2 = SimpleImputer(strategy='constant', fill_value='UnknownDrug')
df[['drug1_name']] = imp_drug1.fit_transform(df[['drug1_name']])
df[['drug2_name']] = imp_drug2.fit_transform(df[['drug2_name']])

# print(df.isnull().sum())


drug1_map = df[['drug1_name', 'drug1_smiles']].dropna().drop_duplicates()
drug2_map = df[['drug2_name', 'drug2_smiles']].dropna().drop_duplicates()

# Rename columns for merging consistency
drug1_map.columns = ['drug', 'smiles']
drug2_map.columns = ['drug', 'smiles']

# Combine both drug lists (some drugs may appear in A or B)
combined = pd.concat([drug1_map, drug2_map]).drop_duplicates(subset=['drug'])

# Convert to dictionary
drug_smiles_dict = dict(zip(combined['drug'], combined['smiles']))

print(f"✅ Created dictionary with {len(drug_smiles_dict)} unique drugs.")
# print(list(drug_smiles_dict.items())[:5])  # Preview first 5 entries

# Suppose you have a dictionary of known SMILES

df['drug1_smiles'] = df['drug1_smiles'].fillna(df['drug1_name'].map(drug_smiles_dict))
df['drug2_smiles'] = df['drug2_smiles'].fillna(df['drug2_name'].map(drug_smiles_dict))

# print(df.isnull().sum())

# print(df['drug1_name'].unique())
# print(df['drug2_name'].unique())

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False).set_output(transform='pandas')
ohe.fit(df[['drug1_name', 'drug2_name']].stack().to_frame())
drug1_encoded = ohe.transform(df[['drug1_name']])
drug2_encoded = ohe.transform(df[['drug2_name']])

encoded = pd.concat([drug1_encoded, drug2_encoded], axis=1)
# print(encoded.head((5)))

df = pd.concat([df, encoded], axis=1).drop(columns=['drug1_name', 'drug2_name'])

# print(df['interaction'].value_counts())

morgan_gen = GetMorganGenerator(radius=2, fpSize=1024)


def smiles_to_morgan(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Return all-zero vector if SMILES invalid or missing
        return np.zeros(morgan_gen.GetFPSize())
    fp = morgan_gen.GetFingerprint(mol)
    return np.array(fp)


df['drug1_fp'] = df['drug1_smiles'].apply(smiles_to_morgan)
df['drug2_fp'] = df['drug2_smiles'].apply(smiles_to_morgan)

# --- 3. Combine both fingerprints into a single feature vector ---
fp_combined = np.array([
    np.concatenate((fp1, fp2)) for fp1, fp2 in zip(df['drug1_fp'], df['drug2_fp'])
])
fp_df = pd.DataFrame(fp_combined, index=df.index)

X = fp_combined
# X = np.concatenate([encoded, fp_df.values], axis=1)
y = df['interaction'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)

rf = RandomForestClassifier()
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
acc = float(rf.score(X_test, y_test))

cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred)
print(cm)
print(cr)

# =======================================================
# STREAMLIT UI
# =======================================================
st.set_page_config(page_title="DDI Prediction", layout="wide")
st.title("💊 Drug–Drug Interaction Predictor (SMILES-based)")
st.subheader("Predict interactions using chemical structures (SMILES strings only).")

# --- Display model performance ---
st.write("### Model Performance")
# col1, col2 = st.columns(2)
# with col1:
st.metric("Accuracy", f"{acc:.4f}")
# with col2:
#     st.metric("Test Samples", len(y_test))

st.write("#### Confusion Matrix")
st.write(confusion_matrix(y_test, y_pred))

st.write("#### Classification Report")
st.text(classification_report(y_test, y_pred))

# =======================================================
# USER INPUT SECTION
# =======================================================
st.write("---")
st.write("### 🔬SMILES - SMILES stands for Simplified Molecular Input Line Entry System.It is a text-based notation that represents the structure of chemical molecules using short ASCII strings (letters, numbers, and symbols).")
st.write("---")
st.write("### 🔬 Predict Interaction Between Two Drugs")

col1, col2 = st.columns(2)
with col1:
    drug1_smiles = st.text_input("Enter SMILES for Drug 1", "")
with col2:
    drug2_smiles = st.text_input("Enter SMILES for Drug 2", "")

if st.button("Predict Interaction"):
    if not drug1_smiles.strip() or not drug2_smiles.strip():
        st.warning("⚠️ Please enter SMILES strings for both drugs.")
    else:
        try:
            fp1 = smiles_to_morgan(drug1_smiles)
            fp2 = smiles_to_morgan(drug2_smiles)
            X_pred = np.concatenate([fp1, fp2]).reshape(1, -1)

            pred = rf.predict(X_pred)[0]
            prob = rf.predict_proba(X_pred)[0]

            st.write("---")
            if pred == 1:
                st.error("⚠️ Interaction detected between these drugs!")
            else:
                st.success("✅ No interaction detected between these drugs.")

            st.write(f"**Confidence:** {max(prob) * 100:.2f}%")
            st.progress(float(max(prob)))

        except Exception as e:
            st.error(f"Error: {str(e)}")

st.write("---")
st.caption("Developed with ❤️ using RDKit, scikit-learn, and Streamlit.")
