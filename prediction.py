import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import warnings
from sklearn.utils import resample
warnings.filterwarnings('ignore')

np.random.seed(42)

# Load datasets
pets_df = pd.read_csv('clinic_pets.csv')
visits_df = pd.read_csv('clinic_visits.csv')
chronic_df = pd.read_csv('clinic_pet_chronic_conditions.csv')

# Count chronic conditions
chronic_count = chronic_df.groupby('pet_id').size().reset_index(name='chronic_condition_count')

# Merge data
pets_merged = pets_df.merge(chronic_count, left_on='id', right_on='pet_id', how='left')

# Fill missing values
pets_merged['chronic_condition_count'] = pets_merged['chronic_condition_count'].fillna(0)

# Encode energy level
energy_mapping = {'Low': 1, 'Medium': 2, 'High': 3, 'Very High': 4}
pets_merged['energy_level_encoded'] = pets_merged['energy_level'].map(energy_mapping).fillna(2)

# Calculate age
pets_merged['birth_date'] = pd.to_datetime(pets_merged['birth_date'])
current_date = pd.to_datetime('2025-01-19')
pets_merged['age'] = ((current_date - pets_merged['birth_date']).dt.days / 365.25).astype(int)

# Calculate weight deviation
pets_merged['weight_deviation'] = abs(pets_merged['current_weight_kg'] - pets_merged['ideal_weight_kg'])

# Encode Pet Type
pets_merged['type'] = pets_merged['type'].fillna('Unknown')
type_labels = pets_merged['type'].unique().tolist()
type_mapping = {k: v for v, k in enumerate(type_labels)}
pets_merged['type_encoded'] = pets_merged['type'].map(type_mapping)

# Encode Breed
pets_merged['breed'] = pets_merged['breed'].fillna('Unknown')
breed_labels = pets_merged['breed'].unique().tolist()
breed_mapping = {k: v for v, k in enumerate(breed_labels)}
pets_merged['breed_encoded'] = pets_merged['breed'].map(breed_mapping)

# Filter diseases
exclude_terms = ['Healthy', 'Healing', 'Cleared', 'Resolved', 'Improving', 
                 'Stable', 'Recovered', 'Good', 'Clear', 'Routine', 'Procedure']
disease_visits = visits_df[~visits_df['diagnosis'].isin(exclude_terms)].copy()

pet_diagnoses = disease_visits.groupby('pet_id')['diagnosis'].agg(
    lambda x: x.value_counts().index[0] if len(x) > 0 else None
).reset_index()
pet_diagnoses.columns = ['pet_id', 'primary_disease']

pets_merged = pets_merged.merge(pet_diagnoses, left_on='id', right_on='pet_id', how='left')

# Use diagnosis from pets_csv if available (for manually added data)
if 'diagnosis' in pets_merged.columns:
    pets_merged['primary_disease'] = pets_merged['primary_disease'].fillna(pets_merged['diagnosis'])

pets_with_disease = pets_merged[pets_merged['primary_disease'].notna()].copy()

disease_counts = pets_with_disease['primary_disease'].value_counts()
valid_diseases = disease_counts[disease_counts >= 2].index.tolist()
pets_with_disease = pets_with_disease[pets_with_disease['primary_disease'].isin(valid_diseases)].copy()

# Group diseases into categories
disease_mapping = {
    'Arthritis': 'Joint_Issues', 'Hip Dysplasia': 'Joint_Issues', 'IVDD': 'Joint_Issues',
    'Joint Pain': 'Joint_Issues', 'Osteoarthritis': 'Joint_Issues', 'Ligament Strain': 'Joint_Issues',
    'Strain': 'Joint_Issues', 'Muscle Strain': 'Joint_Issues',
    'Sprain': 'Joint_Issues', 'ACL Tear': 'Joint_Issues',
    'Patellar Luxation': 'Joint_Issues', 'Luxating Patella': 'Joint_Issues',
    'Exercise Induced Collapse': 'Joint_Issues',
    
    'Obesity': 'Weight_Issues', 'Overweight': 'Weight_Issues', 'Mild Obesity': 'Weight_Issues',

    'Otitis Externa': 'Ear_Issues', 'Ear Mites': 'Ear_Issues', 'Ear Infection': 'Ear_Issues',
    'Deafness': 'Ear_Issues',
    
    'Dermatitis': 'Skin_Issues', 'Stress Dermatitis': 'Skin_Issues', 'Seborrhea': 'Skin_Issues',
    'Flea Allergy': 'Skin_Issues', 'Mange': 'Skin_Issues', 'Allergy': 'Skin_Issues', 'Skin Allergies': 'Skin_Issues',
    'Ringworm': 'Skin_Issues', 'Paw Pad Infection': 'Skin_Issues', 'Dry Skin': 'Skin_Issues',
    'Winter Dermatitis': 'Skin_Issues', 'Yeast Infection': 'Skin_Issues', 'Paw Cut': 'Skin_Issues',
    'Tick Infestation': 'Skin_Issues', 'Skin Infection': 'Skin_Issues', 'Hot Spot': 'Skin_Issues',
    'Ichthyosis': 'Skin_Issues',
    
    'Feline Asthma': 'Respiratory_Issues', 'BOAS': 'Respiratory_Issues',
    'Respiratory Infection': 'Respiratory_Issues', 'Upper Respiratory Infection': 'Respiratory_Issues',
    'Upper Resp Infection': 'Respiratory_Issues', 'Pneumonia': 'Respiratory_Issues',
    'Respiratory Mites': 'Respiratory_Issues', 'Snuffles': 'Respiratory_Issues', 'Brachycephalic Syndrome': 'Respiratory_Issues',
    
    'Mastitis': 'Reproductive_Issues', 'Pregnant': 'Reproductive_Issues',
    'Dystocia': 'Reproductive_Issues', 'Confirmed Pregnant': 'Reproductive_Issues',
    
    'Conjunctivitis': 'Eye_Issues', 'Tear Staining': 'Eye_Issues', 'Blocked Duct': 'Eye_Issues',
    'Cherry Eye': 'Eye_Issues', 'Dry Eye': 'Eye_Issues', 'Cataracts': 'Eye_Issues', 'Collie Eye Anomaly': 'Eye_Issues',
    
    'Gastritis': 'Digestive_Issues', 'Bloat': 'Digestive_Issues', 'GI Stasis': 'Digestive_Issues',
    'Indigestion': 'Digestive_Issues', 'Blockage': 'Digestive_Issues', 'Portosystemic Shunt': 'Digestive_Issues',
    
    'Tartar': 'Dental_Issues', 'Plaque Buildup': 'Dental_Issues',
    'Dental Malocclusion': 'Dental_Issues', 'Overgrown Teeth': 'Dental_Issues',
    'Gingivitis': 'Dental_Issues', 'Molar Spurs': 'Dental_Issues', 'Dental Disease': 'Dental_Issues',
    
    'Behavioral Issue': 'Behavioral_Issues', 'Behavioral': 'Behavioral_Issues',
    'High Energy': 'Behavioral_Issues', 'Screaming': 'Behavioral_Issues', 'Separation Anxiety': 'Behavioral_Issues',
    
    'Parasitic Load': 'Parasitic_Issues', 'Mites': 'Parasitic_Issues',
    'Parasitic Worms': 'Parasitic_Issues',
    
    'Overgrown Beak': 'Grooming_Issues', 'Overgrown Nails': 'Grooming_Issues',
    'Overgrown Hooves': 'Grooming_Issues', 'Grooming Needed': 'Grooming_Issues',
    'Matted Fur': 'Grooming_Issues',
    
    'Calcium Deficiency': 'Nutritional_Issues', 'Hypocalcemia': 'Nutritional_Issues',
    'Vitamin A Def': 'Nutritional_Issues', 'Vitamin Deficiency': 'Nutritional_Issues',
    'Nutrition Deficit': 'Nutritional_issues', 'Ketosis': 'Nutritional_Issues',
    'Dehydration': 'Nutritional_Issues', 'Zinc Deficiency': 'Nutritional_Issues',
    
    'Fever': 'Infection_Issues', 'Infection': 'Infection_Issues',
    'Orf Virus': 'Infection_Issues', 'Foot Rot': 'Infection_Issues',
    'Pododermatitis': 'Infection_Issues', 'Lyme Disease': 'Infection_Issues',
    
    'Trauma': 'Injury_Issues', 'Broken Horn Tip': 'Injury_Issues', 'Injury': 'Injury_Issues',
    
    'Murmur': 'Cardiac_Issues', 'Cardiomyopathy': 'Cardiac_Issues', 
    'Mitral Valve Disease': 'Cardiac_Issues', 'Dilated Cardiomyopathy': 'Cardiac_Issues',
    
    'Epilepsy': 'Neurological_Issues', 'Pug Dog Encephalitis': 'Neurological_Issues',
    'Syringomyelia': 'Neurological_Issues', 'Degenerative Myelopathy': 'Neurological_Issues',
    'Hemivertebrae': 'Neurological_Issues', 'IVDD': 'Neurological_Issues',
    
    'Mast Cell Tumor': 'Tumor_Issues', 'Osteosarcoma': 'Tumor_Issues',
    'Hypothyroidism': 'Endocrine_Issues', 'Von Willebrand Disease': 'Blood_Issues',
    'Phosphofructokinase Deficiency': 'Metabolic_Issues',
    
    'Lipoma': 'Other_Issues',
    'Cyst': 'Other_Issues', 'Hormonal': 'Other_Issues', 'Partial Deafness': 'Other_Issues',
    'Molting': 'Other_Issues', 'Impacted Glands': 'Other_Issues'
}

pets_merged['disease_category'] = pets_merged['primary_disease'].map(disease_mapping)
pets_merged['disease_category'] = pets_merged['disease_category'].fillna('Other')
pets_with_disease = pets_merged[pets_merged['disease_category'] != 'Other'].copy()

category_counts = pets_with_disease['disease_category'].value_counts()
valid_categories = category_counts[category_counts >= 2].index.tolist()
pets_with_disease = pets_with_disease[pets_with_disease['disease_category'].isin(valid_categories)].copy()

# Prepare features (removed num_visits and emergency_visits)
feature_columns = [
    'age', 'current_weight_kg', 'chronic_condition_count', 
    'energy_level_encoded', 'separation_anxiety_score', 
    'body_condition_score', 'weight_deviation',
    'type_encoded', 'breed_encoded'
]

X = pets_with_disease[feature_columns]
y = pets_with_disease['disease_category']
pet_ids_list = pets_with_disease['id'].values
pet_names_list = pets_with_disease['name'].values

# Split data
try:
    X_train, X_test, y_train, y_test, ids_train, ids_test, names_train, names_test = train_test_split(
        X, y, pet_ids_list, pet_names_list, test_size=0.25, random_state=42, stratify=y)
except:
    X_train, X_test, y_train, y_test, ids_train, ids_test, names_train, names_test = train_test_split(
        X, y, pet_ids_list, pet_names_list, test_size=0.25, random_state=42)

# Oversample the training data to address class imbalance
train_df = pd.concat([X_train, y_train], axis=1)
category_counts = train_df['disease_category'].value_counts()
if len(category_counts) > 1:
    majority_class_name = category_counts.index[0]
    majority_class_df = train_df[train_df['disease_category'] == majority_class_name]
    
    resampled_dfs = [majority_class_df]
    
    for class_name in category_counts.index[1:]:
        minority_class_df = train_df[train_df['disease_category'] == class_name]
        resampled_minority_df = resample(minority_class_df,
                                         replace=True,
                                         n_samples=len(majority_class_df),
                                         random_state=42)
        resampled_dfs.append(resampled_minority_df)
    
    oversampled_train_df = pd.concat(resampled_dfs)
    oversampled_train_df = oversampled_train_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    X_train = oversampled_train_df.drop('disease_category', axis=1)
    y_train = oversampled_train_df['disease_category']


# Train models
# Note: class_weight='balanced' is kept as a good practice, but oversampling is the main change.
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, class_weight='balanced'),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10, class_weight='balanced'),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True, gamma='scale', class_weight='balanced')
}

results = {}
for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results[model_name] = {'model': model, 'accuracy': accuracy}

best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_model = results[best_model_name]['model']

# Output
print("="*60)
print("VETERINARY DISEASE PREDICTION MODEL")
print("="*60)
print("\nMODEL ACCURACY:")
print("-"*60)
for model_name, result in results.items():
    print(f"{model_name:20s}: {result['accuracy']*100:.2f}%")

print("\n" + "="*60)
print(f"BEST ALGORITHM: {best_model_name}")
print(f"BEST ACCURACY: {results[best_model_name]['accuracy']*100:.2f}%")
print("="*60)

def get_manual_input():
    """Gets pet features from manual user input."""
    print("\nPlease enter the pet's details:")
    pet_name = input("Pet's Name: ")
    pet_type = input("Pet Type (e.g., dog, cat): ")
    breed = input("Breed (e.g., Labrador, Siamese): ")

    print("\nPlease enter the pet's features:")
    age = int(input("Age (in years): "))
    current_weight_kg = float(input("Current Weight (kg): "))
    ideal_weight_kg = float(input("Ideal Weight (kg): "))
    chronic_condition_count = int(input("Number of Chronic Conditions: "))
    
    energy_level = input("Energy Level (Low, Medium, High, Very High): ")
    energy_mapping = {'Low': 1, 'Medium': 2, 'High': 3, 'Very High': 4}
    energy_level_encoded = energy_mapping.get(energy_level, 2) # Default to Medium if input is invalid
    
    separation_anxiety_score = float(input("Separation Anxiety Score (1-10): "))
    body_condition_score = int(input("Body Condition Score (1-9): "))
    
    weight_deviation = abs(current_weight_kg - ideal_weight_kg)
    
    # Encode type and breed using the mappings created earlier
    # Use -1 or a default value if the input is not found in the training data
    pet_type_encoded = type_mapping.get(pet_type, -1)
    breed_encoded = breed_mapping.get(breed, -1)
    
    # Create a DataFrame for the new pet
    new_pet_features = pd.DataFrame({
        'age': [age],
        'current_weight_kg': [current_weight_kg],
        'chronic_condition_count': [chronic_condition_count],
        'energy_level_encoded': [energy_level_encoded],
        'separation_anxiety_score': [separation_anxiety_score],
        'body_condition_score': [body_condition_score],
        'weight_deviation': [weight_deviation],
        'type_encoded': [pet_type_encoded],
        'breed_encoded': [breed_encoded]
    })
    
    return pet_name, new_pet_features

# Manual Prediction
pet_name, new_pet_data = get_manual_input()
predicted_disease_category = best_model.predict(new_pet_data[feature_columns])[0]
disease_name = predicted_disease_category.replace('_', ' ').lower()

print("\n" + "="*60)
print("PREDICTION FOR MANUALLY ENTERED PET")
print("="*60)
print(f"{pet_name} has {disease_name}")
print("="*60)