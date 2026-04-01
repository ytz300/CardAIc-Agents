import pandas as pd
from typing import Dict, List, Optional, Union
import torch
import math

class HeartDataProcessor:
    def __init__(self, data_source: Optional[Union[str, pd.DataFrame]] = None,filename=None) -> None:
        self.dataframe = None
        self.filename = filename
        self.available_columns = []
        
        if data_source is not None:
            self.load_data(data_source)
    
    def load_data(self, data_source: Union[str, pd.DataFrame]) -> None:
        if isinstance(data_source, str):
            self.dataframe = pd.read_csv(data_source)
            if self.filename is not None:
                self.dataframe = self.dataframe[self.dataframe['subject_id'] == self.filename]
        elif isinstance(data_source, pd.DataFrame):
            self.dataframe = data_source.copy()
        else:
            raise ValueError("data_source must be a file path or pandas DataFrame")
        
        # Get actual column names from the CSV header
        self.available_columns = list(self.dataframe.columns)
        print(f"Loaded dataframe with shape: {self.dataframe.shape}")
        print(f"Available columns: {self.available_columns}")
    
    def _safe_get(self, row: Dict, key: str, default: str = "N/A") -> str:
        """
        Safely get a value from a row dictionary.
        """
        return str(row.get(key, default))
    # defort
    def process_row(self, row: Union[Dict, pd.Series]) -> str:
        # Convert Series to dict if needed
        if isinstance(row, pd.Series):
            row = row.to_dict()
        columns_to_use = [
                        key for key in row.keys()
                        if (not any(kw in key.lower() for kw in ['id', 'label', 'path']))
                        and (not (row[key] is None or (isinstance(row[key], float) and math.isnan(row[key]))))
                    ]
        
        parts = []
        for col in columns_to_use:
            value = self._safe_get(row, col)
            parts.append(f"{col} is {value}")
        
        # Join all parts with "; " 
        return "; ".join(parts) + ";"
    
    def process_rowHF(self, row: Union[Dict, pd.Series]) -> str:
        import math
        if isinstance(row, pd.Series):
            row = row.to_dict()

        def safe_get(col):
            val = row.get(col)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return None
            return val

        # Patient basic demographics
        age = safe_get('Age')
        gender = safe_get('Gender')
        race = safe_get('Race')
        height = safe_get('Height_Inches')
        weight = safe_get('Weight_Lbs')
        bmi = safe_get('BMI_kg_m2')

        # Standardise gender to "male"/"female"
        if gender is not None:
            gender = str(gender).strip().lower()
            if gender in ['m', 'male']:
                gender = 'male'
            elif gender in ['f', 'female']:
                gender = 'female'
            else:
                gender = gender  # keep as is if unexpected value

        text = []
        if age is not None:
            text.append(f"The patient is {age} years old.")
        if gender is not None:
            text.append(f"The gender is {gender}.")
        if race is not None:
            text.append(f"The race is {race}.")

        if height is not None and weight is not None and bmi is not None:
            text.append(f"The patient's height is {height} inches and weight is {weight} pounds, with a BMI of {bmi} kg/m².")

        labs = []
        for key in row.keys():
            if key.endswith('_labitems_valuenum'):
                prefix = key.replace('_labitems_valuenum', '')
                value = safe_get(key)
                uom = safe_get(f"{prefix}_labitems_valueuom")
                ref_low = safe_get(f"{prefix}_labitems_ref_range_lower")
                ref_high = safe_get(f"{prefix}_labitems_ref_range_upper")
                if value is not None and uom is not None:
                    prefix_clean = prefix.replace('_', ' ').lower()
                    if 'anion gap' in prefix_clean:
                        labs.append(f"The patient's {prefix_clean} is {value} {uom}, with reference ranges from {ref_low} to {ref_high} {uom}.")
                    elif 'creatinine' in prefix_clean:
                        labs.append(f"The patient's {prefix_clean} level is {value} {uom}, with reference ranges from {ref_low} to {ref_high} {uom}.")
                    else:
                        labs.append(f"The {prefix_clean} level is {value} {uom}, with reference ranges from {ref_low} to {ref_high} {uom}.")
        text.extend(labs)
        # Medical history
        med_hist = safe_get('Med_hist')
        if med_hist is not None:
            text.append(f"The medical history is: {med_hist}.")
        # Drugs administered
        drug = safe_get('Drug')
        if drug is not None:
            text.append(f"The following medications have been administered: {drug}.")
        # Join all parts with spaces
        return " ".join(text)
    
    def format_patient_summary(self, row: Union[Dict, pd.Series]) -> str:
        if isinstance(row, pd.Series):
            row = row.to_dict()

        # 1. Demographics
        demo_keys = ['Age', 'Gender', 'Race', 'Height_Inches', 'Weight_Lbs', 'BMI_kg_m2']
        demo_rename = {
            'Age': 'Age',
            'Gender': 'Gender',
            'Race': 'Race',
            'Height_Inches': 'Height',
            'Weight_Lbs': 'Weight',
            'BMI_kg_m2': 'BMI'
        }
        demo_parts = []
        for key in demo_keys:
            if key in row and pd.notna(row[key]):
                if key == 'Height_Inches':
                    demo_parts.append(f"Height: {row[key]} inches")
                elif key == 'Weight_Lbs':
                    demo_parts.append(f"Weight: {row[key]} lbs")
                elif key == 'BMI_kg_m2':
                    demo_parts.append(f"BMI: {row[key]} kg/m²")
                else:
                    demo_parts.append(f"{demo_rename[key]}: {row[key]}")

        # 2. Blood Tests
        blood_tests = {}
        for key in row:
            if key.endswith("_valuenum") and pd.notna(row[key]):
                prefix = key.replace("_labitems_valuenum", "")
                val = row[key]
                unit = row.get(f"{prefix}_labitems_valueuom", "")
                low = row.get(f"{prefix}_labitems_ref_range_lower", "")
                high = row.get(f"{prefix}_labitems_ref_range_upper", "")
                name = prefix.replace("_", " ").title()
                if unit:
                    blood_tests[name] = f"{val} {unit} (normal range: {low}–{high})"
                else:
                    blood_tests[name] = f"{val} (normal range: {low}–{high})"

        # 3. Medical & Medication History
        med_keys = [
                    key for key in row
                    if key.lower().startswith("drug") or key.lower() == "med_hist"
                ]
        med_parts = [
            f"{key.replace('_', ' ').title()}: {row[key]}"
            for key in med_keys
            if pd.notna(row[key])
        ]

        # Combine all parts
        result = []
        if demo_parts:
            result.append("Patient Demographics:\n" + "\n".join(demo_parts))
        if blood_tests:
            result.append("Blood Test Results:\n" + "\n".join(f"{k}: {v}" for k, v in blood_tests.items()))
        if med_parts:
            result.append("Medical & Medication History:\n" + "\n".join(med_parts))

        return "\n\n".join(result)


    def process_all_rows(self,dataset) -> List[str]:
        if dataset == 'HF':
            self.process_row = self.process_rowHF

        if self.dataframe is None:
            raise ValueError("No data loaded. Use load_data() first.")
        
        formatted_templates = []
        for i in range(len(self.dataframe)):
            row_dict = self.dataframe.iloc[i].to_dict()
            template = self.process_row(row_dict)
            formatted_templates.append(template)
            # print(self.format_patient_summary(row_dict))
        return formatted_templates,self.format_patient_summary(row_dict)

def tokenize_example(subject_id, example,promptcase,batch=1):
    from transformers import BertTokenizerFast
    tokenizer = BertTokenizerFast.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    
    input_ids = tokenizer(
        example,
        padding='max_length',
        truncation=True,
        max_length=512,
        return_tensors="pt", 
        add_special_tokens= True
    ).input_ids.squeeze(0)
    
    choices_ids = [tokenizer(answer_choice, return_tensors="pt", truncation=False, add_special_tokens=False).input_ids.squeeze(0)
                                            for answer_choice in ['No','Yes'] ]
    # torch.Size([16, 2, 1])
    choices_ids = torch.stack([torch.stack([choices_ids[0], choices_ids[1]]) for _ in range(batch)])
    
    prompt = tokenizer(promptcase, return_tensors="pt", truncation=True,padding='max_length', add_special_tokens=True, max_length= 124).input_ids.squeeze(0)
    subject_id = subject_id  # Default value if event is missing
    
    return {
        'input_ids': input_ids,
        'attention_mask': (input_ids != tokenizer.pad_token_id).long(),  # Create attention mask
        'subject_id': subject_id,
        'choices_ids': choices_ids,
        'prompt': prompt
    }

# For backward compatibility - use the new class
def create_heart_template(row):
    processor = HeartDataProcessor()
    return processor.process_row(row)

def text_process(filename = 'testPatient1', datapath='./data.csv',\
    promptcase='\\nBased on the laboratory results, electrocardiogram findings (ECG signals) and echocardiograms findings', dataset='HF'):
    processor = HeartDataProcessor(datapath,filename)
    formatted_templates, descrption = processor.process_all_rows(dataset)
    textdataset = tokenize_example(filename,formatted_templates, promptcase=promptcase)
    return textdataset,descrption

