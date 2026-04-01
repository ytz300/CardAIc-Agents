
import os
from tools.models.utils import test_single_sample,read_data

name_map = {
    "textecgecho": "Laboratory results, ECGs, and Echocardiogram",
    "textecg": "Laboratory results and ECGs",
    "textecho": "Laboratory results and Echocardiogram",
    "ecgecho": "ECGs and Echocardiogram",
    "text": "Laboratory results only",
    "ecg": "ECGs only",
    "echo": "Echocardiogram only"
}

def TGMM_agent(model_paths: str,text_read=None, ecg_read=None, echo_read=None, datapath=None):
    results = []
    for i, best_model_path in enumerate(model_paths):
        print(f"\n{'='*50}")
        print(f"Testing Model {i+1}/{len(model_paths)}")
        print(f"Model: {os.path.basename(best_model_path)}")
        print(f"Path: {best_model_path}")
        print(f"{'='*50}")
        
        if not os.path.exists(best_model_path):
            print(f"[WARNING] Model file not found: {best_model_path}")
            continue
        
        from TGMM import main # Importing main from TGMM module
        model = main.TGMM_agent(best_model_path)
        # echodataset: torch.Size([11, 3, 16, 224, 224]) ecgdataset:torch.Size([12, 2250]) textdataset: torch.Size([512])
        data = read_data(textdataset=text_read, ecgdataset=ecg_read,echodataset=echo_read, filepath=datapath) 

        result = test_single_sample(model, data)
        print(f"[SUCCESS] Model {os.path.basename(best_model_path)} tested successfully")
        print(f"Result: {result}")
        
        model_name = os.path.splitext(os.path.basename(best_model_path))[0]  
        prob = result[0]['probabilities'][0][1]   # adjust index according to your actual structure
        key = model_name.split('-')[0]
        output_line = f"Based on {name_map[key]}, the model predicts the probability of heart failure as {prob:.2f}."
        results.append(output_line)
    

    header = "A fine-tuned model output heart failure diagnosis results as follows:"
    final_result = header + "\n" + "\n".join(results)      
    return final_result
