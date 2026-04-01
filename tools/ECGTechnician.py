import os
import numpy as np
import wfdb
from typing import List, Tuple
import torch
from tools.models import utils as T
get_transforms_from_config = T.get_transforms_from_config
get_rand_augment_from_config = T.get_rand_augment_from_config

cfg = {
    "eval_transforms": [
        {
            "random_crop": {
                "crop_length": 2250
            }
        },
        {
            "highpass_filter": {
                "fs": 250,
                "cutoff": 0.67
            }
        },
        {
            "lowpass_filter": {
                "fs": 250,
                "cutoff": 40
            }
        },
        {
            "standardize": {
                "axis": [-1, -2]
            }
        }
    ]
}

def ecg_process_stem(ecg_array: np.ndarray) -> torch.Tensor:
    fs_original = 500
    target_fs = 250
    target_lead = "12lead"

    _LEAD_SLICE = {"12lead": slice(0, 12),
                   "limb_lead": slice(0, 6),
                   "lead1": slice(0, 1),
                   "lead2": slice(1, 2)}
    
    assert isinstance(ecg_array, np.ndarray), f"Data should be numpy array."
    assert ecg_array.shape[0] >= 12, f"ECG should have at least 12 leads, got {ecg_array.shape[0]}"
    

    x = ecg_array[_LEAD_SLICE[target_lead]]
    resample = T.Resample(target_fs=target_fs)
    x = resample(x, fs_original)
    
    transforms = get_transforms_from_config(cfg["eval_transforms"])
    
    randaug_config = cfg.get("rand_augment", {})
    use_randaug = randaug_config.get("use", False)
    if use_randaug:
        randaug_kwargs = randaug_config.get("kwargs", {})
        transforms.append(get_rand_augment_from_config(randaug_kwargs))
            
    transforms = T.Compose(transforms + [T.ToTensor()])
    x = transforms(x)
    
    return x.clone().detach().float()


def normalize_lead_name(lead_name: str) -> str:
    lead_name = lead_name.upper()
    mapping = {
        'AVR': 'aVR',
        'AVL': 'aVL', 
        'AVF': 'aVF'
    }
    return mapping.get(lead_name, lead_name)



def process_ecg_records(input_dir: str) -> List[Tuple[str, np.ndarray]]:
    _LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    
    record_rel_path = input_dir
    print(f"Found {len(record_rel_path)} records.")
    
    processed_records = []  
    record_name = record_rel_path.split('/')[-1]  
    try:
        signal, record_info = wfdb.rdsamp(os.path.join(input_dir, record_rel_path))

        available_leads = set(normalize_lead_name(lead) for lead in record_info["sig_name"])
        required_leads = set(_LEAD_NAMES)
        
        if not required_leads.issubset(available_leads):
            print(f"Skipping {record_name} because not all required leads are available.")
            print(f"Available: {available_leads}")
            print(f"Required: {required_leads}")
            
        
        lead_idx = []
        for lead_name in _LEAD_NAMES:
            for i, orig_lead in enumerate(record_info["sig_name"]):
                if normalize_lead_name(orig_lead) == lead_name:
                    lead_idx.append(i)
                    break
        
        if len(lead_idx) != len(_LEAD_NAMES):
            print(f"Skipping {record_name} because lead mapping failed.")
            
            
        signal = signal[:, lead_idx]
        fs = record_info["fs"]
        signal_length = record_info["sig_len"]
        
        if signal_length < 10 * fs:
            print(f"Skipping {record_name} because signal too short.")
            
            
        cropped_signals = moving_window_crop(signal.T, crop_length=10 * fs, crop_stride=10 * fs)
        
        for idx, cropped_signal in enumerate(cropped_signals):
            if cropped_signal.shape[1] < 10 * fs or np.isnan(cropped_signal).any():
                print(f"Skipping segment {idx} of {record_name} due to invalid data.")
                continue
            
            processed_record_name = f"{record_rel_path}_{idx}.pkl"
            processed_records.append((processed_record_name, cropped_signal))
            
    except Exception as e:
        print(f"Error processing {record_name}: {e}")
        
    print(f"Successfully processed {len(processed_records)} record segments.")
    return processed_records

def moving_window_crop(x: np.ndarray, crop_length: int, crop_stride: int) -> List[np.ndarray]:
    if crop_length > x.shape[1]:
        raise ValueError(f"crop_length must be smaller than the length of x ({x.shape[1]}).")
    
    start_idx = np.arange(0, x.shape[1] - crop_length + 1, crop_stride)
    return [x[:, i:i + crop_length] for i in start_idx]


class ECGProcessor:
    """
    A class for processing ECG records and providing signal statistics.
    """
    
    def __init__(self, input_dir: str):
        """
        Initialize the ECG processor.
        
        Args:
            input_dir: Directory containing ECG record files
            table_path: Path to the CSV table with ECG paths
        """
        self.input_dir = input_dir
        self.lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        self.processed_records = None
        self.example_signal = None
        
    def process(self):
        """
        Process ECG records and extract the first signal for analysis.
        
        Returns:
            tuple: (example_signal, statistics_text)
                - example_signal: numpy array of shape (12, time_samples)
                - statistics_text: formatted string with lead statistics
        """
        # Process the ECG records
        self.processed_records = process_ecg_records(self.input_dir)
        
        if not self.processed_records:
            return None, "No ECG records were successfully processed."
        
        # Get the first signal as example
        _, self.example_signal = self.processed_records[0]
        
        # Generate statistics
        stats_text = self._generate_statistics()
        
        return self.example_signal, stats_text
    
    def _generate_statistics(self):
        if self.example_signal is None:
            return "No signal data available for statistics."
        
        stats_lines = [
            "For each ECG lead, 'mean' is the average signal amplitude, and 'std' is the standard deviation indicating signal variability."
        ]

        for i, lead_name in enumerate(self.lead_names):
            if i < self.example_signal.shape[0]:
                lead_signal = self.example_signal[i, :]
                mean_val = lead_signal.mean()
                std_val = lead_signal.std()
                stats_lines.append(f"Lead {lead_name}: mean={mean_val:.4f}, std={std_val:.4f}")

        return "\n".join(stats_lines)


    
    def get_lead_data(self, lead_name: str):
        """
        Get signal data for a specific lead.
        
        Args:
            lead_name: Name of the lead (e.g., "I", "II", "V1")
            
        Returns:
            numpy array: Signal data for the specified lead, or None if not found
        """
        if self.example_signal is None:
            return None
            
        if lead_name in self.lead_names:
            lead_index = self.lead_names.index(lead_name)
            if lead_index < self.example_signal.shape[0]:
                return self.example_signal[lead_index, :]
        
        return None
    
    def get_all_records(self):
        """
        Get all processed records.
        
        Returns:
            list: List of tuples (filename, signal_data)
        """
        return self.processed_records if self.processed_records else []


def ecg_process(input_dir):
    processor = ECGProcessor(input_dir)
    example_signal, stats_text = processor.process()
    example_signal= ecg_process_stem(example_signal)
    
    ecg_processed = {
        'input_ids': example_signal,
    }
    return ecg_processed,stats_text 
