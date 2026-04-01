import os
import json
import re
import numpy as np
import pandas as pd
import random
import torch
import gc
from typing import Any, Dict, List, Optional, Tuple, Union, Iterator
from scipy.signal import butter, resample, sosfiltfilt, square

def save_json(data: Any, filepath: str, indent: int = 2) -> None:
    try:
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent, default=str)
        print(f"Data saved to: {filepath}")

    except (TypeError, ValueError) as e:
        print(f"Error: Data is not JSON serializable - {e}")
    except OSError as e:
        print(f"File write error at '{filepath}' - {e}")


def load_json(filepath: str) -> Any:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def save_jsonl(data_list: List[Any], filepath: str) -> None:
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)

    # Write JSONL file - one JSON object per line
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"Data saved to JSONL file: {filepath}")

def load_jsonl(filepath: str) -> List[Any]:
    """
    Load data from a JSONL file (each line is a separate JSON object)

    Args:
        filepath: Path to JSONL file

    Returns:
        List of loaded items

    Raises:
        FileNotFoundError: When file doesn't exist
        json.JSONDecodeError: When JSON format is invalid
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    data_list = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                data_list.append(json.loads(line))

    return data_list

def iter_jsonl(filepath: str) -> Iterator[Any]:
    """
    Iterate through items in a JSONL file without loading everything into memory

    Args:
        filepath: Path to JSONL file

    Yields:
        Each item from the JSONL file

    Raises:
        FileNotFoundError: When file doesn't exist
        json.JSONDecodeError: When JSON format is invalid
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                yield json.loads(line)

def merge_json_files(filepaths: List[str], output_filepath: str) -> None:
    """
    Merge multiple JSON files (assuming each contains list data)

    Args:
        filepaths: List of JSON file paths to merge
        output_filepath: Output file path for merged data
    """
    merged_data = []

    for filepath in filepaths:
        data = load_json(filepath)
        if isinstance(data, list):
            merged_data.extend(data)
        else:
            merged_data.append(data)

    save_json(merged_data, output_filepath)
    print(f"Merged {len(filepaths)} files into: {output_filepath}")

def update_json(filepath: str, new_data: Any) -> None:
    """
    Update an existing JSON file

    Args:
        filepath: Path to JSON file to update
        new_data: New data (if dict, will merge with existing; if list, will append to existing)
    """
    if os.path.exists(filepath):
        existing_data = load_json(filepath)

        if isinstance(existing_data, dict) and isinstance(new_data, dict):
            # If both are dictionaries, merge them
            existing_data.update(new_data)
        elif isinstance(existing_data, list) and isinstance(new_data, list):
            # If both are lists, extend them
            existing_data.extend(new_data)
        else:
            # Other cases, replace completely
            existing_data = new_data
    else:
        existing_data = new_data

    save_json(existing_data, filepath)
    print(f"Updated file: {filepath}")


import re
def balance_braces(s: str) -> str:
    """Trim trailing '}' if number of '}' exceeds number of '{'."""
    while s.count('{') < s.count('}'):
        s = s.rstrip('}')
    s = s.replace('\n', '')
    s = re.sub(r'\s+', ' ', s)
    return s

def preprocess_response_string(response_text: str) -> str:
    if response_text.startswith('```json'):
        response_text = response_text[7:-3].strip()
    elif response_text.startswith('```') and response_text.endswith('```'):
        response_text = response_text[3:-3].strip()
    response_text = response_text.replace("```", "").replace("json", "").strip()
    # Remove trailing commas
    response_text = re.sub(r',\s*}', '}', response_text)
    response_text = re.sub(r',\s*]', ']', response_text)
    response_text = balance_braces(response_text)
    return response_text

def load_paths(directory):
    def extract_number(path):
        match = re.search(r'(\d+)', os.path.basename(path))
        return int(match.group(1)) if match else -1

    valid_exts = (".png", ".mp4", ".avi") 
    image_paths = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(valid_exts)
    ]
    return sorted(image_paths, key=extract_number)

def set_seed(seed=0):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.set_float32_matmul_precision('high')
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def clear_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
        
def append_result_to_csv(filename: str, label: str, log_analysis1: dict, log_analysis2: dict,csv_path: str, csv='result.csv'):
    csv_path = os.path.join(csv_path, csv)
    try:
        score1 = float(log_analysis1.get('score', 0.493))
    except Exception as e:
        print(f"Error parsing score1: {e}")
        score1 = 0.493
    
    # extract score2
    try:
        score2 = float(log_analysis2.get('score', 0.493))
    except Exception as e:
        print(f"Error parsing score2: {e}")
        score2 = 0.493

    # build DataFrame
    data = {
        "filename": [filename],
        "label": [label],
        "score1": [score1],
        "score2": [score2],
    }
    df = pd.DataFrame(data)
    

    if os.path.exists(csv_path):
        df.to_csv(csv_path, mode='a', header=False, index=False)
    else:
        df.to_csv(csv_path, mode='w', header=True, index=False)


def get_echo_ivpd(echoProcessor_1, image_path, video_path):
    view_list_raw = ['A2C', 'A3C', 'A4C', 'A5C', 'Apical_Doppler', 
                     'Doppler_Parasternal_Long', 'Doppler_Parasternal_Short', 
                     'Parasternal_Long', 'Parasternal_Short', 'SSN', 'Subcostal']

    view_mapping = {
        'A2C': 'apical two-chamber (A2C)',
        'A3C': 'apical three-chamber (A3C)',
        'A4C': 'apical four-chamber (A4C)',
        'A5C': 'apical five-chamber (A5C)',
        'Apical_Doppler': 'colour Doppler A4C (DA)',
        'Doppler_Parasternal_Long': 'colour Doppler parasternal long-axis (DPL)',
        'Doppler_Parasternal_Short': 'colour Doppler parasternal short-axis (DPS)',
        'Parasternal_Long': 'parasternal long-axis (PSL)',
        'Parasternal_Short': 'parasternal short-axis (PSS)',
        'SSN': 'suprasternal short-axis (SSN)',
        'Subcostal': 'subcostal view (Sub)'
    }

    temp_image_paths = load_paths(image_path)
    temp_video_paths = load_paths(video_path)

    view_list = echoProcessor_1.get('view_list', [])
    indices = [view_list_raw.index(v) for v in view_list]

    image_paths = [temp_image_paths[i] for i in indices]
    video_paths = [temp_video_paths[i] for i in indices]
    view_descriptions = [view_mapping[v] for v in view_list]

    return {
        "image_paths": image_paths,
        "video_paths": video_paths,
        "view_descriptions": view_descriptions
    }


import asyncio
async def analyze_with_retry(doctor, system_message, user_message, max_attempts=5, timeout=500, default_result=None):
    if default_result is None:
        default_result = {"conclusion": "Unable to process input, returning default result.", "score": 0.493}
    for attempt in range(max_attempts):
        try:
            log_analysis_raw = await asyncio.wait_for(doctor.analyze(system_message=system_message, user_message=user_message),timeout=timeout)

            cleaned = preprocess_response_string(log_analysis_raw)
            log_analysis = json.loads(cleaned)

            # Check structure
            if isinstance(log_analysis, list):
                if not all(
                    isinstance(item, dict) and all(key in item for key in ["conclusion", "score"])
                    for item in log_analysis
                ):
                    raise ValueError("One or more items in the list do not contain required keys.")
            elif isinstance(log_analysis, dict):
                if not all(key in log_analysis for key in ["conclusion", "score"]):
                    raise ValueError("Dict does not contain required keys.")
            else:
                raise ValueError("Parsed JSON is neither a dict nor a list.")
            return log_analysis

        except Exception as e:
            print(f"Attempt {attempt+1} failed with exception: {e}. Retrying...")
            await asyncio.sleep(1)  # Optional backoff between retries
    print("All attempts failed. Returning default result.")
    return default_result



def create_single_data(textdataset=None, ecgdataset=None,echodataset=None,  filepath=None):
    def safe_tensor(value, default_shape=None):
        if value is None:
            return torch.tensor(0) if default_shape is None else torch.zeros(default_shape)
        
        elif hasattr(value, 'size') and value.size == 0:
            return torch.tensor(0) if default_shape is None else torch.zeros(default_shape)
        
        elif isinstance(value, torch.Tensor):
            return value
     
        elif isinstance(value, (list, np.ndarray)) and len(value) == 11:
            value = torch.stack(value)
            return value
        else:
            try:
                return torch.tensor(value)
            except (ValueError, TypeError):
                return torch.tensor(0) if default_shape is None else torch.zeros(default_shape)
    
    def safe_get(dataset, key):
        if dataset is None:
            return None
        return dataset.get(key) if isinstance(dataset, dict) else None
    
    return {
        'subject_id': safe_get(filepath, 'subject_id') or 'unknown',
        'input_ids': safe_tensor(safe_get(textdataset, 'input_ids')),
        'attention_mask': safe_tensor(safe_get(textdataset, 'attention_mask')),
        'ecg_data': safe_tensor(safe_get(ecgdataset, 'input_ids')),
        'echo_data': safe_tensor(safe_get(echodataset, 'input_ids')),
        'label': safe_tensor(safe_get(filepath, 'label')),
        'time': safe_tensor(safe_get(filepath, 'Month_diff')),
        'events': safe_tensor(safe_get(filepath, 'Diagnosed_HF')),
        'I110': safe_tensor(safe_get(filepath, 'I110')),
        'I130': safe_tensor(safe_get(filepath, 'I130')),
        'I132': safe_tensor(safe_get(filepath, 'I132')),
        'R570': safe_tensor(safe_get(filepath, 'R570')),
        'I420': safe_tensor(safe_get(filepath, 'I420')),
        'prompt':  safe_tensor(safe_get(textdataset, 'prompt')), 
        'answer_choices_ids':  safe_tensor(safe_get(textdataset, 'choices_ids')),
    }

def read_data(textdataset=None, ecgdataset=None,echodataset=None, filepath=None):
    return create_single_data(textdataset, ecgdataset,echodataset, filepath) # echodataset, textdataset (tokenized), ecgdataset(pkl)

def test_single_sample(modelagent, data):
    modelagent.eval()
    with torch.no_grad():
        result = modelagent(
            input_ids=data['input_ids'].unsqueeze(0),
            attention_mask=data['attention_mask'].unsqueeze(0),
            labels=data['label'].unsqueeze(0),
            ecg_data=data['ecg_data'].unsqueeze(0),
            echo_data=data['echo_data'].unsqueeze(0),
            prompt=data['prompt'].unsqueeze(0),
            subject_id=data['subject_id'],
            answer_choices_ids=data['answer_choices_ids'],
            time = data['label'].unsqueeze(0),
            events = data['label'].unsqueeze(0)
        )
        return result

# for echo
def load_paths(directory):
    def extract_number(path):
        match = re.search(r'(\d+)', os.path.basename(path))
        return int(match.group(1)) if match else -1

    valid_exts = (".png", ".mp4") 

    image_paths = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(valid_exts)
    ]
    return sorted(image_paths, key=extract_number)


__all__ = ['Resample',
           'RandomCrop',
           'CenterCrop',
           'MovingWindowCrop',
           'NCrop',
           'SOSFilter',
           'HighpassFilter',
           'LowpassFilter',
           'Standardize',
           'RandomSingleLeadMask',
           'RandomLeadMask',
           'YFlip',
           'RandomMask',
           'Cutout',
           'RandomShift',
           'SineNoise',
           'SquareNoise',
           'WhiteNoise',
           'RandomPartialSineNoise',
           'RandomPartialSquareNoise',
           'RandomPartialWhiteNoise',
           'ClassLabel',
           'ClassOneHot',
           'RandomApply',
           'Compose',
           'ToTensor',
           'RandAugment',
           'get_transforms_from_config',
           'get_rand_augment_from_config',
           ]


"""Preprocessing1
"""
class Resample:
    """Resample the input sequence.
    """
    def __init__(self,
                 target_length: Optional[int] = None,
                 target_fs: Optional[int] = None) -> None:
        self.target_length = target_length
        self.target_fs = target_fs

    def __call__(self, x: np.ndarray, fs: Optional[int] = None) -> np.ndarray:
        if fs and self.target_fs and fs != self.target_fs:
            x = resample(x, int(x.shape[1] * self.target_fs / fs), axis=1)
        elif self.target_length and x.shape[1] != self.target_length:
            x = resample(x, self.target_length, axis=1)
        return x

class RandomCrop:
    """Crop randomly the input sequence.
    """
    def __init__(self, crop_length: int) -> None:
        self.crop_length = crop_length

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.crop_length > x.shape[1]:
            raise ValueError(f"crop_length must be smaller than the length of x ({x.shape[1]}).")
        start_idx = np.random.randint(0, x.shape[1] - self.crop_length + 1)
        return x[:, start_idx:start_idx + self.crop_length]

class CenterCrop:
    """Crop the input sequence at the center.
    """
    def __init__(self, crop_length: int) -> None:
        self.crop_length = crop_length

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.crop_length > x.shape[1]:
            raise ValueError(f"crop_length must be smaller than the length of x ({x.shape[1]}).")
        start_idx = (x.shape[1] - self.crop_length) // 2
        return x[:, start_idx:start_idx + self.crop_length]

class MovingWindowCrop:
    """Crop the input sequence with a moving window.
    """
    def __init__(self, crop_length: int, crop_stride: int) -> None:
        self.crop_length = crop_length
        self.crop_stride = crop_stride

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.crop_length > x.shape[1]:
            raise ValueError(f"crop_length must be smaller than the length of x ({x.shape[1]}).")
        start_idx = np.arange(0, x.shape[1] - self.crop_length + 1, self.crop_stride)
        return np.stack([x[:, i:i + self.crop_length] for i in start_idx], axis=0)

class NCrop:
    """Crop the input sequence to N segments with equally spaced intervals.
    """
    def __init__(self, crop_length: int, num_segments: int) -> None:
        self.crop_length = crop_length
        self.num_segments = num_segments

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.crop_length > x.shape[1]:
            raise ValueError(f"crop_length must be smaller than the length of x ({x.shape[1]}).")
        start_idx = np.arange(start=0,
                              stop=x.shape[1] - self.crop_length + 1,
                              step=(x.shape[1] - self.crop_length) // (self.num_segments - 1))
        return np.stack([x[:, i:i + self.crop_length] for i in start_idx], axis=0)

class SOSFilter:
    """Apply SOS filter to the input sequence.
    """
    def __init__(self,
                 fs: int,
                 cutoff: float,
                 order: int = 5,
                 btype: str = 'highpass') -> None:
        self.sos = butter(order, cutoff, btype=btype, fs=fs, output='sos')

    def __call__(self, x):
        return sosfiltfilt(self.sos, x)

class HighpassFilter(SOSFilter):
    """Apply highpass filter to the input sequence.
    """
    def __init__(self, fs: int, cutoff: float, order: int = 5) -> None:
        super(HighpassFilter, self).__init__(fs, cutoff, order, btype='highpass')

class LowpassFilter(SOSFilter):
    """Apply lowpass filter to the input sequence.
    """
    def __init__(self, fs: int, cutoff: float, order: int = 5) -> None:
        super(LowpassFilter, self).__init__(fs, cutoff, order, btype='lowpass')

class Standardize:
    """Standardize the input sequence.
    """
    def __init__(self, axis: Union[int, Tuple[int, ...], List[int]] = (-1, -2)) -> None:
        if isinstance(axis, list):
            axis = tuple(axis)
        self.axis = axis

    def __call__(self, x: np.ndarray) -> np.ndarray:
        loc = np.mean(x, axis=self.axis, keepdims=True)
        scale = np.std(x, axis=self.axis, keepdims=True)
        # Set rst = 0 if std = 0
        return np.divide(x - loc, scale, out=np.zeros_like(x), where=scale != 0)


"""Augmentations
"""
class _BaseAugment:
    """Base class for augmentations.
    """
    def __call__(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _set_level(self, level: int, max_level: int = 10, **kwargs) -> None:
        pass


"""Group 1: Lead manipulation
"""
class LeadMask(_BaseAugment):
    """Mask the lead.
    """
    def __init__(self,
                 mask_indices: Optional[List[int]] = None,
                 mode: Optional[str] = None,
                 ) -> None:
        self.mask_indices = mask_indices
        if mask_indices is None:
            if mode == 'limb':
                self.mask_indices = [6, 7, 8, 9, 10, 11]
            elif mode == 'lead1':
                self.mask_indices = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            elif mode == 'lead2':
                self.mask_indices = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            else:
                raise ValueError(f"Invalid mode: {mode}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        rst = x.copy()
        if x.shape[0] > 1:
            mask_indices = [i for i in self.mask_indices if i < x.shape[0]]
            rst[mask_indices] = 0
        return rst

class RandomSingleLeadMask(_BaseAugment):
    """Randomly select a lead and mask it.
    """
    def __call__(self, x: np.ndarray) -> np.ndarray:
        rst = x.copy()
        mask_idx = np.random.randint(x.shape[0])
        rst[mask_idx] = 0
        return rst

class RandomLeadMask(_BaseAugment):
    """Randomly mask the leads and re-scale the signal.
    """
    def __init__(self,
                 mask_ratio: float = 0.3,
                 axis: Union[int, Tuple[int, ...], List[int]] = (-1, -2)) -> None:
        self.mask_ratio = mask_ratio
        if isinstance(axis, list):
            axis = tuple(axis)
        self.axis = axis

    def __call__(self, x: np.ndarray) -> np.ndarray:
        rst = x.copy()
        not_masked = []
        for i in range(x.shape[0]):
            if np.random.rand() < self.mask_ratio:
                rst[i] = 0
            else:
                not_masked.append(i)
        if not_masked:
            rst_not_masked = rst[not_masked]
            new_loc = np.mean(rst_not_masked)
            new_scale = np.std(rst_not_masked)
            rst[not_masked] = np.divide(rst_not_masked - new_loc,
                                        new_scale,
                                        out=np.zeros_like(rst_not_masked),
                                        where=new_scale != 0)
        return rst

class YFlip(_BaseAugment):
    """Flip the signal along the y-axis.
    """
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return -x


"""Group 2: Signal manipulation
"""
class _Mask(_BaseAugment):
    """Base class for signal masking.
    """
    def __init__(self, mask_ratio: float = 0.3) -> None:
        self.mask_ratio = mask_ratio

    def __call__(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _set_level(self, level: int, max_level: int = 10) -> None:
        self.mask_ratio = level / max_level * 0.3

class RandomMask(_Mask):
    """Randomly mask the input sequence.
    """
    def __call__(self, x: np.ndarray) -> np.ndarray:
        rst = x.copy()
        count = np.random.randint(0, int(x.shape[-1] * self.mask_ratio))
        indices = np.random.choice(x.shape[-1], (1, count), replace=False)
        rst[:, indices] = 0
        return rst

class Cutout(_Mask):
    """Cutout the input sequence.
    """
    def __call__(self, x: np.ndarray) -> np.ndarray:
        rst = x.copy()
        count = int(np.random.uniform(0, self.mask_ratio) * x.shape[-1])
        start_idx = np.random.randint(0, x.shape[-1] - count)
        rst[:, start_idx:start_idx + count] = 0
        return rst

class RandomShift(_Mask):
    """Randomly shift (left or right) the input sequence and pad zeros.
    """
    def __call__(self, x: np.ndarray) -> np.ndarray:
        rst = x.copy()
        direction = np.random.choice([-1, 1])
        sig_len = x.shape[-1]
        shift = int(np.random.uniform(0, self.mask_ratio) * sig_len)
        if direction == 1:
            rst[:, shift:] = rst[:, :sig_len - shift]
            rst[:, :shift] = 0
        else:
            rst[:, :sig_len - shift] = rst[:, shift:]
            rst[:, sig_len - shift:] = 0
        return rst


"""Group 3: Noise manipulation
"""
class _Noise(_BaseAugment):
    """Base class for noise manipulation.
    """
    def __init__(self, amplitude: float = 0.3, freq: float = 0.5) -> None:
        self.amplitude = amplitude
        self.freq = freq

    def _get_noise(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, x: np.ndarray) -> np.ndarray:
        noise = self._get_noise(x)
        return x + noise

    def _set_level(self, level: int, max_level: int = 10) -> None:
        level = level / max_level
        self.amplitude = level * 0.3
        self.freq = 0.5 / level

class SineNoise(_Noise):
    """Add sine noise to the input sequence.
    """
    def _get_noise(self, x: np.ndarray) -> np.ndarray:
        t = np.expand_dims(np.arange(x.shape[-1]) / x.shape[-1], axis=0)
        return self.amplitude * np.sin(2 * np.pi * t / self.freq)

class SquareNoise(_Noise):
    """Add square noise to the input sequence.
    """
    def _get_noise(self, x: np.ndarray) -> np.ndarray:
        t = np.expand_dims(np.arange(x.shape[-1]) / x.shape[-1], axis=0)
        return self.amplitude * square(2 * np.pi * t / self.freq)

class WhiteNoise(_Noise):
    """Add white noise to the input sequence.
    """
    def _get_noise(self, x: np.ndarray) -> np.ndarray:
        return self.amplitude * np.random.randn(*x.shape)

class _RandomPartialNoise(_Noise):
    """Base class for adding noise to the random part of the input sequence.
    """
    def __init__(self, amplitude: float = 0.3, freq: float = 0.5, ratio: float = 0.3) -> None:
        super(_RandomPartialNoise, self).__init__(amplitude, freq)
        self.ratio = ratio

    def _get_partial_noise(self, x: np.ndarray) -> np.ndarray:
        noise = self._get_noise(x)
        count = int(np.random.uniform(0, self.ratio) * x.shape[-1])
        start_idx = np.random.randint(0, x.shape[-1] - count)
        partial_noise = np.zeros_like(x)
        partial_noise[:, start_idx:start_idx + count] = noise[:, :count]
        return partial_noise

    def __call__(self, x: np.ndarray) -> np.ndarray:
        noise = self._get_partial_noise(x)
        return x + noise

    def _set_level(self, level: int, max_level: int = 10) -> None:
        super(_RandomPartialNoise, self)._set_level(level, max_level)
        self.ratio = level / max_level * 0.3

class RandomPartialSineNoise(_RandomPartialNoise, SineNoise):
    """Add sine noise to the random part of the input sequence.
    """

class RandomPartialSquareNoise(_RandomPartialNoise, SquareNoise):
    """Add square noise to the random part of the input sequence.
    """

class RandomPartialWhiteNoise(_RandomPartialNoise, WhiteNoise):
    """Add white noise to the random part of the input sequence.
    """


"""Label transformation
"""
class ClassLabel:
    """Transform one-hot label to class label.
    """
    def __call__(self, y: np.ndarray) -> int:
        return np.argmax(y)

class ClassOneHot:
    """Transform class label to one-hot label.
    """
    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes

    def __call__(self, y: int) -> np.ndarray:
        return np.eye(self.num_classes)[y]


"""Etc
"""
class RandomApply:
    """Apply randomly the given transform.
    """
    def __init__(self, transform: _BaseAugment, prob: float = 0.5) -> None:
        self.transform = transform
        self.prob = prob

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.prob:
            x = self.transform(x)
        return x

class Compose:
    """Compose several transforms together.
    """
    def __init__(self, transforms: List[Any]) -> None:
        self.transforms = transforms

    def __call__(self, x: np.ndarray) -> np.ndarray:
        for transform in self.transforms:
            x = transform(x)
        return x

class ToTensor:
    """Convert ndarrays in sample to Tensors.
    """
    _DTYPES = {
        "float": torch.float32,
        "double": torch.float64,
        "int": torch.int32,
        "long": torch.int64,
    }

    def __init__(self, dtype: Union[str, torch.dtype] = torch.float32) -> None:
        if isinstance(dtype, str):
            assert dtype in self._DTYPES, f"Invalid dtype: {dtype}"
            dtype = self._DTYPES[dtype]
        self.dtype = dtype

    def __call__(self, x: Any) -> torch.Tensor:
        return torch.tensor(x, dtype=self.dtype)


"""Random augmentation
"""
class RandAugment:
    """RandAugment: Practical automated data augmentation with a reduced search space.
        ref: https://arxiv.org/abs/1909.13719
    """
    def __init__(self,
                 ops: list,
                 level: int = 10,
                 num_layers: int = 2,
                 prob: float = 0.5,
                 ) -> None:
        self.ops = []
        for op in ops:
            if hasattr(op, '_set_level'):
                op._set_level(level=level)
            self.ops.append(RandomApply(op, prob=prob))
        self.num_layers = num_layers
        self.prob = prob

    def __call__(self, x: np.ndarray) -> np.ndarray:
        ops = np.random.choice(self.ops, self.num_layers, replace=False)
        for op in ops:
            x = op(x)
        return x


PREPROCESSING = {
    'resample': Resample,
    'random_crop': RandomCrop,
    'center_crop': CenterCrop,
    'moving_window_crop': MovingWindowCrop,
    'n_crop': NCrop,
    'highpass_filter': HighpassFilter,
    'lowpass_filter': LowpassFilter,
    'standardize': Standardize,
}

AUGMENTATIONS = {
    'erase': RandomSingleLeadMask,
    'flip': YFlip,
    'drop': RandomMask,
    'cutout': Cutout,
    'shift': RandomShift,
    'sine': SineNoise,
    'square': SquareNoise,
    'white_noise': WhiteNoise,
    'partial_sine': RandomPartialSineNoise,
    'partial_square': RandomPartialSquareNoise,
    'partial_white_noise': RandomPartialWhiteNoise,
    'rlm': RandomLeadMask,
}

def get_transforms_from_config(config: List[Union[str, Dict[str, Any]]]) -> List[_BaseAugment]:
    """Get transforms from config.
    """
    transforms = []
    for transform in config:
        if isinstance(transform, str):
            name = transform
            kwargs = {}
        elif isinstance(transform, dict):
            assert len(transform) == 1, "Each transform must have only one key."
            name, kwargs = list(transform.items())[0]
        else:
            raise ValueError(f"Invalid transform: {transform}, it must be a string or a dictionary.")
        if name in PREPROCESSING:
            transforms.append(PREPROCESSING[name](**kwargs))
        elif name in AUGMENTATIONS:
            transforms.append(AUGMENTATIONS[name](**kwargs))
        else:
            raise ValueError(f"Invalid name: {name}")
    return transforms

def get_rand_augment_from_config(config: Dict[str, Any]) -> RandAugment:
    """Get RandAugment from config.
    """
    op_names = config.get('op_names', [])
    assert op_names, "op_names must be provided."
    level = config.get('level', 10)
    num_layers = config.get('num_layers', 2)
    prob = config.get('prob', 0.5)
    aug_config = {op_name: {} for op_name in op_names}
    return RandAugment(ops=get_transforms_from_config(aug_config),
                       level=level,
                       num_layers=num_layers,
                       prob=prob)


# Metrics computation
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
import pickle
def compute_confidence_interval(labels, predictions, metric, alpha=0.95, n_bootstrap=1000, **kwargs):
    labels = np.array(labels)
    predictions = np.array(predictions)

    metric_values = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(len(labels), len(labels), replace=True)
        sampled_labels = labels[indices]
        sampled_predictions = predictions[indices]

        try:
            if metric == 'roc_auc':
                value = roc_auc_score(sampled_labels, sampled_predictions)
            elif metric == 'pr_auc':
                value = pr_auc_score(sampled_labels, sampled_predictions)
            elif metric == 'micro_f1':
                value = f1_score(sampled_labels, sampled_predictions, average='micro')
            elif metric == 'macro_f1':
                value = f1_score(sampled_labels, sampled_predictions, average='macro')
            elif metric == 'accuracy':
                matching = [a == b for a, b in zip(sampled_predictions, sampled_labels)]
                value = sum(matching) / len(matching)
            else:
                raise ValueError(f"Unsupported metric: {metric}")
            metric_values.append(value)
        except Exception:
            continue
    # mean_metric = np.mean(metric_values)
    lower_ci = np.percentile(metric_values, ((1.0 - alpha) / 2.0) * 100)
    upper_ci = np.percentile(metric_values, (alpha + (1.0 - alpha) / 2.0) * 100)
    return lower_ci, upper_ci

def pr_auc_score(labels, probabilities):
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    return auc(recall, precision)

def compute_metric(accumulated, prompt='diagnose', save_details=True, output_file='detailed_metrics.csv'):  
    binary = all([True if l in [0, 1] else False for l in accumulated['label']])
    if binary:
        if isinstance(accumulated['probabilities'][0], (int, float)):
            pos_probs = accumulated['probabilities']  
        else:
            pos_probs = [p[1] for p in accumulated['probabilities']] 
        roc_auc = roc_auc_score(accumulated['label'], pos_probs)
        pr_auc = pr_auc_score(accumulated['label'], pos_probs)
    else:
        probs = [p for p in accumulated['probabilities']]
        roc_auc = roc_auc_score(accumulated['label'], probs, multi_class='ovr', average='macro')
        pr_auc = roc_auc_score(accumulated['label'], probs, multi_class='ovo', average='macro')
    

    if 'prediction' not in accumulated:
        accumulated['prediction'] = [1 if p > 0.5 else 0 for p in pos_probs]
    
    micro_f1 = f1_score(accumulated['label'], accumulated['prediction'], average='micro')
    macro_f1 = f1_score(accumulated['label'], accumulated['prediction'], average='macro')
    matching = [a == b for a, b in zip(accumulated["prediction"], accumulated["label"])]
    accuracy = sum(matching) / len(matching)

    lower_roc_auc, upper_roc_auc = compute_confidence_interval(accumulated['label'], pos_probs, 'roc_auc')
    lower_pr_auc, upper_pr_auc = compute_confidence_interval(accumulated['label'], pos_probs, 'pr_auc')
    lower_micro_f1, upper_micro_f1 = compute_confidence_interval(accumulated['label'], accumulated['prediction'], 'micro_f1')
    lower_macro_f1, upper_macro_f1 = compute_confidence_interval(accumulated['label'], accumulated['prediction'], 'macro_f1')
    lower_acc, upper_acc = compute_confidence_interval(accumulated["prediction"], accumulated["label"], 'accuracy')


    if prompt in ['diagnose', 'exdiagnose', 'MIData']:
        data_to_save = {
            'y_true': accumulated['label'],        
            'y_scores': pos_probs,
            'subject_id': accumulated.get('filename', accumulated.get('idx', range(len(accumulated['label']))))
        }
        with open('test.p', 'wb') as f:
            pickle.dump(data_to_save, f)
            
    metrics = {
        'AUC': {
            'value': f"{roc_auc:.2f}({lower_roc_auc:.2f},{upper_roc_auc:.2f})"
        },
        'PR': {
            'value': f"{pr_auc:.2f}({lower_pr_auc:.2f},{upper_pr_auc:.2f})"
        },
        'micro_f1': {
            'value': f"{micro_f1:.2f}({lower_micro_f1:.2f},{upper_micro_f1:.2f})" 
        },
        'macro_f1': {
            'value': f"{macro_f1:.2f}({lower_macro_f1:.2f},{upper_macro_f1:.2f})"
        },
        'accuracy': {
            'value': f"{accuracy:.2f}({lower_acc:.2f},{upper_acc:.2f})"
        },
        'sample_count': len(accumulated['label']),
        'positive_count': sum(accumulated['label']),
        'details_saved': output_file if save_details else None
    }
    return metrics


import logging
dataset_map = {"Lab_ECG_ECHO": "12-lead ECGs, echocardiography, and laboratory tests",
               "ECHO": "Only have echocardiography with DICOM format",
               "Lab_ECG": "12-lead ECGs and blood test results",}

def convert_numpy_types(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(v) for v in obj]
    elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif pd.isna(obj):
        return None
    else:
        return obj
    
def create_custom_logger(name, log_filename="patient.log"):
    os.makedirs(name, exist_ok=True)
    log_path = os.path.join(name, log_filename)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    logger.propagate = False

    if logger.hasHandlers():
        logger.handlers.clear()

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh_formatter = logging.Formatter('>>> %(message)s')
    fh.setFormatter(fh_formatter)
    
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fh_formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

configd = {
        "case": 'HF',
        "dataset": "Lab_ECG_ECHO",
        "task_name": "heart failure (HF) diagnosis (Cardiac)", 
        "model_key": "InfeDeepSeekLLM",
        "doctor_model_key": ["InfeMedGemmaVLM","InfeQwenVLM"],
        "savename": 'Cardiacscore'
    }

def dig_params(row,datapath):
    Result_dir = "./result"
    saveindex = str(row["subject_id"]).zfill(8)
    for path in ["make_images", "make_videos", "output_images", "save_beats", "save_seg","logs_dir"]:
        os.makedirs(os.path.join(Result_dir,saveindex, path), exist_ok=True)

    model_base = "./checkpoint"
    dfparams = {
        "filename": row["subject_id"],
        "label": row["label"] if pd.notna(row["label"]) else -1,
        
        "datapath": datapath,
        "logs_dir": os.path.join(Result_dir, saveindex,"logs_dir"),
        "save_view_path": os.path.join(Result_dir, saveindex, "output_images"),
        "image_path": os.path.join(Result_dir, saveindex, "make_images"),
        "video_path": os.path.join(Result_dir, saveindex, "make_videos"),
        "save_beats": os.path.join(Result_dir, saveindex, "save_beats"),
        "save_seg": os.path.join(Result_dir, saveindex, "save_seg"),

        "Leemodel_paths": [f"{model_base}/HF.ckpt"], # replace with expert model paths
        "LEmodel_paths": [ f"{model_base}/MI.ckpt"],  # replace with expert model paths
     
        "ecgpath": row["ecg_path"] if pd.notna(row.get("ecg_study_id", None)) else None,
        "echopath": row["echo_path"] if pd.notna(row.get("echo_study_id", None)) else None,
        
        "loggerPath": os.path.join('./log', saveindex),
        "Result_dir": Result_dir,
        
    }
    dfparams = convert_numpy_types(dfparams)
    return dfparams