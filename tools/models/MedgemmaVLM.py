from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch
from langchain_core.language_models import LLM
from typing import Optional
from pydantic import BaseModel, Field

class InfeMedGemmaVLM(LLM, BaseModel):
    model_id: str = "google/medgemma-4b-it"
    config: dict = Field(default_factory=dict)
    
    model: Optional[object] = None
    processor: Optional[object] = None
    device: Optional[str] = None
    
    class Config:
        arbitrary_types_allowed = True

    def __init__(self, **data):
        super().__init__(**data)
        self._load_model()
    
    def _load_model(self):        
        self.model = AutoModelForImageTextToText.from_pretrained(
                                                            self.model_id, 
                                                            torch_dtype=torch.bfloat16, 
                                                            trust_remote_code=True,
                                                            device_map="auto")
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        print("MedGemma model loaded successfully!")
    
    def _infe_optimized(self,system_prompt, user_prompt: str,item=[]) -> str:
        if hasattr(self.model, 'hf_device_map'):
            first_layer_device = list(self.model.hf_device_map.values())[0]
            model_device = torch.device(first_layer_device)
            print(f"Auto device map detected, using: {model_device}")
        else:
            model_device = next(self.model.parameters()).device
            
        if isinstance(item, dict) and item.get("image_paths"):
            image_paths = item.get("image_paths")
        else:
            image_paths = []
        content = [{"type": "text", "text": user_prompt}]
        for img_path in image_paths:
            image = Image.open(img_path)
            content.append({"type": "image", "image": image})

        system_message = {
            "role": "system", 
            "content": [{"type": "text", "text": system_prompt}]}
        user_message = {"role": "user", "content": content}
        messages = [system_message, user_message]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(model_device)

        with torch.inference_mode():
            generation = self.model.generate(
                **inputs,
                max_new_tokens=self.config.get("max_new_tokens", 512),
                do_sample=self.config.get("do_sample", True),
                top_k=self.config.get("top_k", 40), 
                top_p=self.config.get("top_p", 0.95),
                typical_p=self.config.get("typical_p", 1.0),
                temperature=self.config.get("temperature", 0.8),
                repetition_penalty=self.config.get("repeat_penalty", 1.1),
                use_cache=True
            )
            generated_tokens = generation[0][inputs["input_ids"].shape[-1]:]

        generated_text = self.processor.decode(generated_tokens, skip_special_tokens=True)
        return generated_text

    @property
    def _llm_type(self) -> str:
        return "infe_medgemma_optimized"

    def _call(self, prompt: str, stop=None) -> str:
        return self._infe_optimized("", prompt, [])
    

