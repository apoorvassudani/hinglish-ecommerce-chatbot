#!/usr/bin/env python3
"""
Model Loading and Inference for Hinglish Chatbot
Loads trained model and provides prediction capabilities
"""

import json
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class JointIntentSlotModel(nn.Module):
    """Joint model for intent detection and slot filling (same as training)"""
    
    def __init__(self, model_name: str, hidden_size: int, num_intent_labels: int, 
                 num_slot_labels: int, dropout: float = 0.1):
        super().__init__()
        
        # Base transformer model
        self.transformer = AutoModel.from_pretrained(model_name)
        
        # Intent classification head
        self.intent_classifier = nn.Linear(hidden_size, num_intent_labels)
        
        # Slot filling head  
        self.slot_classifier = nn.Linear(hidden_size, num_slot_labels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_ids, attention_mask):
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        sequence_output = outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        pooled_output = outputs.pooler_output  # [batch_size, hidden_size]
        
        # Apply dropout
        sequence_output = self.dropout(sequence_output)
        pooled_output = self.dropout(pooled_output)
        
        # Intent prediction
        intent_logits = self.intent_classifier(pooled_output)
        
        # Slot prediction
        slot_logits = self.slot_classifier(sequence_output)
        
        return {
            'intent_logits': intent_logits,
            'slot_logits': slot_logits
        }

class HinglishChatbotInference:
    """Inference wrapper for trained Hinglish chatbot"""
    
    def __init__(self, model_path: str = "models/hinglish_chatbot/best_model_epoch_3"):
        self.model_path = Path(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load components
        self.tokenizer = None
        self.model = None
        self.intent_labels = []
        self.slot_labels = []
        self.intent_label_map = {}
        self.slot_label_map = {}
        
        self._load_model()
    
    def _load_model(self):
        """Load the trained model and associated components"""
        
        if not self.model_path.exists():
            logger.error(f"Model path does not exist: {self.model_path}")
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        try:
            # Load tokenizer
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            
            # Load model config
            with open(self.model_path / "model_config.json", 'r') as f:
                model_config = json.load(f)
            
            # Load label mappings
            label_mappings_path = self.model_path.parent / "label_mappings.json"
            if label_mappings_path.exists():
                with open(label_mappings_path, 'r') as f:
                    mappings = json.load(f)
                    self.intent_labels = mappings['intent_labels']
                    self.intent_label_map = mappings['intent_label_map']
                    self.slot_labels = mappings['slot_labels']
                    self.slot_label_map = mappings['slot_label_map']
            else:
                logger.warning("Label mappings not found, using defaults")
                self.intent_labels = ['unknown']
                self.slot_labels = ['O', 'B-ENTITY']
            
            # Initialize model
            logger.info("Loading model...")
            self.model = JointIntentSlotModel(
                model_name=model_config['model_name'],
                hidden_size=model_config['hidden_size'],
                num_intent_labels=model_config['num_intent_labels'],
                num_slot_labels=model_config['num_slot_labels'],
                dropout=model_config['dropout']
            )
            
            # Load trained weights
            state_dict = torch.load(self.model_path / "pytorch_model.bin", 
                                  map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"✅ Model loaded successfully from {self.model_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def predict(self, text: str, return_confidence: bool = True) -> Dict:
        """Predict intent and slots for input text"""
        
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded properly")
        
        # Tokenize input
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Intent prediction
            intent_logits = outputs['intent_logits']
            intent_probs = torch.softmax(intent_logits, dim=-1)
            intent_pred = torch.argmax(intent_logits, dim=-1).item()
            intent_confidence = intent_probs.max().item()
            
            # Slot prediction
            slot_logits = outputs['slot_logits']
            slot_probs = torch.softmax(slot_logits, dim=-1)
            slot_preds = torch.argmax(slot_logits, dim=-1)
            
            # Convert predictions to labels
            intent_label = self.intent_labels[intent_pred] if intent_pred < len(self.intent_labels) else "unknown"
            
            # Extract slot information
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids.flatten())
            slot_info = self._extract_slots(tokens, slot_preds.flatten().cpu().numpy(), 
                                          slot_probs.flatten().cpu().numpy())
        
        result = {
            "text": text,
            "intent": {
                "label": intent_label,
                "confidence": float(intent_confidence) if return_confidence else None
            },
            "slots": slot_info,
            "domain": self._infer_domain(intent_label),
            "language": self._detect_language(text)
        }
        
        return result
    
    def _extract_slots(self, tokens: List[str], slot_preds: np.ndarray, 
                      slot_probs: np.ndarray) -> List[Dict]:
        """Extract slot information from predictions"""
        
        slots = []
        current_slot = None
        
        for i, (token, pred, prob) in enumerate(zip(tokens, slot_preds, slot_probs)):
            # Skip special tokens
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            
            slot_label = self.slot_labels[pred] if pred < len(self.slot_labels) else "O"
            
            if slot_label.startswith('B-'):
                # Start of new slot
                if current_slot:
                    slots.append(current_slot)
                
                current_slot = {
                    "text": self.tokenizer.convert_tokens_to_string([token]),
                    "label": slot_label,
                    "confidence": float(prob),
                    "start_pos": i,
                    "end_pos": i
                }
            elif slot_label.startswith('I-') and current_slot:
                # Continue current slot
                current_slot["text"] += self.tokenizer.convert_tokens_to_string([token])
                current_slot["end_pos"] = i
                current_slot["confidence"] = min(current_slot["confidence"], float(prob))
            else:
                # End current slot
                if current_slot:
                    slots.append(current_slot)
                    current_slot = None
        
        # Add final slot if exists
        if current_slot:
            slots.append(current_slot)
        
        return slots
    
    def _infer_domain(self, intent: str) -> str:
        """Infer domain from intent"""
        domain_keywords = {
            "ecommerce": ["product", "price", "buy", "order", "shop", "purchase"],
            "alarm": ["alarm", "reminder", "timer"],
            "messaging": ["message", "text", "send", "chat"],
            "navigation": ["location", "direction", "route", "travel"],
            "weather": ["weather", "temperature", "rain", "forecast"],
            "event": ["event", "calendar", "schedule"]
        }
        
        intent_lower = intent.lower()
        
        for domain, keywords in domain_keywords.items():
            if any(keyword in intent_lower for keyword in keywords):
                return domain
        
        return "general"
    
    def _detect_language(self, text: str) -> str:
        """Detect if text is Hinglish, English, or Hindi"""
        
        # Simple heuristic based on character sets and common words
        hindi_chars = set("अआइईउऊएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहक्ष")
        hinglish_words = {
            "kya", "hai", "bhai", "yaar", "achha", "theek", "nahi", "haan",
            "kaise", "kahan", "kyun", "abhi", "kal", "aaj", "paisa", "rupya"
        }
        
        # Check for Hindi characters
        has_hindi_chars = any(char in hindi_chars for char in text)
        
        # Check for Hinglish words
        words = text.lower().split()
        has_hinglish_words = any(word in hinglish_words for word in words)
        
        if has_hindi_chars:
            return "hindi"
        elif has_hinglish_words:
            return "hinglish"
        else:
            return "english"
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict for multiple texts"""
        results = []
        for text in texts:
            try:
                result = self.predict(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting for text '{text}': {e}")
                results.append({
                    "text": text,
                    "intent": {"label": "error", "confidence": 0.0},
                    "slots": [],
                    "domain": "unknown",
                    "language": "unknown",
                    "error": str(e)
                })
        return results
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        return {
            "model_path": str(self.model_path),
            "device": str(self.device),
            "num_intent_labels": len(self.intent_labels),
            "intent_labels": self.intent_labels,
            "num_slot_labels": len(self.slot_labels),
            "slot_labels": self.slot_labels,
            "tokenizer_vocab_size": self.tokenizer.vocab_size if self.tokenizer else 0
        }

def main():
    """Demo the inference capabilities"""
    
    print("Hinglish Chatbot Inference Demo")
    print("=" * 50)
    
    try:
        # Load model
        chatbot = HinglishChatbotInference()
        
        # Get model info
        model_info = chatbot.get_model_info()
        print(f"✅ Model loaded: {model_info['num_intent_labels']} intents, {model_info['num_slot_labels']} slot types")
        
        # Test samples
        test_samples = [
            "Kal 6 am mujhe wake up karna hai.",
            "Please set alarm for 7 AM tomorrow",
            "I love this product, it's amazing!",
            "Send message to John saying I'm coming",
            "What's the weather like today?",
            "Miniso toys out of stock hai kya?",
            "Kal raat ka temperature kaisa hoga?"
        ]
        
        print("\n📝 Test Predictions:")
        print("-" * 50)
        
        for text in test_samples:
            result = chatbot.predict(text)
            print(f"\n🔤 Text: {text}")
            print(f"🎯 Intent: {result['intent']['label']} (conf: {result['intent']['confidence']:.3f})")
            print(f"🏷️  Slots: {len(result['slots'])} entities found")
            for slot in result['slots']:
                print(f"   - {slot['text']} ({slot['label']}, conf: {slot['confidence']:.3f})")
            print(f"🌐 Domain: {result['domain']}")
            print(f"🗣️  Language: {result['language']}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the model is trained first: python src/training/train_model.py")

if __name__ == "__main__":
    main()
