#!/usr/bin/env python3
"""
Complete Training Script for Hinglish Chatbot
Trains joint intent-slot model and saves for deployment
"""

import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pickle
from collections import Counter
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass 
class ModelConfig:
    """Configuration for the Hinglish chatbot model"""
    model_name: str = "google/muril-base-cased"  # Best for Indic languages
    max_seq_length: int = 128
    hidden_size: int = 768
    num_intent_labels: int = 50
    num_slot_labels: int = 100
    dropout: float = 0.1
    learning_rate: float = 2e-5
    batch_size: int = 16
    num_epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.01
    save_dir: str = "models/hinglish_chatbot"

class HinglishDataset(Dataset):
    """Dataset for Hinglish intent and slot filling"""
    
    def __init__(self, data: List[Dict], tokenizer, intent_label_map: Dict, slot_label_map: Dict, max_length: int = 128):
        self.data = data
        self.tokenizer = tokenizer
        self.intent_label_map = intent_label_map
        self.slot_label_map = slot_label_map
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        text = sample['text']
        intent = sample['intent']
        slots = sample.get('slots', [])
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Intent label
        intent_label = self.intent_label_map.get(intent, 0)
        
        # Slot labels (BIO tagging)
        slot_labels = self._create_slot_labels(text, slots, encoding)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'intent_label': torch.tensor(intent_label, dtype=torch.long),
            'slot_labels': torch.tensor(slot_labels, dtype=torch.long),
            'text': text
        }
    
    def _create_slot_labels(self, text: str, slots: List[Dict], encoding) -> List[int]:
        """Create slot labels for BIO tagging"""
        tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'].flatten())
        slot_labels = [0] * len(tokens)  # 0 = O (Outside)
        
        # For simplicity, mark all slot words as B-ENTITY
        for slot in slots:
            slot_text = slot.get('text', '')
            if slot_text and slot_text.lower() in text.lower():
                # Find token positions (simplified)
                for i, token in enumerate(tokens):
                    if token.lower() in slot_text.lower():
                        slot_labels[i] = 1  # B-ENTITY
        
        return slot_labels

class JointIntentSlotModel(nn.Module):
    """Joint model for intent detection and slot filling"""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Base transformer model
        self.transformer = AutoModel.from_pretrained(config.model_name)
        
        # Intent classification head
        self.intent_classifier = nn.Linear(config.hidden_size, config.num_intent_labels)
        
        # Slot filling head  
        self.slot_classifier = nn.Linear(config.hidden_size, config.num_slot_labels)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # Loss functions
        self.intent_criterion = nn.CrossEntropyLoss()
        self.slot_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    def forward(self, input_ids, attention_mask, intent_labels=None, slot_labels=None):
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
        
        outputs = {
            'intent_logits': intent_logits,
            'slot_logits': slot_logits
        }
        
        # Calculate losses if labels provided
        total_loss = 0
        if intent_labels is not None:
            intent_loss = self.intent_criterion(intent_logits, intent_labels)
            outputs['intent_loss'] = intent_loss
            total_loss += intent_loss
        
        if slot_labels is not None:
            # Flatten for loss calculation
            active_loss = attention_mask.view(-1) == 1
            active_logits = slot_logits.view(-1, self.config.num_slot_labels)[active_loss]
            active_labels = slot_labels.view(-1)[active_loss]
            
            slot_loss = self.slot_criterion(active_logits, active_labels)
            outputs['slot_loss'] = slot_loss
            total_loss += slot_loss
        
        if total_loss > 0:
            outputs['loss'] = total_loss
        
        return outputs

class HinglishChatbotTrainer:
    """Trainer for Hinglish chatbot model"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {torch.cuda.get_device_name()}")
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        
        # Create save directory
        Path(config.save_dir).mkdir(parents=True, exist_ok=True)
        
    def load_data(self) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Load processed training data"""
        data_dir = Path("data/processed")
        
        train_data = self._load_split(data_dir / "train.json")
        dev_data = self._load_split(data_dir / "dev.json") 
        test_data = self._load_split(data_dir / "test.json")
        
        logger.info(f"Loaded data - Train: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")
        
        return train_data, dev_data, test_data
    
    def _load_split(self, file_path: Path) -> List[Dict]:
        """Load a single data split"""
        if not file_path.exists():
            logger.error(f"Data file not found: {file_path}")
            return []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get('samples', [])
    
    def create_label_mappings(self, train_data: List[Dict]) -> Tuple[Dict, Dict]:
        """Create label mappings for intents and slots"""
        
        # Collect all intents
        intents = set()
        for sample in train_data:
            intents.add(sample['intent'])
        
        # Create intent mapping
        intent_labels = sorted(list(intents))
        intent_label_map = {label: idx for idx, label in enumerate(intent_labels)}
        
        # Create slot mapping (simplified - just O and B-ENTITY)
        slot_labels = ['O', 'B-ENTITY']
        slot_label_map = {label: idx for idx, label in enumerate(slot_labels)}
        
        # Update config
        self.config.num_intent_labels = len(intent_labels)
        self.config.num_slot_labels = len(slot_labels)
        
        logger.info(f"Created label mappings - Intents: {len(intent_labels)}, Slots: {len(slot_labels)}")
        
        # Save mappings
        mappings = {
            'intent_labels': intent_labels,
            'intent_label_map': intent_label_map,
            'slot_labels': slot_labels,
            'slot_label_map': slot_label_map
        }
        
        with open(Path(self.config.save_dir) / "label_mappings.json", 'w') as f:
            json.dump(mappings, f, indent=2)
        
        return intent_label_map, slot_label_map
    
    def create_dataloaders(self, train_data: List[Dict], dev_data: List[Dict], 
                          intent_label_map: Dict, slot_label_map: Dict) -> Tuple[DataLoader, DataLoader]:
        """Create data loaders"""
        
        train_dataset = HinglishDataset(train_data, self.tokenizer, intent_label_map, 
                                       slot_label_map, self.config.max_seq_length)
        dev_dataset = HinglishDataset(dev_data, self.tokenizer, intent_label_map, 
                                     slot_label_map, self.config.max_seq_length)
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, 
                                 shuffle=True, num_workers=2)
        dev_loader = DataLoader(dev_dataset, batch_size=self.config.batch_size, 
                               shuffle=False, num_workers=2)
        
        return train_loader, dev_loader
    
    def train(self):
        """Complete training pipeline"""
        logger.info("Starting Hinglish Chatbot Training")
        
        # Load data
        train_data, dev_data, test_data = self.load_data()
        
        if not train_data:
            logger.error("No training data found! Run data preprocessing first.")
            return
        
        # Create label mappings
        intent_label_map, slot_label_map = self.create_label_mappings(train_data)
        
        # Create data loaders
        train_loader, dev_loader = self.create_dataloaders(train_data, dev_data, 
                                                          intent_label_map, slot_label_map)
        
        # Initialize model
        model = JointIntentSlotModel(self.config).to(self.device)
        logger.info(f"Model initialized with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate, 
                         weight_decay=self.config.weight_decay)
        
        self.config.num_epochs = 3
        num_training_steps = len(train_loader) * self.config.num_epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, 
                                                   num_warmup_steps=self.config.warmup_steps,
                                                   num_training_steps=num_training_steps)
        
        # Training loop
        best_f1 = 0.0
        for epoch in range(self.config.num_epochs):
            logger.info(f"\n📚 Epoch {epoch + 1}/{self.config.num_epochs}")
            
            # Train
            train_loss = self._train_epoch(model, train_loader, optimizer, scheduler)
            
            # Evaluate
            eval_results = self._evaluate(model, dev_loader, intent_label_map)
            
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Dev Intent F1: {eval_results['intent_f1']:.4f}")
            
            # Save best model
            if eval_results['intent_f1'] > best_f1:
                best_f1 = eval_results['intent_f1']
                self._save_model(model, f"best_model_epoch_{epoch+1}")
                logger.info(f"✅ New best model saved! F1: {best_f1:.4f}")
        
        # Save final model
        self._save_model(model, "final_model")
        
        # Save training config
        self._save_config()
        
        logger.info(f"Training Complete! Best F1: {best_f1:.4f}")
        logger.info(f"Models saved in: {self.config.save_dir}")
    
    def _train_epoch(self, model, train_loader, optimizer, scheduler):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            intent_labels = batch['intent_label'].to(self.device)
            slot_labels = batch['slot_labels'].to(self.device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                          intent_labels=intent_labels, slot_labels=slot_labels)
            
            loss = outputs['loss']
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 100 == 0:
                logger.info(f"Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        return total_loss / len(train_loader)
    
    def _evaluate(self, model, eval_loader, intent_label_map):
        """Evaluate model"""
        model.eval()
        all_intent_preds = []
        all_intent_labels = []
        
        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                intent_labels = batch['intent_label'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                
                intent_preds = torch.argmax(outputs['intent_logits'], dim=-1)
                
                all_intent_preds.extend(intent_preds.cpu().numpy())
                all_intent_labels.extend(intent_labels.cpu().numpy())
        
        # Calculate metrics
        intent_f1 = f1_score(all_intent_labels, all_intent_preds, average='weighted')
        
        return {
            'intent_f1': intent_f1,
            'intent_preds': all_intent_preds,
            'intent_labels': all_intent_labels
        }
    
    def _save_model(self, model, name: str):
        """Save model and tokenizer"""
        save_path = Path(self.config.save_dir) / name
        save_path.mkdir(exist_ok=True)
        
        # Save model
        torch.save(model.state_dict(), save_path / "pytorch_model.bin")
        
        # Save tokenizer
        self.tokenizer.save_pretrained(save_path)
        
        # Save model config
        model_config = {
            'model_name': self.config.model_name,
            'hidden_size': self.config.hidden_size,
            'num_intent_labels': self.config.num_intent_labels,
            'num_slot_labels': self.config.num_slot_labels,
            'max_seq_length': self.config.max_seq_length,
            'dropout': self.config.dropout
        }
        
        with open(save_path / "model_config.json", 'w') as f:
            json.dump(model_config, f, indent=2)
        
        logger.info(f"Model saved to: {save_path}")
    
    def _save_config(self):
        """Save training configuration"""
        config_dict = {
            'model_name': self.config.model_name,
            'max_seq_length': self.config.max_seq_length,
            'hidden_size': self.config.hidden_size,
            'num_intent_labels': self.config.num_intent_labels,
            'num_slot_labels': self.config.num_slot_labels,
            'dropout': self.config.dropout,
            'learning_rate': self.config.learning_rate,
            'batch_size': self.config.batch_size,
            'num_epochs': self.config.num_epochs,
            'warmup_steps': self.config.warmup_steps,
            'weight_decay': self.config.weight_decay
        }
        
        with open(Path(self.config.save_dir) / "training_config.json", 'w') as f:
            json.dump(config_dict, f, indent=2)

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train Hinglish Chatbot")
    parser.add_argument("--model_name", default="google/muril-base-cased", 
                       help="Base model to use")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--save_dir", default="models/hinglish_chatbot", help="Save directory")
    
    args = parser.parse_args()
    
    # Create config
    config = ModelConfig(
        model_name=args.model_name,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_dir=args.save_dir
    )
    
    # Train model
    trainer = HinglishChatbotTrainer(config)
    trainer.train()

if __name__ == "__main__":
    main()
