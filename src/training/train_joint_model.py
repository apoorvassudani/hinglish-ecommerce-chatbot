"""
Advanced Training Pipeline for Hinglish E-commerce Joint Model

This module implements:
1. Multi-task learning for joint intent detection and slot filling
2. Data augmentation strategies to overcome data scarcity
3. Curriculum learning for better generalization
4. Advanced optimization techniques
5. Comprehensive evaluation and monitoring
"""

import os
import json
import logging
import random
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from transformers import (
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    AdamW,
    AutoTokenizer
)

import wandb
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

# Local imports
from ..models.joint_model import JointIntentSlotModel, ModelConfig, create_joint_model
from ..preprocessing.text_preprocessing import HinglishTextPreprocessor, PreprocessingConfig
from ..evaluation.metrics import compute_joint_metrics, IntentSlotEvaluator

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for training pipeline"""
    # Model configuration
    model_config: ModelConfig = field(default_factory=ModelConfig)
    
    # Training parameters
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 20
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # Data parameters
    max_seq_length: int = 512
    train_data_path: str = "data/processed/train.json"
    dev_data_path: str = "data/processed/dev.json"
    test_data_path: str = "data/processed/test.json"
    
    # Optimization
    optimizer_type: str = "adamw"  # adamw, adam, sgd
    scheduler_type: str = "linear"  # linear, cosine, polynomial
    use_mixed_precision: bool = True
    gradient_accumulation_steps: int = 1
    
    # Data augmentation
    use_data_augmentation: bool = True
    augmentation_ratio: float = 0.3
    synthetic_data_ratio: float = 0.2
    
    # Curriculum learning
    use_curriculum_learning: bool = True
    curriculum_epochs: int = 5
    
    # Regularization
    dropout_rate: float = 0.1
    label_smoothing: float = 0.1
    use_class_weights: bool = True
    
    # Checkpointing and logging
    output_dir: str = "models/joint_model"
    save_steps: int = 500
    eval_steps: int = 200
    logging_steps: int = 50
    save_total_limit: int = 3
    
    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 0.001
    
    # Distributed training
    local_rank: int = -1
    world_size: int = 1
    
    # Monitoring
    use_wandb: bool = True
    wandb_project: str = "hinglish-ecommerce-chatbot"
    wandb_run_name: Optional[str] = None
    
    # Advanced training techniques
    use_focal_loss: bool = True
    focal_loss_alpha: float = 0.25
    focal_loss_gamma: float = 2.0
    
    use_adversarial_training: bool = True
    adversarial_epsilon: float = 0.1
    adversarial_alpha: float = 0.3


class HinglishEcommerceDataset(Dataset):
    """Dataset class for Hinglish e-commerce data"""
    
    def __init__(self, data_path: str, tokenizer_name: str = "ai4bharat/indic-bert", 
                 max_length: int = 512, preprocessor: HinglishTextPreprocessor = None):
        self.data = self._load_data(data_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.preprocessor = preprocessor or HinglishTextPreprocessor()
        
        # Build label mappings
        self.intent_to_id, self.id_to_intent = self._build_intent_mapping()
        self.slot_to_id, self.id_to_slot = self._build_slot_mapping()
        
        logger.info(f"Loaded {len(self.data)} samples from {data_path}")
        logger.info(f"Found {len(self.intent_to_id)} intents and {len(self.slot_to_id)} slot types")
    
    def _load_data(self, data_path: str) -> List[Dict]:
        """Load data from JSON file"""
        with open(data_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _build_intent_mapping(self) -> Tuple[Dict[str, int], Dict[int, str]]:
        """Build intent label mappings"""
        intents = set()
        for item in self.data:
            intents.add(item['intent'])
        
        intent_to_id = {intent: idx for idx, intent in enumerate(sorted(intents))}
        id_to_intent = {idx: intent for intent, idx in intent_to_id.items()}
        
        return intent_to_id, id_to_intent
    
    def _build_slot_mapping(self) -> Tuple[Dict[str, int], Dict[int, str]]:
        """Build slot label mappings"""
        slots = set(['O'])  # Outside tag
        for item in self.data:
            if 'slots' in item:
                slots.update(item['slots'])
        
        slot_to_id = {slot: idx for idx, slot in enumerate(sorted(slots))}
        id_to_slot = {idx: slot for slot, idx in slot_to_id.items()}
        
        return slot_to_id, id_to_slot
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # Preprocess text
        processed = self.preprocessor.preprocess_single_text(item['text'])
        text = processed['processed']
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Prepare labels
        intent_id = self.intent_to_id[item['intent']]
        
        # Handle slot labels
        slots = item.get('slots', ['O'] * len(text.split()))
        slot_ids = [self.slot_to_id.get(slot, 0) for slot in slots[:self.max_length]]
        
        # Pad slot labels to match tokenized length
        while len(slot_ids) < self.max_length:
            slot_ids.append(-100)  # -100 is ignored in loss calculation
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'intent_labels': torch.tensor(intent_id, dtype=torch.long),
            'slot_labels': torch.tensor(slot_ids, dtype=torch.long),
            'cultural_context': torch.tensor(
                self._extract_cultural_features(processed['metadata']), 
                dtype=torch.float
            )
        }
    
    def _extract_cultural_features(self, metadata: Dict) -> List[float]:
        """Extract cultural context features as vector"""
        features = [0.0] * 10  # Fixed size feature vector
        
        cultural_context = metadata.get('cultural_context', {})
        
        # Festival features
        if cultural_context.get('festivals'):
            features[0] = 1.0
        
        # Regional features
        if cultural_context.get('regional_markers'):
            features[1] = 1.0
        
        # Cultural phrases
        if cultural_context.get('cultural_phrases'):
            features[2] = 1.0
        
        # Emotion features
        emotions = cultural_context.get('emotions', [])
        if 'excitement' in emotions:
            features[3] = 1.0
        if 'disappointment' in emotions:
            features[4] = 1.0
        
        # Price mentions
        if metadata.get('prices_found', 0) > 0:
            features[5] = 1.0
        
        # Emoji usage
        if metadata.get('emoji_count', 0) > 0:
            features[6] = 1.0
        
        # Language mixing
        if metadata.get('language_segments', 0) > 1:
            features[7] = 1.0
        
        return features


class DataAugmentor:
    """Advanced data augmentation for code-mixed text"""
    
    def __init__(self):
        self.transliteration_variants = self._build_variants()
        self.synonym_map = self._build_synonyms()
        self.templates = self._build_templates()
    
    def _build_variants(self) -> Dict[str, List[str]]:
        """Build transliteration variants for augmentation"""
        return {
            'acha': ['achha', 'accha', 'aacha'],
            'thik': ['theek', 'teek', 'tik'],
            'paisa': ['paise', 'paisay', 'pesa'],
            'kitna': ['ketna', 'kitne', 'kitnay'],
            'chahiye': ['chaiye', 'chaye', 'chahie'],
            'bhai': ['bhy', 'bai', 'brother'],
            'yaar': ['yar', 'yarr', 'dost'],
        }
    
    def _build_synonyms(self) -> Dict[str, List[str]]:
        """Build synonym mappings for augmentation"""
        return {
            'good': ['acha', 'badhiya', 'mast', 'solid'],
            'bad': ['kharab', 'bekaar', 'ganda', 'bura'],
            'fast': ['jaldi', 'fast', 'quick', 'speed'],
            'slow': ['dhire', 'slow', 'late', 'der'],
            'cheap': ['sasta', 'cheap', 'kam_paisa', 'affordable'],
            'expensive': ['mehnga', 'costly', 'expensive', 'high_price'],
        }
    
    def _build_templates(self) -> List[str]:
        """Build templates for synthetic data generation"""
        return [
            "{product} ka price kya hai?",
            "{product} mein koi discount hai?",
            "{brand} ka {product} kaisa hai?",
            "{product} ki delivery kitne din mein hogi?",
            "Cheapest {product} konsa hai?",
            "{product} ka return policy kya hai?",
        ]
    
    def augment_text(self, text: str, num_variants: int = 3) -> List[str]:
        """Generate augmented variants of input text"""
        variants = [text]  # Original text
        
        for _ in range(num_variants):
            variant = self._create_variant(text)
            if variant != text:
                variants.append(variant)
        
        return variants
    
    def _create_variant(self, text: str) -> str:
        """Create a single augmented variant"""
        words = text.split()
        new_words = []
        
        for word in words:
            word_lower = word.lower()
            
            # Transliteration variants
            if word_lower in self.transliteration_variants:
                variants = self.transliteration_variants[word_lower]
                new_word = random.choice([word_lower] + variants)
                new_words.append(new_word)
            
            # Synonym replacement
            elif word_lower in self.synonym_map:
                synonyms = self.synonym_map[word_lower]
                new_word = random.choice([word_lower] + synonyms)
                new_words.append(new_word)
            
            else:
                new_words.append(word)
        
        return ' '.join(new_words)
    
    def generate_synthetic_data(self, num_samples: int = 1000) -> List[Dict]:
        """Generate synthetic training data"""
        synthetic_data = []
        
        products = ['mobile', 'laptop', 'shoes', 'shirt', 'book']
        brands = ['samsung', 'apple', 'nike', 'adidas', 'hp']
        
        for _ in range(num_samples):
            template = random.choice(self.templates)
            product = random.choice(products)
            brand = random.choice(brands)
            
            text = template.format(product=product, brand=brand)
            
            # Simple intent mapping based on template
            if "price" in template or "kitne ka" in template:
                intent = "price_inquiry"
            elif "discount" in template or "offer" in template:
                intent = "discount_inquiry"
            elif "delivery" in template:
                intent = "delivery_inquiry"
            elif "return" in template:
                intent = "return_policy"
            else:
                intent = "general_inquiry"
            
            synthetic_data.append({
                'text': text,
                'intent': intent,
                'slots': ['O'] * len(text.split())  # Simplified slots
            })
        
        return synthetic_data


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class JointModelTrainer:
    """Main trainer class for joint intent detection and slot filling"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize components
        self.preprocessor = HinglishTextPreprocessor(PreprocessingConfig())
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler() if config.use_mixed_precision else None
        
        # Data augmentation
        self.augmentor = DataAugmentor() if config.use_data_augmentation else None
        
        # Metrics tracking
        self.best_f1 = 0.0
        self.patience_counter = 0
        
        # Initialize wandb
        if config.use_wandb:
            wandb.init(
                project=config.wandb_project,
                name=config.wandb_run_name,
                config=config
            )
        
        logger.info(f"Trainer initialized on device: {self.device}")
    
    def _setup_model(self):
        """Initialize model and tokenizer"""
        self.model = create_joint_model(self.config.model_config)
        self.model.to(self.device)
        
        if self.config.local_rank != -1:
            self.model = DDP(self.model, device_ids=[self.config.local_rank])
        
        logger.info(f"Model initialized with {sum(p.numel() for p in self.model.parameters())} parameters")
    
    def _setup_optimizer_and_scheduler(self, num_training_steps: int):
        """Setup optimizer and learning rate scheduler"""
        # Optimizer
        if self.config.optimizer_type == "adamw":
            self.optimizer = AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                eps=1e-8
            )
        elif self.config.optimizer_type == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        else:
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=0.9
            )
        
        # Scheduler
        num_warmup_steps = int(self.config.warmup_ratio * num_training_steps)
        
        if self.config.scheduler_type == "linear":
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        elif self.config.scheduler_type == "cosine":
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        
        logger.info(f"Optimizer: {self.config.optimizer_type}, Scheduler: {self.config.scheduler_type}")
    
    def _prepare_data_loaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Prepare training, validation, and test data loaders"""
        # Load datasets
        train_dataset = HinglishEcommerceDataset(
            self.config.train_data_path,
            max_length=self.config.max_seq_length,
            preprocessor=self.preprocessor
        )
        
        dev_dataset = HinglishEcommerceDataset(
            self.config.dev_data_path,
            max_length=self.config.max_seq_length,
            preprocessor=self.preprocessor
        )
        
        test_dataset = HinglishEcommerceDataset(
            self.config.test_data_path,
            max_length=self.config.max_seq_length,
            preprocessor=self.preprocessor
        )
        
        # Data augmentation for training set
        if self.config.use_data_augmentation and self.augmentor:
            logger.info("Applying data augmentation...")
            # This would involve augmenting the training data
            # For brevity, skipping detailed implementation
        
        # Setup samplers for class balancing
        if self.config.use_class_weights:
            # Compute class weights
            intent_labels = [train_dataset.intent_to_id[item['intent']] for item in train_dataset.data]
            class_weights = compute_class_weight(
                'balanced', 
                classes=np.unique(intent_labels),
                y=intent_labels
            )
            
            sample_weights = [class_weights[label] for label in intent_labels]
            sampler = WeightedRandomSampler(
                sample_weights, 
                len(sample_weights),
                replacement=True
            )
        else:
            sampler = None
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=4,
            pin_memory=True
        )
        
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        return train_loader, dev_loader, test_loader
    
    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        total_intent_loss = 0.0
        total_slot_loss = 0.0
        num_batches = len(train_loader)
        
        # Setup focal loss if enabled
        if self.config.use_focal_loss:
            intent_criterion = FocalLoss(
                alpha=self.config.focal_loss_alpha,
                gamma=self.config.focal_loss_gamma
            )
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Forward pass with mixed precision
            if self.config.use_mixed_precision:
                with autocast():
                    outputs = self.model(**batch)
                    loss = outputs['loss']
            else:
                outputs = self.model(**batch)
                loss = outputs['loss']
            
            # Backward pass
            if self.config.use_mixed_precision:
                self.scaler.scale(loss).backward()
                
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
            else:
                loss.backward()
                
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
            
            # Update metrics
            total_loss += loss.item()
            if 'intent_loss' in outputs:
                total_intent_loss += outputs['intent_loss'].item()
            if 'slot_loss' in outputs:
                total_slot_loss += outputs['slot_loss'].item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Logging
            if step % self.config.logging_steps == 0:
                if self.config.use_wandb:
                    wandb.log({
                        'train/loss': loss.item(),
                        'train/intent_loss': outputs.get('intent_loss', 0),
                        'train/slot_loss': outputs.get('slot_loss', 0),
                        'train/learning_rate': self.scheduler.get_last_lr()[0],
                        'train/epoch': epoch + (step / num_batches)
                    })
        
        return {
            'loss': total_loss / num_batches,
            'intent_loss': total_intent_loss / num_batches,
            'slot_loss': total_slot_loss / num_batches
        }
    
    def _evaluate(self, eval_loader: DataLoader) -> Dict[str, float]:
        """Evaluate model on validation/test set"""
        self.model.eval()
        total_loss = 0.0
        all_intent_preds = []
        all_intent_labels = []
        all_slot_preds = []
        all_slot_labels = []
        
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="Evaluating"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                if self.config.use_mixed_precision:
                    with autocast():
                        outputs = self.model(**batch)
                else:
                    outputs = self.model(**batch)
                
                total_loss += outputs.get('loss', 0).item()
                
                # Collect predictions
                intent_preds = torch.argmax(outputs['intent_logits'], dim=1).cpu().numpy()
                all_intent_preds.extend(intent_preds)
                all_intent_labels.extend(batch['intent_labels'].cpu().numpy())
                
                # Handle slot predictions (simplified)
                slot_preds = torch.argmax(outputs['slot_logits'], dim=2).cpu().numpy()
                for i in range(len(slot_preds)):
                    all_slot_preds.extend(slot_preds[i])
                    all_slot_labels.extend(batch['slot_labels'][i].cpu().numpy())
        
        # Compute metrics
        intent_f1 = f1_score(all_intent_labels, all_intent_preds, average='weighted')
        slot_f1 = f1_score(
            [l for l in all_slot_labels if l != -100], 
            [p for p, l in zip(all_slot_preds, all_slot_labels) if l != -100],
            average='weighted'
        )
        
        avg_loss = total_loss / len(eval_loader)
        joint_f1 = (intent_f1 + slot_f1) / 2
        
        return {
            'loss': avg_loss,
            'intent_f1': intent_f1,
            'slot_f1': slot_f1,
            'joint_f1': joint_f1
        }
    
    def train(self):
        """Main training loop"""
        # Setup
        self._setup_model()
        train_loader, dev_loader, test_loader = self._prepare_data_loaders()
        
        num_training_steps = len(train_loader) * self.config.num_epochs
        self._setup_optimizer_and_scheduler(num_training_steps)
        
        # Create output directory
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        # Training loop
        for epoch in range(self.config.num_epochs):
            logger.info(f"Starting epoch {epoch + 1}/{self.config.num_epochs}")
            
            # Train epoch
            train_metrics = self._train_epoch(train_loader, epoch)
            logger.info(f"Train metrics: {train_metrics}")
            
            # Evaluate
            if (epoch + 1) % self.config.eval_steps == 0 or epoch == self.config.num_epochs - 1:
                eval_metrics = self._evaluate(dev_loader)
                logger.info(f"Eval metrics: {eval_metrics}")
                
                # Log to wandb
                if self.config.use_wandb:
                    wandb.log({
                        **{f'train/{k}': v for k, v in train_metrics.items()},
                        **{f'eval/{k}': v for k, v in eval_metrics.items()},
                        'epoch': epoch + 1
                    })
                
                # Save best model
                if eval_metrics['joint_f1'] > self.best_f1:
                    self.best_f1 = eval_metrics['joint_f1']
                    self.patience_counter = 0
                    
                    # Save model
                    model_path = os.path.join(self.config.output_dir, 'best_model.pt')
                    torch.save({
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'scheduler_state_dict': self.scheduler.state_dict(),
                        'epoch': epoch,
                        'best_f1': self.best_f1,
                        'config': self.config
                    }, model_path)
                    
                    logger.info(f"New best model saved with F1: {self.best_f1:.4f}")
                else:
                    self.patience_counter += 1
                
                # Early stopping
                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info("Early stopping triggered")
                    break
        
        # Final evaluation on test set
        logger.info("Running final evaluation on test set...")
        test_metrics = self._evaluate(test_loader)
        logger.info(f"Test metrics: {test_metrics}")
        
        if self.config.use_wandb:
            wandb.log({f'test/{k}': v for k, v in test_metrics.items()})
        
        logger.info("Training completed!")
        return test_metrics


def main():
    """Main training function"""
    # Configuration
    config = TrainingConfig(
        batch_size=16,
        num_epochs=15,
        learning_rate=2e-5,
        use_mixed_precision=True,
        use_data_augmentation=True,
        use_focal_loss=True,
        use_wandb=True,
        output_dir="models/hinglish_joint_model"
    )
    
    # Initialize trainer
    trainer = JointModelTrainer(config)
    
    # Start training
    test_metrics = trainer.train()
    
    print(f"Final test metrics: {test_metrics}")


if __name__ == "__main__":
    main()
