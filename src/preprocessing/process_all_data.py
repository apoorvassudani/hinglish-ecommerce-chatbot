#!/usr/bin/env python3
"""
Complete Data Processor for Hinglish Chatbot
Processes all downloaded datasets and prepares them for training
"""

import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ProcessedSample:
    """Data structure for processed training samples"""
    text: str
    intent: str
    slots: List[Dict[str, str]]  # [{"text": "word", "label": "B-ENTITY"}]
    domain: str
    source: str
    language: str  # "hinglish", "english", "mixed"

class HinglishDataProcessor:
    """Process all downloaded datasets for Hinglish chatbot training"""
    
    def __init__(self, data_dir: str = "e:/BB proj/data"):
        self.data_dir = Path(data_dir)
        self.processed_samples = []
        
        # Intent mappings for different datasets
        self.intent_mappings = {
            "sentiment": {
                "positive": "positive_feedback",
                "negative": "negative_feedback",
                "1": "negative_feedback",
                "2": "negative_feedback", 
                "3": "neutral_feedback",
                "4": "positive_feedback",
                "5": "positive_feedback"
            },
            "ecommerce": {
                "high_rating": "positive_feedback",
                "low_rating": "negative_feedback",
                "recommended": "product_recommendation"
            }
        }
    
    def process_hinglish_top_dataset(self) -> List[ProcessedSample]:
        """Process the Hinglish TOP dataset (main dataset for intent-slot)"""
        logger.info("🔄 Processing Hinglish TOP Dataset...")
        
        samples = []
        
        # Process human annotated data
        for split in ["train", "test", "validation"]:
            file_path = self.data_dir / "Human Annotated Data" / f"{split}.tsv"
            if file_path.exists():
                df = pd.read_csv(file_path, sep='\t')
                logger.info(f"Processing {split}.tsv: {len(df)} samples")
                
                for _, row in df.iterrows():
                    try:
                        # Parse Hinglish query and semantic parse
                        hinglish_text = row['cs_query']
                        hinglish_parse = row['cs_parse']
                        domain = row['domain']
                        
                        # Skip if any required field is missing or NaN
                        if pd.isna(hinglish_text) or pd.isna(hinglish_parse) or not hinglish_parse.strip():
                            continue
                        
                        # Extract intent and slots from parse
                        intent, slots = self._parse_semantic_annotation(hinglish_parse, hinglish_text)
                        
                        sample = ProcessedSample(
                            text=hinglish_text,
                            intent=intent,
                            slots=slots,
                            domain=domain,
                            source=f"hinglish_top_{split}",
                            language="hinglish"
                        )
                        samples.append(sample)
                    except Exception as e:
                        logger.warning(f"Skipping malformed row in {split}: {e}")
                        continue
        
        # Process synthetic data (sample to avoid overwhelming)
        synthetic_file = self.data_dir / "Synthetically Generated Data" / "train.tsv"
        if synthetic_file.exists():
            df = pd.read_csv(synthetic_file, sep='\t')
            logger.info(f"Processing synthetic data: {len(df)} samples (sampling 20K)")
            
            # Sample 20K for manageable training
            sampled_df = df.sample(n=min(20000, len(df)), random_state=42)
            
            for _, row in sampled_df.iterrows():
                try:
                    hinglish_text = row['cs_query']
                    # Synthetic data uses 'cs_parses' instead of 'cs_parse'
                    hinglish_parse = row['cs_parses'] if 'cs_parses' in row else row.get('cs_parse', '')
                    domain = row.get('domain', 'general')  # Default domain if missing
                    
                    # Skip if parse is empty or NaN
                    if pd.isna(hinglish_parse) or not hinglish_parse.strip():
                        continue
                        
                    intent, slots = self._parse_semantic_annotation(hinglish_parse, hinglish_text)
                    
                    sample = ProcessedSample(
                        text=hinglish_text,
                        intent=intent,
                        slots=slots,
                        domain=domain,
                        source="hinglish_top_synthetic",
                        language="hinglish"
                    )
                    samples.append(sample)
                except Exception as e:
                    logger.warning(f"Skipping malformed synthetic row: {e}")
                    continue
        
        logger.info(f"✅ Hinglish TOP: {len(samples)} samples processed")
        return samples
    
    def _parse_semantic_annotation(self, parse_str: str, text: str) -> Tuple[str, List[Dict[str, str]]]:
        """Parse semantic annotation to extract intent and slots"""
        
        # Extract intent (e.g., [IN:CREATE_ALARM ... ] -> CREATE_ALARM)
        intent_match = re.search(r'\[IN:([^\s\]]+)', parse_str)
        intent = intent_match.group(1) if intent_match else "unknown_intent"
        
        # Extract slots (e.g., [SL:DATE_TIME 9 : 30 am ko ] -> DATE_TIME)
        slots = []
        slot_patterns = re.findall(r'\[SL:([^\s\]]+)\s+([^\]]+)\]', parse_str)
        
        for slot_type, slot_text in slot_patterns:
            # Clean slot text
            slot_text = slot_text.strip()
            
            # Find position in original text (approximate)
            if slot_text in text:
                slots.append({
                    "text": slot_text,
                    "label": f"B-{slot_type}",
                    "slot_type": slot_type
                })
        
        return intent, slots
    
    def process_amazon_reviews(self) -> List[ProcessedSample]:
        """Process Amazon food reviews for e-commerce sentiment"""
        logger.info("🔄 Processing Amazon Reviews...")
        
        samples = []
        reviews_file = self.data_dir / "Reviews.csv"
        
        if reviews_file.exists():
            # Read in chunks to handle large file
            chunk_size = 10000
            processed_count = 0
            max_samples = 50000  # Limit for manageable training
            
            for chunk in pd.read_csv(reviews_file, chunksize=chunk_size):
                if processed_count >= max_samples:
                    break
                
                for _, row in chunk.iterrows():
                    if processed_count >= max_samples:
                        break
                    
                    # Combine summary and text for richer content
                    text = f"{row.get('Summary', '')} {row.get('Text', '')}".strip()
                    score = row.get('Score', 3)
                    
                    # Map score to intent
                    if score >= 4:
                        intent = "positive_feedback"
                    elif score <= 2:
                        intent = "negative_feedback" 
                    else:
                        intent = "neutral_feedback"
                    
                    # Extract basic entities (product names, prices, etc.)
                    slots = self._extract_ecommerce_entities(text)
                    
                    sample = ProcessedSample(
                        text=text[:500],  # Limit length
                        intent=intent,
                        slots=slots,
                        domain="ecommerce",
                        source="amazon_reviews",
                        language="english"
                    )
                    samples.append(sample)
                    processed_count += 1
        
        logger.info(f"✅ Amazon Reviews: {len(samples)} samples processed")
        return samples
    
    def process_clothing_reviews(self) -> List[ProcessedSample]:
        """Process women's clothing reviews"""
        logger.info("🔄 Processing Clothing Reviews...")
        
        samples = []
        clothing_file = self.data_dir / "Womens Clothing E-Commerce Reviews.csv"
        
        if clothing_file.exists():
            df = pd.read_csv(clothing_file)
            logger.info(f"Processing clothing reviews: {len(df)} samples")
            
            for _, row in df.iterrows():
                # Get review text
                review_text = str(row.get('Review Text', ''))
                title = str(row.get('Title', ''))
                text = f"{title} {review_text}".strip()
                
                if not text or text == 'nan':
                    continue
                
                # Map rating to intent
                rating = row.get('Rating', 3)
                if rating >= 4:
                    intent = "positive_feedback"
                elif rating <= 2:
                    intent = "negative_feedback"
                else:
                    intent = "neutral_feedback"
                
                # Check if recommended
                if row.get('Recommended IND', 0) == 1:
                    intent = "product_recommendation"
                
                slots = self._extract_ecommerce_entities(text)
                
                sample = ProcessedSample(
                    text=text[:500],
                    intent=intent,
                    slots=slots,
                    domain="fashion",
                    source="clothing_reviews",
                    language="english"
                )
                samples.append(sample)
        
        logger.info(f"✅ Clothing Reviews: {len(samples)} samples processed")
        return samples
    
    def process_imdb_reviews(self) -> List[ProcessedSample]:
        """Process IMDB movie reviews for sentiment analysis"""
        logger.info("🔄 Processing IMDB Reviews...")
        
        samples = []
        imdb_file = self.data_dir / "IMDB Dataset.csv"
        
        if imdb_file.exists():
            df = pd.read_csv(imdb_file)
            logger.info(f"Processing IMDB reviews: {len(df)} samples")
            
            # Sample for manageable training
            sampled_df = df.sample(n=min(20000, len(df)), random_state=42)
            
            for _, row in sampled_df.iterrows():
                text = str(row['review'])
                sentiment = row['sentiment']
                
                # Map sentiment to intent
                intent = "positive_feedback" if sentiment == "positive" else "negative_feedback"
                
                # Extract basic entities
                slots = self._extract_basic_entities(text)
                
                sample = ProcessedSample(
                    text=text[:500],  # Limit length
                    intent=intent,
                    slots=slots,
                    domain="general",
                    source="imdb_reviews",
                    language="english"
                )
                samples.append(sample)
        
        logger.info(f"✅ IMDB Reviews: {len(samples)} samples processed")
        return samples
    
    def _extract_ecommerce_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract e-commerce related entities from text"""
        slots = []
        
        # Price patterns
        price_patterns = [
            r'\$[\d,]+\.?\d*',
            r'[\d,]+\.?\d*\s*(?:dollars?|bucks?|\$)',
            r'rs\.?\s*[\d,]+',
            r'rupees?\s*[\d,]+'
        ]
        
        for pattern in price_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                slots.append({
                    "text": match.group(),
                    "label": "B-PRICE",
                    "slot_type": "PRICE"
                })
        
        # Product quality words
        quality_words = ['good', 'bad', 'excellent', 'poor', 'amazing', 'terrible', 'great', 'awful']
        for word in quality_words:
            if word in text.lower():
                slots.append({
                    "text": word,
                    "label": "B-QUALITY",
                    "slot_type": "QUALITY"
                })
        
        return slots[:5]  # Limit slots
    
    def _extract_basic_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract basic entities from text"""
        slots = []
        
        # Common positive/negative words
        sentiment_words = {
            'positive': ['good', 'great', 'excellent', 'amazing', 'wonderful', 'love', 'best'],
            'negative': ['bad', 'terrible', 'awful', 'hate', 'worst', 'horrible', 'disappointing']
        }
        
        for sentiment, words in sentiment_words.items():
            for word in words:
                if word in text.lower():
                    slots.append({
                        "text": word,
                        "label": f"B-{sentiment.upper()}",
                        "slot_type": sentiment.upper()
                    })
        
        return slots[:3]  # Limit slots
    
    def process_all_datasets(self) -> List[ProcessedSample]:
        """Process all datasets and return combined samples"""
        logger.info("🚀 Processing All Datasets...")
        
        all_samples = []
        
        # Process each dataset
        datasets = [
            ("Hinglish TOP", self.process_hinglish_top_dataset),
            ("Amazon Reviews", self.process_amazon_reviews),
            ("Clothing Reviews", self.process_clothing_reviews),
            ("IMDB Reviews", self.process_imdb_reviews)
        ]
        
        for dataset_name, processor_func in datasets:
            try:
                samples = processor_func()
                all_samples.extend(samples)
                logger.info(f"✅ {dataset_name}: {len(samples)} samples added")
            except Exception as e:
                logger.error(f"❌ Error processing {dataset_name}: {e}")
        
        logger.info(f"🎯 Total processed samples: {len(all_samples)}")
        
        # Save processed data
        self.save_processed_data(all_samples)
        
        return all_samples
    
    def save_processed_data(self, samples: List[ProcessedSample]):
        """Save processed data to files"""
        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to JSON serializable format
        data_dict = {
            "samples": [],
            "statistics": self._get_data_statistics(samples),
            "intent_labels": list(set(sample.intent for sample in samples)),
            "slot_labels": list(set(
                slot["slot_type"] for sample in samples 
                for slot in sample.slots if "slot_type" in slot
            ))
        }
        
        for sample in samples:
            data_dict["samples"].append({
                "text": sample.text,
                "intent": sample.intent,
                "slots": sample.slots,
                "domain": sample.domain,
                "source": sample.source,
                "language": sample.language
            })
        
        # Save complete dataset
        with open(output_dir / "complete_dataset.json", 'w', encoding='utf-8') as f:
            json.dump(data_dict, f, ensure_ascii=False, indent=2)
        
        # Save train/dev/test splits
        self._create_splits(samples, output_dir)
        
        logger.info(f"✅ Processed data saved to {output_dir}")
    
    def _create_splits(self, samples: List[ProcessedSample], output_dir: Path):
        """Create train/dev/test splits"""
        
        # Shuffle samples
        np.random.seed(42)
        shuffled_samples = samples.copy()
        np.random.shuffle(shuffled_samples)
        
        # Split ratios
        total = len(shuffled_samples)
        train_end = int(0.8 * total)
        dev_end = int(0.9 * total)
        
        splits = {
            "train": shuffled_samples[:train_end],
            "dev": shuffled_samples[train_end:dev_end],
            "test": shuffled_samples[dev_end:]
        }
        
        for split_name, split_samples in splits.items():
            split_data = {
                "samples": [
                    {
                        "text": s.text,
                        "intent": s.intent,
                        "slots": s.slots,
                        "domain": s.domain,
                        "source": s.source,
                        "language": s.language
                    } for s in split_samples
                ]
            }
            
            with open(output_dir / f"{split_name}.json", 'w', encoding='utf-8') as f:
                json.dump(split_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"📊 Data splits created: Train={len(splits['train'])}, Dev={len(splits['dev'])}, Test={len(splits['test'])}")
    
    def _get_data_statistics(self, samples: List[ProcessedSample]) -> Dict:
        """Get statistics about the processed data"""
        
        stats = {
            "total_samples": len(samples),
            "by_source": {},
            "by_domain": {},
            "by_language": {},
            "by_intent": {},
            "avg_text_length": np.mean([len(s.text) for s in samples]),
            "total_slots": sum(len(s.slots) for s in samples)
        }
        
        for sample in samples:
            # Count by source
            stats["by_source"][sample.source] = stats["by_source"].get(sample.source, 0) + 1
            # Count by domain  
            stats["by_domain"][sample.domain] = stats["by_domain"].get(sample.domain, 0) + 1
            # Count by language
            stats["by_language"][sample.language] = stats["by_language"].get(sample.language, 0) + 1
            # Count by intent
            stats["by_intent"][sample.intent] = stats["by_intent"].get(sample.intent, 0) + 1
        
        return stats

def main():
    """Process all datasets"""
    processor = HinglishDataProcessor()
    
    print("Hinglish Chatbot Data Processor")
    print("=" * 50)
    
    # Process all datasets
    samples = processor.process_all_datasets()
    
    print("\nProcessing Complete!")
    print(f"Total samples: {len(samples)}")
    print("Next step: Run training with 'python src/training/train_model.py'")

if __name__ == "__main__":
    main()
