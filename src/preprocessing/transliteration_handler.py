#!/usr/bin/env python3
"""
Advanced Transliteration Handler for Hinglish Text
Handles Hindi-English transliteration variants with built-in mappings
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class HinglishTransliterationHandler:
    """
    Advanced transliteration handler for Hinglish text processing
    Handles common Hindi-English variations and phonetic mappings
    """
    
    def __init__(self, load_external_data: bool = True):
        self.word_mappings = {}
        self.phonetic_rules = {}
        self.common_variations = {}
        
        # Initialize built-in mappings
        self._init_builtin_mappings()
        
        # Load external transliteration data if available
        if load_external_data:
            self._load_external_mappings()
    
    def _init_builtin_mappings(self):
        """Initialize built-in transliteration mappings for common Hinglish words"""
        
        # Common Hindi words with multiple English transliterations
        self.common_variations = {
            # Greetings and acknowledgments
            "achha": ["accha", "acha", "achaa", "aacha"],
            "theek": ["thik", "theak", "teek", "tik"],
            "namaskar": ["namaskaar", "namaskar"],
            "namaste": ["namasthe", "namashte"],
            
            # Questions and responses  
            "kya": ["kiya", "kyaa", "kia"],
            "kaise": ["kese", "kaishe", "kse"],
            "kahan": ["kaha", "kha", "kahan"],
            "kyun": ["kyon", "kyu", "kiyon"],
            "kab": ["kaab", "kb"],
            
            # Common expressions
            "bhai": ["bai", "bhay", "bhaai"],
            "yaar": ["yar", "yaaar", "yrr"],
            "dost": ["dosth", "dost"],
            "ji": ["jee", "g"],
            "haan": ["han", "haa", "ha"],
            "nahi": ["nhi", "nahin", "nai"],
            
            # Shopping/E-commerce terms
            "kitna": ["kitne", "kittna", "kitna"],
            "paisa": ["paise", "paisaa", "pysa"],
            "rupya": ["rupaye", "rupee", "rs"],
            "daam": ["dam", "daam"],
            "sasta": ["saste", "sasta"],
            "mehnga": ["mehenga", "mahanga", "mehanga"],
            
            # Time expressions
            "abhi": ["abi", "abhee", "ab"],
            "kal": ["kaal", "kl"],
            "aaj": ["aj", "aaaaaj"],
            
            # Emotions
            "khushi": ["khusi", "khushee", "kushi"],
            "dukh": ["dookh", "dukh"],
            "pareshan": ["pareshaan", "preshan"],
            
            # Family terms
            "mummy": ["mama", "mam", "mumma"],
            "papa": ["pappa", "pa"],
            "didi": ["deedi", "di"],
            "bhaiya": ["bhaiyya", "bha", "bhai"],
            
            # Food items
            "khana": ["khaana", "khanna"],
            "chai": ["cha", "chaay"],
            "pani": ["paani", "water"],
            
            # Common verbs
            "karna": ["krna", "karo", "kar"],
            "jana": ["jaana", "jao", "ja"],
            "lena": ["lene", "le", "lo"],
            "dena": ["dene", "de", "do"],
            "dekh": ["dekho", "dekhna", "dekh"],
            
            # Courtesy words
            "please": ["pls", "plz", "plss"],
            "sorry": ["sry", "sori", "sorri"],
            "thanks": ["thnx", "thx", "thanku", "ty"],
        }
        
        # Phonetic substitution rules for Hindi sounds
        self.phonetic_rules = {
            # Consonant variations
            r"ph": "f",
            r"th": "t", 
            r"dh": "d",
            r"bh": "b",
            r"gh": "g",
            r"kh": "k",
            r"ch": "c",
            r"sh": "s",
            r"zh": "z",
            
            # Vowel variations
            r"aa": "a",
            r"ee": "i", 
            r"oo": "u",
            r"ai": "e",
            r"au": "o",
            
            # Common English endings in Hindi words
            r"ing$": "",
            r"ed$": "",
            r"s$": "",
        }
        
        # Create reverse mappings
        self.word_mappings = {}
        for canonical, variations in self.common_variations.items():
            # Map canonical to itself
            self.word_mappings[canonical] = canonical
            # Map all variations to canonical form
            for variation in variations:
                self.word_mappings[variation] = canonical
    
    def _load_external_mappings(self):
        """Load transliteration mappings from external dataset if available"""
        try:
            # Try to load from Kaggle dataset if downloaded
            data_path = Path("data/processed/transliteration_pairs.json")
            if data_path.exists():
                with open(data_path, 'r', encoding='utf-8') as f:
                    external_mappings = json.load(f)
                    self.word_mappings.update(external_mappings)
                    logger.info(f"✅ Loaded {len(external_mappings)} external transliteration pairs")
            else:
                logger.info("ℹ️  No external transliteration data found, using built-in mappings")
        except Exception as e:
            logger.warning(f"⚠️  Could not load external transliteration data: {e}")
    
    def normalize_word(self, word: str) -> str:
        """Normalize a single word using transliteration mappings"""
        # Clean the word
        word = word.lower().strip()
        
        # Direct mapping lookup
        if word in self.word_mappings:
            return self.word_mappings[word]
        
        # Apply phonetic rules
        normalized = word
        for pattern, replacement in self.phonetic_rules.items():
            normalized = re.sub(pattern, replacement, normalized)
        
        return normalized if normalized != word else word
    
    def normalize_text(self, text: str) -> str:
        """Normalize entire text by transliterating individual words"""
        if not text:
            return text
        
        # Tokenize preserving punctuation and spaces
        tokens = re.findall(r'\b\w+\b|\W+', text)
        
        normalized_tokens = []
        for token in tokens:
            if re.match(r'\w+', token):  # Word token
                normalized = self.normalize_word(token)
                normalized_tokens.append(normalized)
            else:  # Punctuation/whitespace
                normalized_tokens.append(token)
        
        return ''.join(normalized_tokens)
    
    def get_variations(self, word: str) -> List[str]:
        """Get all known variations of a word"""
        word = word.lower().strip()
        
        # Find canonical form
        canonical = self.word_mappings.get(word, word)
        
        # Find all variations that map to this canonical form
        variations = [canonical]
        for variant, canon in self.word_mappings.items():
            if canon == canonical and variant != canonical:
                variations.append(variant)
        
        return variations
    
    def is_hinglish_word(self, word: str) -> bool:
        """Check if a word is a known Hinglish word"""
        return word.lower().strip() in self.word_mappings
    
    def get_hinglish_statistics(self, text: str) -> Dict[str, int]:
        """Get statistics about Hinglish content in text"""
        if not text:
            return {"total_words": 0, "hinglish_words": 0, "hinglish_percentage": 0.0}
        
        words = re.findall(r'\b\w+\b', text.lower())
        total_words = len(words)
        hinglish_words = sum(1 for word in words if self.is_hinglish_word(word))
        
        return {
            "total_words": total_words,
            "hinglish_words": hinglish_words,
            "hinglish_percentage": (hinglish_words / total_words * 100) if total_words > 0 else 0.0
        }
    
    def extract_hinglish_terms(self, text: str) -> Set[str]:
        """Extract all Hinglish terms from text"""
        if not text:
            return set()
        
        words = re.findall(r'\b\w+\b', text.lower())
        return {word for word in words if self.is_hinglish_word(word)}
    
    def augment_text_with_variations(self, text: str, max_variations: int = 2) -> List[str]:
        """Generate text variations by substituting transliteration alternatives"""
        if not text:
            return [text]
        
        variations = [text]
        words = re.findall(r'\b\w+\b', text)
        
        for word in words:
            if self.is_hinglish_word(word):
                word_variations = self.get_variations(word)
                if len(word_variations) > 1:
                    # Create new variations by substituting this word
                    new_variations = []
                    for variation_text in variations[:max_variations]:
                        for word_variant in word_variations[:2]:  # Limit word variants
                            if word_variant != word:
                                new_text = re.sub(r'\b' + re.escape(word) + r'\b', 
                                                word_variant, variation_text, count=1)
                                new_variations.append(new_text)
                    variations.extend(new_variations)
        
        # Remove duplicates and limit total variations
        return list(set(variations))[:max_variations + 1]
    
    def create_transliteration_augmentation_data(self, texts: List[str]) -> List[Tuple[str, str]]:
        """Create augmentation pairs for training data"""
        augmentation_pairs = []
        
        for text in texts:
            variations = self.augment_text_with_variations(text, max_variations=3)
            normalized = self.normalize_text(text)
            
            # Add pairs: (variation -> normalized)
            for variation in variations:
                if variation != normalized:
                    augmentation_pairs.append((variation, normalized))
        
        return augmentation_pairs
    
    def save_mappings(self, filepath: str):
        """Save current transliteration mappings to file"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.word_mappings, f, ensure_ascii=False, indent=2)
            logger.info(f"✅ Saved {len(self.word_mappings)} transliteration mappings to {filepath}")
        except Exception as e:
            logger.error(f"❌ Error saving mappings: {e}")
    
    def load_mappings(self, filepath: str):
        """Load transliteration mappings from file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                loaded_mappings = json.load(f)
                self.word_mappings.update(loaded_mappings)
            logger.info(f"✅ Loaded {len(loaded_mappings)} transliteration mappings from {filepath}")
        except Exception as e:
            logger.error(f"❌ Error loading mappings: {e}")


def demo_transliteration():
    """Demonstrate transliteration capabilities"""
    print("🔤 Hinglish Transliteration Handler Demo")
    print("=" * 50)
    
    handler = HinglishTransliterationHandler()
    
    # Test sentences
    test_sentences = [
        "yaar ye phone kitne ka hai bhai?",
        "acha toh maine kaha tha ki main kal aunga",
        "ji han, mujhe yeh pasand hai, kya daam hai?",
        "mama please ek chai lao na",
        "bhaiya thoda sa discount milega kya?",
        "sry yaar, main pareshaan tha",
        "thnx dost, bahut achha lagga",
    ]
    
    for sentence in test_sentences:
        normalized = handler.normalize_text(sentence)
        stats = handler.get_hinglish_statistics(sentence)
        hinglish_terms = handler.extract_hinglish_terms(sentence)
        variations = handler.augment_text_with_variations(sentence, max_variations=2)
        
        print(f"\n📝 Original: {sentence}")
        print(f"✨ Normalized: {normalized}")
        print(f"📊 Hinglish: {stats['hinglish_percentage']:.1f}% ({stats['hinglish_words']}/{stats['total_words']} words)")
        print(f"🔍 Hinglish terms: {', '.join(sorted(hinglish_terms))}")
        print(f"🔄 Variations: {len(variations)}")
        for i, variation in enumerate(variations[:3]):
            print(f"   {i+1}. {variation}")


if __name__ == "__main__":
    demo_transliteration()
