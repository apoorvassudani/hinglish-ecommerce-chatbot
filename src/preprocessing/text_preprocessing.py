"""
Advanced Text Preprocessing Pipeline for Hinglish E-commerce Data

This module handles:
1. OOV word normalization and transliteration standardization
2. Mixed grammar parsing and structure understanding
3. Informal text cleaning and abbreviation expansion
4. Cultural context extraction and tagging
5. E-commerce entity preprocessing
"""

import re
import json
import logging
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
import unicodedata
import string
import emoji
from collections import defaultdict, Counter
import pandas as pd
import numpy as np

# Import language detection and transliteration libraries
try:
    from polyglot.detect import Detector
    from polyglot.text import Text
    POLYGLOT_AVAILABLE = True
except ImportError:
    POLYGLOT_AVAILABLE = False
    logging.warning("Polyglot not available. Language detection will be limited.")

try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    INDIC_TRANS_AVAILABLE = True
except ImportError:
    INDIC_TRANS_AVAILABLE = False
    logging.warning("Indic transliteration not available.")

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline"""
    # Text normalization
    normalize_unicode: bool = True
    normalize_whitespace: bool = True
    convert_to_lowercase: bool = True
    
    # Transliteration handling
    standardize_transliteration: bool = True
    handle_oov_words: bool = True
    
    # Cleaning options
    remove_extra_spaces: bool = True
    expand_abbreviations: bool = True
    normalize_punctuation: bool = True
    
    # Language processing
    detect_language_mixing: bool = True
    segment_code_mixed_text: bool = True
    
    # Cultural context
    extract_cultural_markers: bool = True
    tag_festival_references: bool = True
    
    # E-commerce specific
    normalize_product_mentions: bool = True
    standardize_price_expressions: bool = True
    
    # Output format
    preserve_original: bool = True
    add_metadata: bool = True


class TransliterationNormalizer:
    """Handles transliteration variations and standardization"""
    
    def __init__(self):
        self.transliteration_map = self._build_comprehensive_map()
        self.phonetic_variants = self._build_phonetic_variants()
        self.common_mistakes = self._build_common_mistakes()
        
    def _build_comprehensive_map(self) -> Dict[str, str]:
        """Build comprehensive transliteration mapping"""
        return {
            # Common Hindi words with variations
            'achha': 'acha', 'accha': 'acha', 'aacha': 'acha', 'achaa': 'acha',
            'theek': 'thik', 'thik': 'thik', 'teek': 'thik', 'tik': 'thik',
            'paisa': 'paisa', 'paise': 'paisa', 'paisay': 'paisa', 'pesa': 'paisa',
            'kya': 'kya', 'kia': 'kya', 'kyaa': 'kya', 'kya_hai': 'kya_hai',
            'hai': 'hai', 'he': 'hai', 'hain': 'hai', 'hei': 'hai',
            'nahi': 'nahi', 'nahin': 'nahi', 'nhi': 'nahi', 'na': 'nahi',
            'bahut': 'bahut', 'bohot': 'bahut', 'bhut': 'bahut', 'boht': 'bahut',
            'kitna': 'kitna', 'kitne': 'kitne', 'kitnay': 'kitne', 'ketna': 'kitna',
            'chahiye': 'chahiye', 'chaiye': 'chahiye', 'chaye': 'chahiye',
            'bhai': 'bhai', 'bhy': 'bhai', 'bai': 'bhai',
            'yaar': 'yaar', 'yar': 'yaar', 'yarr': 'yaar',
            'koi': 'koi', 'koyi': 'koi', 'koe': 'koi',
            'sabse': 'sabse', 'sb_se': 'sabse', 'sab_se': 'sabse',
            'wala': 'wala', 'wale': 'wale', 'waley': 'wale', 'wali': 'wali',
            'mera': 'mera', 'mere': 'mere', 'meri': 'meri', 'mra': 'mera',
            'tera': 'tera', 'tere': 'tere', 'teri': 'teri', 'tra': 'tera',
            'uska': 'uska', 'uske': 'uske', 'uski': 'uski', 'iska': 'iska',
            
            # E-commerce specific terms
            'delivery': 'delivery', 'delivary': 'delivery', 'deliveri': 'delivery',
            'discount': 'discount', 'diskaunt': 'discount', 'discnt': 'discount',
            'offer': 'offer', 'offar': 'offer', 'offfer': 'offer',
            'return': 'return', 'retrun': 'return', 'returnn': 'return',
            'exchange': 'exchange', 'exchng': 'exchange', 'xchange': 'exchange',
            'refund': 'refund', 'rafund': 'refund', 'refnd': 'refund',
            'product': 'product', 'prodct': 'product', 'prduct': 'product',
            'quality': 'quality', 'quilty': 'quality', 'qualiti': 'quality',
            'price': 'price', 'prise': 'price', 'pric': 'price',
            'shipping': 'shipping', 'shipng': 'shipping', 'shiping': 'shipping',
            
            # Regional variations
            'ji': 'ji', 'jee': 'ji', 'g': 'ji',  # Respectful suffix
            'haan': 'haan', 'han': 'haan', 'hna': 'haan',  # Yes
            'naa': 'naa', 'na': 'naa', 'nhi': 'naa',  # No
        }
    
    def _build_phonetic_variants(self) -> Dict[str, List[str]]:
        """Build phonetic variant mappings"""
        return {
            'acha': ['achha', 'accha', 'aacha', 'achaa'],
            'thik': ['theek', 'teek', 'tik', 'theak'],
            'paisa': ['paise', 'paisay', 'pesa', 'peisa'],
            'kya': ['kia', 'kyaa', 'kiya'],
            'hai': ['he', 'hain', 'hei', 'hae'],
            'bahut': ['bohot', 'bhut', 'boht', 'bahoot'],
            'kitna': ['ketna', 'kitne', 'kitnay'],
            'chahiye': ['chaiye', 'chaye', 'chahie'],
        }
    
    def _build_common_mistakes(self) -> Dict[str, str]:
        """Build common typing mistake mappings"""
        return {
            'teh': 'the', 'hte': 'the', 'adn': 'and',
            'waht': 'what', 'taht': 'that', 'wiht': 'with',
            'form': 'from', 'youe': 'your', 'yuo': 'you',
            'cna': 'can', 'jsut': 'just', 'shoudl': 'should',
        }
    
    def normalize_word(self, word: str) -> str:
        """Normalize a single word using transliteration mapping"""
        word_lower = word.lower()
        
        # Direct mapping
        if word_lower in self.transliteration_map:
            return self.transliteration_map[word_lower]
        
        # Common mistakes
        if word_lower in self.common_mistakes:
            return self.common_mistakes[word_lower]
        
        # Phonetic matching (simplified)
        for standard, variants in self.phonetic_variants.items():
            if word_lower in variants:
                return standard
        
        return word
    
    def normalize_text(self, text: str) -> str:
        """Normalize entire text"""
        words = text.split()
        normalized_words = [self.normalize_word(word) for word in words]
        return ' '.join(normalized_words)


class CulturalContextExtractor:
    """Extracts cultural markers and context from text"""
    
    def __init__(self):
        self.festival_keywords = self._load_festival_keywords()
        self.regional_markers = self._load_regional_markers()
        self.cultural_phrases = self._load_cultural_phrases()
        self.emotion_markers = self._load_emotion_markers()
    
    def _load_festival_keywords(self) -> Dict[str, List[str]]:
        """Load festival-related keywords"""
        return {
            'diwali': ['diwali', 'deepawali', 'diwali_sale', 'festive_lights', 'diyas'],
            'holi': ['holi', 'colors', 'holi_celebration', 'rang'],
            'eid': ['eid', 'ramadan', 'eid_mubarak', 'iftar'],
            'christmas': ['christmas', 'xmas', 'santa', 'christ'],
            'navratri': ['navratri', 'durga', 'garba', 'dandiya'],
            'karva_chauth': ['karva_chauth', 'karva', 'chauth'],
            'rakhi': ['rakhi', 'rakshabandhan', 'raksha_bandhan'],
            'durga_puja': ['durga_puja', 'puja', 'ma_durga'],
        }
    
    def _load_regional_markers(self) -> Dict[str, List[str]]:
        """Load regional linguistic markers"""
        return {
            'north_indian': ['ji', 'bhai', 'yaar', 'boss', 'saheb'],
            'mumbai': ['boss', 'ekdum', 'bindaas', 'mast'],
            'delhi': ['yaar', 'bhai', 'kidhar', 'kaha'],
            'bengali': ['dada', 'didi', 'mishti', 'bhalo'],
            'south_indian': ['anna', 'akka', 'mama', 'uncle'],
        }
    
    def _load_cultural_phrases(self) -> List[str]:
        """Load common cultural phrases"""
        return [
            'paisa_vasool', 'time_pass', 'full_masti', 'bindaas',
            'jugaad', 'chalta_hai', 'kya_baat', 'ekdum_badhiya',
            'full_paisa_vasool', 'mast_hai', 'solid_hai',
        ]
    
    def _load_emotion_markers(self) -> Dict[str, List[str]]:
        """Load emotional expression markers"""
        return {
            'excitement': ['yay', 'wow', 'amazing', 'superb', 'fantastic', 'mast'],
            'disappointment': ['yaar', 'arre', 'oh_no', 'sad', 'bekaar'],
            'surprise': ['kya', 'really', 'seriously', 'are_yaar'],
            'appreciation': ['thanks', 'dhanyawad', 'shukriya', 'good'],
        }
    
    def extract_context(self, text: str) -> Dict[str, List[str]]:
        """Extract cultural context from text"""
        text_lower = text.lower()
        context = {
            'festivals': [],
            'regional_markers': [],
            'cultural_phrases': [],
            'emotions': []
        }
        
        # Extract festival context
        for festival, keywords in self.festival_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                context['festivals'].append(festival)
        
        # Extract regional markers
        for region, markers in self.regional_markers.items():
            if any(marker in text_lower for marker in markers):
                context['regional_markers'].append(region)
        
        # Extract cultural phrases
        for phrase in self.cultural_phrases:
            if phrase in text_lower:
                context['cultural_phrases'].append(phrase)
        
        # Extract emotional context
        for emotion, markers in self.emotion_markers.items():
            if any(marker in text_lower for marker in markers):
                context['emotions'].append(emotion)
        
        return context


class EcommerceEntityNormalizer:
    """Normalizes e-commerce specific entities and expressions"""
    
    def __init__(self):
        self.brand_variations = self._load_brand_variations()
        self.product_categories = self._load_product_categories()
        self.price_patterns = self._compile_price_patterns()
        self.size_variations = self._load_size_variations()
        self.color_variations = self._load_color_variations()
    
    def _load_brand_variations(self) -> Dict[str, List[str]]:
        """Load brand name variations"""
        return {
            'apple': ['apple', 'aple', 'appel', 'appl'],
            'samsung': ['samsung', 'samsang', 'smasung', 'samung'],
            'xiaomi': ['xiaomi', 'mi', 'redmi', 'xiomi', 'shiaomi'],
            'oneplus': ['oneplus', 'one_plus', '1plus', 'onepl'],
            'nike': ['nike', 'niky', 'naike', 'nikey'],
            'adidas': ['adidas', 'addidas', 'adidaas', 'adidasss'],
            'flipkart': ['flipkart', 'flipart', 'flikart', 'flipcart'],
            'amazon': ['amazon', 'amazan', 'amzon', 'amazone'],
        }
    
    def _load_product_categories(self) -> Dict[str, List[str]]:
        """Load product category variations"""
        return {
            'mobile': ['mobile', 'phone', 'smartphone', 'cell', 'mobile_phone'],
            'laptop': ['laptop', 'leptop', 'laptap', 'computer', 'pc'],
            'shoes': ['shoes', 'shoos', 'chappals', 'sandals', 'footwear'],
            'clothes': ['clothes', 'dress', 'shirt', 'pant', 'clothing'],
            'book': ['book', 'books', 'novel', 'kitab', 'pustok'],
        }
    
    def _compile_price_patterns(self) -> List[re.Pattern]:
        """Compile regex patterns for price detection"""
        patterns = [
            r'₹\s*(\d+(?:,\d+)*(?:\.\d+)?)',  # ₹1000, ₹1,000
            r'rs\.?\s*(\d+(?:,\d+)*(?:\.\d+)?)',  # rs 1000, rs. 1000
            r'rupees?\s*(\d+(?:,\d+)*(?:\.\d+)?)',  # rupees 1000
            r'(\d+(?:,\d+)*(?:\.\d+)?)\s*rupees?',  # 1000 rupees
            r'(\d+(?:,\d+)*(?:\.\d+)?)\s*rs\.?',  # 1000 rs
            r'(\d+(?:,\d+)*(?:\.\d+)?)\s*₹',  # 1000₹
            r'(\d+)k',  # 10k for 10,000
            r'(\d+)\s*thousand',  # 10 thousand
            r'(\d+)\s*lakh',  # 1 lakh
        ]
        return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    
    def _load_size_variations(self) -> Dict[str, List[str]]:
        """Load size variations"""
        return {
            'small': ['s', 'small', 'sm', 'chota'],
            'medium': ['m', 'medium', 'med', 'madhyam'],
            'large': ['l', 'large', 'lg', 'bada'],
            'extra_large': ['xl', 'extra_large', 'x_large', 'bahut_bada'],
            'xxl': ['xxl', 'xx_large', 'double_xl'],
        }
    
    def _load_color_variations(self) -> Dict[str, List[str]]:
        """Load color variations"""
        return {
            'black': ['black', 'blak', 'kala', 'syah'],
            'white': ['white', 'whit', 'safed', 'ujla'],
            'red': ['red', 'lal', 'red_color', 'surkh'],
            'blue': ['blue', 'nila', 'neela', 'blu'],
            'green': ['green', 'hara', 'sabz', 'gren'],
            'yellow': ['yellow', 'peela', 'yelo', 'haldi'],
        }
    
    def normalize_brands(self, text: str) -> str:
        """Normalize brand names in text"""
        words = text.split()
        normalized_words = []
        
        for word in words:
            word_lower = word.lower()
            found = False
            for standard_brand, variations in self.brand_variations.items():
                if word_lower in variations:
                    normalized_words.append(standard_brand)
                    found = True
                    break
            if not found:
                normalized_words.append(word)
        
        return ' '.join(normalized_words)
    
    def extract_prices(self, text: str) -> List[Dict[str, str]]:
        """Extract and normalize price mentions"""
        prices = []
        for pattern in self.price_patterns:
            matches = pattern.finditer(text)
            for match in matches:
                price_text = match.group(0)
                price_value = match.group(1) if match.groups() else match.group(0)
                prices.append({
                    'original': price_text,
                    'normalized': price_value,
                    'position': match.span()
                })
        return prices
    
    def normalize_entities(self, text: str) -> str:
        """Comprehensive entity normalization"""
        # Normalize brands
        text = self.normalize_brands(text)
        
        # Normalize product categories
        words = text.split()
        normalized_words = []
        
        for word in words:
            word_lower = word.lower()
            found = False
            
            # Check product categories
            for category, variations in self.product_categories.items():
                if word_lower in variations:
                    normalized_words.append(category)
                    found = True
                    break
            
            # Check sizes
            if not found:
                for size, variations in self.size_variations.items():
                    if word_lower in variations:
                        normalized_words.append(size)
                        found = True
                        break
            
            # Check colors
            if not found:
                for color, variations in self.color_variations.items():
                    if word_lower in variations:
                        normalized_words.append(color)
                        found = True
                        break
            
            if not found:
                normalized_words.append(word)
        
        return ' '.join(normalized_words)


class HinglishTextPreprocessor:
    """Main preprocessing pipeline for Hinglish e-commerce text"""
    
    def __init__(self, config: PreprocessingConfig = None):
        self.config = config or PreprocessingConfig()
        self.transliterator = TransliterationNormalizer()
        self.cultural_extractor = CulturalContextExtractor()
        self.entity_normalizer = EcommerceEntityNormalizer()
        
        # Compile regex patterns
        self._compile_patterns()
        
        logger.info("Hinglish text preprocessor initialized")
    
    def _compile_patterns(self):
        """Compile frequently used regex patterns"""
        self.patterns = {
            'extra_spaces': re.compile(r'\s+'),
            'punctuation': re.compile(r'[^\w\s]'),
            'numbers': re.compile(r'\d+'),
            'emoji': re.compile(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]'),
            'url': re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'),
            'mention': re.compile(r'@[\w]+'),
            'hashtag': re.compile(r'#[\w]+'),
        }
    
    def _basic_cleaning(self, text: str) -> str:
        """Basic text cleaning operations"""
        if not text:
            return ""
        
        # Remove URLs
        text = self.patterns['url'].sub(' ', text)
        
        # Remove mentions and hashtags
        text = self.patterns['mention'].sub(' ', text)
        text = self.patterns['hashtag'].sub(' ', text)
        
        # Normalize unicode
        if self.config.normalize_unicode:
            text = unicodedata.normalize('NFKD', text)
        
        # Convert to lowercase
        if self.config.convert_to_lowercase:
            text = text.lower()
        
        # Remove extra spaces
        if self.config.remove_extra_spaces:
            text = self.patterns['extra_spaces'].sub(' ', text).strip()
        
        return text
    
    def _expand_abbreviations(self, text: str) -> str:
        """Expand common abbreviations and contractions"""
        abbreviations = {
            'u': 'you', 'ur': 'your', 'r': 'are', 'n': 'and',
            'w/': 'with', 'w/o': 'without', 'b4': 'before',
            'pls': 'please', 'plz': 'please', 'thx': 'thanks',
            'btw': 'by the way', 'fyi': 'for your information',
            'asap': 'as soon as possible', 'eta': 'estimated time arrival',
            'cod': 'cash on delivery', 'emi': 'monthly installment',
            'inr': 'rupees', 'rs': 'rupees',
            'k': 'thousand', 'lac': 'lakh', 'cr': 'crore',
            'pic': 'picture', 'pics': 'pictures', 'info': 'information',
            'msg': 'message', 'txt': 'text', 'no': 'number',
            'qty': 'quantity', 'pc': 'piece', 'pcs': 'pieces',
        }
        
        if not self.config.expand_abbreviations:
            return text
        
        words = text.split()
        expanded_words = []
        
        for word in words:
            word_clean = word.lower().strip('.,!?;:"\'')
            if word_clean in abbreviations:
                expanded_words.append(abbreviations[word_clean])
            else:
                expanded_words.append(word)
        
        return ' '.join(expanded_words)
    
    def _handle_emoji(self, text: str) -> Tuple[str, List[str]]:
        """Extract and optionally remove emoji"""
        emoji_list = []
        
        # Extract emoji
        emoji_matches = self.patterns['emoji'].findall(text)
        emoji_list.extend(emoji_matches)
        
        # Convert emoji to text descriptions
        try:
            text_with_emoji_desc = emoji.demojize(text, delimiters=(" [", "] "))
            return text_with_emoji_desc, emoji_list
        except:
            return text, emoji_list
    
    def _detect_language_segments(self, text: str) -> List[Dict]:
        """Detect language segments in code-mixed text"""
        if not POLYGLOT_AVAILABLE:
            return [{'text': text, 'language': 'unknown', 'confidence': 0.0}]
        
        segments = []
        words = text.split()
        
        for word in words:
            try:
                detector = Detector(word, quiet=True)
                lang = detector.language.code
                confidence = detector.language.confidence
                segments.append({
                    'text': word,
                    'language': lang,
                    'confidence': confidence
                })
            except:
                segments.append({
                    'text': word,
                    'language': 'unknown',
                    'confidence': 0.0
                })
        
        return segments
    
    def preprocess_single_text(self, text: str) -> Dict:
        """
        Preprocess a single text input
        
        Args:
            text: Raw input text
            
        Returns:
            Dictionary containing processed text and metadata
        """
        if not text or not isinstance(text, str):
            return {
                'original': text,
                'processed': '',
                'metadata': {'error': 'Invalid input'}
            }
        
        # Store original
        original_text = text
        
        # Basic cleaning
        text = self._basic_cleaning(text)
        
        # Handle emoji
        text, emoji_list = self._handle_emoji(text)
        
        # Expand abbreviations
        text = self._expand_abbreviations(text)
        
        # Normalize transliteration
        if self.config.standardize_transliteration:
            text = self.transliterator.normalize_text(text)
        
        # Normalize e-commerce entities
        if self.config.normalize_product_mentions:
            text = self.entity_normalizer.normalize_entities(text)
        
        # Extract cultural context
        cultural_context = {}
        if self.config.extract_cultural_markers:
            cultural_context = self.cultural_extractor.extract_context(original_text)
        
        # Extract prices
        prices = []
        if self.config.standardize_price_expressions:
            prices = self.entity_normalizer.extract_prices(original_text)
        
        # Language detection
        language_segments = []
        if self.config.detect_language_mixing:
            language_segments = self._detect_language_segments(text)
        
        # Build metadata
        metadata = {
            'original_length': len(original_text),
            'processed_length': len(text),
            'emoji_count': len(emoji_list),
            'cultural_context': cultural_context,
            'prices_found': len(prices),
            'language_segments': len(language_segments),
        }
        
        if self.config.add_metadata:
            metadata.update({
                'emoji_list': emoji_list,
                'prices': prices,
                'language_segments': language_segments,
            })
        
        result = {
            'processed': text,
            'metadata': metadata
        }
        
        if self.config.preserve_original:
            result['original'] = original_text
        
        return result
    
    def preprocess_batch(self, texts: List[str]) -> List[Dict]:
        """
        Preprocess a batch of texts
        
        Args:
            texts: List of raw texts
            
        Returns:
            List of processed text dictionaries
        """
        results = []
        for text in texts:
            result = self.preprocess_single_text(text)
            results.append(result)
        
        logger.info(f"Processed {len(texts)} texts")
        return results
    
    def preprocess_dataset(self, data_path: str, output_path: str = None) -> pd.DataFrame:
        """
        Preprocess an entire dataset
        
        Args:
            data_path: Path to input dataset
            output_path: Optional path to save processed data
            
        Returns:
            Processed DataFrame
        """
        # Load data
        if data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
        elif data_path.endswith('.json'):
            df = pd.read_json(data_path)
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
        
        # Identify text columns
        text_columns = [col for col in df.columns if df[col].dtype == 'object']
        
        processed_data = []
        for _, row in df.iterrows():
            processed_row = dict(row)
            
            for col in text_columns:
                if pd.notna(row[col]):
                    processed = self.preprocess_single_text(str(row[col]))
                    processed_row[f'{col}_processed'] = processed['processed']
                    if self.config.add_metadata:
                        processed_row[f'{col}_metadata'] = processed['metadata']
            
            processed_data.append(processed_row)
        
        processed_df = pd.DataFrame(processed_data)
        
        if output_path:
            processed_df.to_csv(output_path, index=False)
            logger.info(f"Processed dataset saved to {output_path}")
        
        return processed_df


# Factory function
def create_preprocessor(config: PreprocessingConfig = None) -> HinglishTextPreprocessor:
    """
    Factory function to create preprocessor with optimal configuration
    
    Args:
        config: Preprocessing configuration
        
    Returns:
        Initialized preprocessor
    """
    if config is None:
        config = PreprocessingConfig()
    
    return HinglishTextPreprocessor(config)


if __name__ == "__main__":
    # Example usage
    config = PreprocessingConfig(
        standardize_transliteration=True,
        extract_cultural_markers=True,
        normalize_product_mentions=True,
        add_metadata=True
    )
    
    preprocessor = create_preprocessor(config)
    
    # Test preprocessing
    test_texts = [
        "iPhone ka latest model kitne ka hai bhai?",
        "Diwali sale mein koi achha offer hai kya?",
        "Pls pls fast delivery chahiye yaar",
        "₹15000 mein koi acha laptop suggest karo"
    ]
    
    for text in test_texts:
        result = preprocessor.preprocess_single_text(text)
        print(f"Original: {text}")
        print(f"Processed: {result['processed']}")
        print(f"Cultural Context: {result['metadata']['cultural_context']}")
        print("-" * 50)
