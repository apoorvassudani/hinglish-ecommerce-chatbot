"""
Real-time Inference API for Hinglish E-commerce Chatbot

This module provides:
1. Fast real-time inference with response generation
2. Cultural context-aware processing
3. Confidence scoring and uncertainty handling
4. Response caching and optimization
5. API endpoints for integration
"""

import os
import json
import logging
import asyncio
import time
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
import uuid

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, pipeline
import numpy as np

# FastAPI imports
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Redis for caching
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logging.warning("Redis not available. Caching will be disabled.")

# Local imports
from ..models.joint_model import JointIntentSlotModel, ModelConfig, create_joint_model
from ..preprocessing.text_preprocessing import HinglishTextPreprocessor, PreprocessingConfig

logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference service"""
    # Model settings
    model_path: str = "models/hinglish_joint_model/best_model.pt"
    model_config_path: str = "models/hinglish_joint_model/config.json"
    device: str = "auto"  # auto, cpu, cuda
    
    # Performance settings
    batch_size: int = 32
    max_seq_length: int = 512
    use_cache: bool = True
    cache_ttl: int = 3600  # 1 hour
    
    # Response generation
    generate_responses: bool = True
    response_model_name: str = "microsoft/DialoGPT-medium"
    max_response_length: int = 100
    
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    enable_cors: bool = True
    api_key: Optional[str] = None
    
    # Confidence thresholds
    intent_confidence_threshold: float = 0.7
    slot_confidence_threshold: float = 0.6
    low_confidence_fallback: bool = True
    
    # Redis settings (if available)
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0


# Pydantic models for API
class ChatRequest(BaseModel):
    text: str = Field(..., description="User input text in Hinglish")
    user_id: Optional[str] = Field(None, description="User identifier for context")
    session_id: Optional[str] = Field(None, description="Session identifier")
    include_confidence: bool = Field(False, description="Include confidence scores")
    generate_response: bool = Field(True, description="Generate response text")


class IntentPrediction(BaseModel):
    intent: str = Field(..., description="Predicted intent")
    confidence: float = Field(..., description="Confidence score")
    alternatives: List[Dict[str, float]] = Field(default_factory=list, description="Alternative intents")


class SlotPrediction(BaseModel):
    slots: List[Dict[str, str]] = Field(..., description="Extracted slots")
    entities: List[Dict] = Field(..., description="Named entities with positions")
    confidence: float = Field(..., description="Overall slot confidence")


class CulturalContext(BaseModel):
    festivals: List[str] = Field(default_factory=list)
    regional_markers: List[str] = Field(default_factory=list)
    emotions: List[str] = Field(default_factory=list)
    cultural_phrases: List[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    request_id: str = Field(..., description="Unique request identifier")
    intent_prediction: IntentPrediction
    slot_prediction: SlotPrediction
    cultural_context: CulturalContext
    response_text: Optional[str] = Field(None, description="Generated response")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    model_version: str = Field("1.0", description="Model version")


class HinglishChatbotInference:
    """Main inference engine for Hinglish chatbot"""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.device = self._setup_device()
        
        # Initialize components
        self.model = None
        self.tokenizer = None
        self.preprocessor = HinglishTextPreprocessor(PreprocessingConfig())
        self.response_generator = None
        
        # Cache setup
        self.cache = None
        if config.use_cache and REDIS_AVAILABLE:
            self._setup_cache()
        
        # Load model
        self._load_model()
        
        # Initialize response generator
        if config.generate_responses:
            self._setup_response_generator()
        
        # Intent and slot mappings
        self.intent_id_to_label = {}
        self.slot_id_to_label = {}
        self._load_label_mappings()
        
        logger.info("Hinglish Chatbot Inference Engine initialized")
    
    def _setup_device(self) -> torch.device:
        """Setup computational device"""
        if self.config.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            return torch.device(self.config.device)
    
    def _setup_cache(self):
        """Setup Redis cache"""
        try:
            self.cache = redis.Redis(
                host=self.config.redis_host,
                port=self.config.redis_port,
                db=self.config.redis_db,
                decode_responses=True
            )
            # Test connection
            self.cache.ping()
            logger.info("Redis cache connected successfully")
        except Exception as e:
            logger.warning(f"Could not connect to Redis: {e}. Caching disabled.")
            self.cache = None
    
    def _load_model(self):
        """Load trained model"""
        if not os.path.exists(self.config.model_path):
            raise FileNotFoundError(f"Model not found at {self.config.model_path}")
        
        # Load model config if available
        model_config = ModelConfig()
        if os.path.exists(self.config.model_config_path):
            with open(self.config.model_config_path, 'r') as f:
                config_dict = json.load(f)
                model_config = ModelConfig(**config_dict)
        
        # Load model
        checkpoint = torch.load(self.config.model_path, map_location=self.device)
        self.model = create_joint_model(model_config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load tokenizer
        tokenizer_name = model_config.ensemble_models[0] if model_config.ensemble_models else "ai4bharat/indic-bert"
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        logger.info(f"Model loaded from {self.config.model_path}")
    
    def _setup_response_generator(self):
        """Setup response generation pipeline"""
        try:
            self.response_generator = pipeline(
                "text-generation",
                model=self.config.response_model_name,
                device=0 if self.device.type == "cuda" else -1
            )
            logger.info(f"Response generator loaded: {self.config.response_model_name}")
        except Exception as e:
            logger.warning(f"Could not load response generator: {e}")
            self.response_generator = None
    
    def _load_label_mappings(self):
        """Load intent and slot label mappings"""
        # These would typically be saved during training
        # For now, using placeholder mappings
        self.intent_id_to_label = {
            0: "price_inquiry",
            1: "product_search",
            2: "discount_inquiry",
            3: "delivery_inquiry",
            4: "return_policy",
            5: "general_inquiry",
            6: "complaint",
            7: "compliment",
            8: "greeting",
            9: "goodbye"
        }
        
        self.slot_id_to_label = {
            0: "O",
            1: "B-PRODUCT",
            2: "I-PRODUCT", 
            3: "B-BRAND",
            4: "I-BRAND",
            5: "B-PRICE",
            6: "I-PRICE",
            7: "B-QUANTITY",
            8: "I-QUANTITY",
            9: "B-SIZE",
            10: "I-SIZE",
            11: "B-COLOR",
            12: "I-COLOR"
        }
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        import hashlib
        return f"hinglish_chat:{hashlib.md5(text.encode()).hexdigest()}"
    
    def _get_from_cache(self, cache_key: str) -> Optional[Dict]:
        """Get prediction from cache"""
        if not self.cache:
            return None
        
        try:
            cached_result = self.cache.get(cache_key)
            if cached_result:
                return json.loads(cached_result)
        except Exception as e:
            logger.warning(f"Cache read error: {e}")
        
        return None
    
    def _save_to_cache(self, cache_key: str, result: Dict):
        """Save prediction to cache"""
        if not self.cache:
            return
        
        try:
            self.cache.setex(
                cache_key, 
                self.config.cache_ttl, 
                json.dumps(result, default=str)
            )
        except Exception as e:
            logger.warning(f"Cache write error: {e}")
    
    async def predict_intent_and_slots(self, text: str) -> Tuple[Dict, Dict, Dict]:
        """
        Predict intent and slots for input text
        
        Args:
            text: Input text in Hinglish
            
        Returns:
            Tuple of (intent_prediction, slot_prediction, cultural_context)
        """
        # Check cache first
        cache_key = self._get_cache_key(text)
        if self.config.use_cache:
            cached_result = self._get_from_cache(cache_key)
            if cached_result:
                return (
                    cached_result["intent"],
                    cached_result["slots"],
                    cached_result["cultural_context"]
                )
        
        # Preprocess text
        processed_data = self.preprocessor.preprocess_single_text(text)
        processed_text = processed_data['processed']
        cultural_context = processed_data['metadata']['cultural_context']
        
        # Tokenize
        inputs = self.tokenizer(
            processed_text,
            return_tensors="pt",
            max_length=self.config.max_seq_length,
            padding=True,
            truncation=True
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Model inference
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Process intent prediction
        intent_logits = outputs['intent_logits']
        intent_probs = F.softmax(intent_logits, dim=-1)
        intent_pred = torch.argmax(intent_probs, dim=-1).item()
        intent_confidence = intent_probs[0, intent_pred].item()
        
        # Get top alternatives
        top_k_values, top_k_indices = torch.topk(intent_probs[0], k=3)
        intent_alternatives = [
            {
                "intent": self.intent_id_to_label.get(idx.item(), f"intent_{idx.item()}"),
                "confidence": conf.item()
            }
            for conf, idx in zip(top_k_values[1:], top_k_indices[1:])
        ]
        
        intent_prediction = {
            "intent": self.intent_id_to_label.get(intent_pred, f"intent_{intent_pred}"),
            "confidence": intent_confidence,
            "alternatives": intent_alternatives
        }
        
        # Process slot prediction
        slot_logits = outputs['slot_logits']
        slot_probs = F.softmax(slot_logits, dim=-1)
        slot_preds = torch.argmax(slot_probs, dim=-1)[0].cpu().numpy()
        
        # Extract entities from slot predictions
        entities = self._extract_entities_from_slots(
            processed_text.split(), slot_preds, slot_probs[0].cpu().numpy()
        )
        
        slot_prediction = {
            "slots": [
                {
                    "token": token,
                    "label": self.slot_id_to_label.get(slot_id, f"slot_{slot_id}")
                }
                for token, slot_id in zip(processed_text.split(), slot_preds)
            ],
            "entities": entities,
            "confidence": np.mean(np.max(slot_probs[0].cpu().numpy(), axis=-1))
        }
        
        # Prepare result for caching
        result = {
            "intent": intent_prediction,
            "slots": slot_prediction,
            "cultural_context": cultural_context
        }
        
        # Cache result
        if self.config.use_cache:
            self._save_to_cache(cache_key, result)
        
        return intent_prediction, slot_prediction, cultural_context
    
    def _extract_entities_from_slots(self, tokens: List[str], slot_preds: np.ndarray,
                                   slot_probs: np.ndarray) -> List[Dict]:
        """Extract named entities from slot predictions"""
        entities = []
        current_entity = None
        
        for i, (token, slot_id) in enumerate(zip(tokens, slot_preds)):
            slot_label = self.slot_id_to_label.get(slot_id, f"slot_{slot_id}")
            confidence = np.max(slot_probs[i])
            
            if slot_label.startswith('B-'):
                if current_entity:
                    entities.append(current_entity)
                
                current_entity = {
                    "type": slot_label[2:],
                    "text": token,
                    "start": i,
                    "end": i,
                    "confidence": confidence
                }
            
            elif slot_label.startswith('I-') and current_entity:
                if slot_label[2:] == current_entity["type"]:
                    current_entity["text"] += f" {token}"
                    current_entity["end"] = i
                    current_entity["confidence"] = min(current_entity["confidence"], confidence)
                else:
                    entities.append(current_entity)
                    current_entity = None
            
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        if current_entity:
            entities.append(current_entity)
        
        return entities
    
    async def generate_response(self, intent: str, entities: List[Dict],
                              cultural_context: Dict, original_text: str) -> str:
        """
        Generate contextual response based on intent and entities
        
        Args:
            intent: Predicted intent
            entities: Extracted entities
            cultural_context: Cultural context information
            original_text: Original user input
            
        Returns:
            Generated response text
        """
        if not self.response_generator:
            return self._generate_template_response(intent, entities, cultural_context)
        
        # Create context-aware prompt
        prompt = self._create_response_prompt(intent, entities, cultural_context, original_text)
        
        try:
            # Generate response
            response = self.response_generator(
                prompt,
                max_length=self.config.max_response_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True
            )
            
            generated_text = response[0]['generated_text']
            # Extract only the new part (after the prompt)
            response_text = generated_text[len(prompt):].strip()
            
            return response_text
        
        except Exception as e:
            logger.warning(f"Response generation failed: {e}")
            return self._generate_template_response(intent, entities, cultural_context)
    
    def _create_response_prompt(self, intent: str, entities: List[Dict],
                              cultural_context: Dict, original_text: str) -> str:
        """Create prompt for response generation"""
        # Extract key information
        products = [e['text'] for e in entities if e['type'] == 'PRODUCT']
        brands = [e['text'] for e in entities if e['type'] == 'BRAND']
        prices = [e['text'] for e in entities if e['type'] == 'PRICE']
        
        # Cultural markers
        festivals = cultural_context.get('festivals', [])
        regional_markers = cultural_context.get('regional_markers', [])
        
        # Build context-aware prompt
        prompt = f"User query: {original_text}\nIntent: {intent}\n"
        
        if products:
            prompt += f"Products mentioned: {', '.join(products)}\n"
        if brands:
            prompt += f"Brands mentioned: {', '.join(brands)}\n"
        if prices:
            prompt += f"Prices mentioned: {', '.join(prices)}\n"
        if festivals:
            prompt += f"Festival context: {', '.join(festivals)}\n"
        
        prompt += "Response:"
        
        return prompt
    
    def _generate_template_response(self, intent: str, entities: List[Dict],
                                  cultural_context: Dict) -> str:
        """Generate template-based response"""
        responses = {
            "price_inquiry": [
                "Main aapke liye price check kar raha hun. Kya specific product chahiye?",
                "Price ke liye main help kar sakta hun bhai. Konsa product dekhna hai?",
                "Batao konsa item ka price chahiye, main check karta hun."
            ],
            "product_search": [
                "Acha product search kar raha hun aapke liye. Koi specific brand prefer karte hain?",
                "Product dhund raha hun. Thoda wait karo, best options batata hun.",
                "Samjha bhai, product search karta hun. Budget kya hai?"
            ],
            "discount_inquiry": [
                "Haan yaar, achhe offers chal rahe hain! Festival season mein bahut discount hai.",
                "Discount ki baat kar rahe ho? Main latest offers check kar deta hun.",
                "Offers toh hamesha chalte rehte hain. Konsa category dekhna hai?"
            ],
            "delivery_inquiry": [
                "Delivery usually 2-3 days mein ho jaati hai. Kahan deliver karna hai?",
                "Shipping time check kar deta hun. Pin code batao?",
                "Express delivery bhi available hai. Address confirm kar do."
            ],
            "greeting": [
                "Namaste! Main aapki help kar sakta hun. Kya chahiye?",
                "Hello bhai! Kaise help kar sakta hun aaj?",
                "Hi! Shopping karne aaye ho? Kya dekhna hai?"
            ]
        }
        
        # Add cultural context to response
        base_responses = responses.get(intent, ["Main aapki help kar sakta hun. Kya chahiye?"])
        response = np.random.choice(base_responses)
        
        # Add festival context if present
        festivals = cultural_context.get('festivals', [])
        if festivals:
            if 'diwali' in festivals:
                response += " Diwali special offers bhi chal rahe hain!"
            elif 'eid' in festivals:
                response += " Eid ke liye special discounts hain!"
        
        return response
    
    async def process_chat_request(self, request: ChatRequest) -> ChatResponse:
        """
        Process complete chat request
        
        Args:
            request: Chat request with user input
            
        Returns:
            Complete chat response
        """
        start_time = time.time()
        request_id = str(uuid.uuid4())
        
        try:
            # Predict intent and slots
            intent_pred, slot_pred, cultural_context = await self.predict_intent_and_slots(request.text)
            
            # Check confidence thresholds
            intent_confidence_ok = intent_pred['confidence'] >= self.config.intent_confidence_threshold
            slot_confidence_ok = slot_pred['confidence'] >= self.config.slot_confidence_threshold
            
            # Generate response if requested
            response_text = None
            if request.generate_response:
                if intent_confidence_ok and slot_confidence_ok:
                    response_text = await self.generate_response(
                        intent_pred['intent'], 
                        slot_pred['entities'], 
                        cultural_context,
                        request.text
                    )
                elif self.config.low_confidence_fallback:
                    response_text = "Sorry, main theek se samjha nahi. Phir se batao?"
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            
            # Build response
            response = ChatResponse(
                request_id=request_id,
                intent_prediction=IntentPrediction(**intent_pred),
                slot_prediction=SlotPrediction(**slot_pred),
                cultural_context=CulturalContext(**cultural_context),
                response_text=response_text,
                processing_time_ms=processing_time
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing chat request: {e}")
            raise HTTPException(status_code=500, detail=str(e))


# FastAPI app
app = FastAPI(
    title="Hinglish E-commerce Chatbot API",
    description="Advanced chatbot for code-mixed Hindi-English e-commerce queries",
    version="1.0.0"
)

# Global inference engine
inference_engine: Optional[HinglishChatbotInference] = None


@app.on_event("startup")
async def startup_event():
    """Initialize inference engine on startup"""
    global inference_engine
    config = InferenceConfig()
    inference_engine = HinglishChatbotInference(config)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    global inference_engine
    if inference_engine and inference_engine.cache:
        inference_engine.cache.close()


# API endpoints
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Main chat endpoint"""
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return await inference_engine.process_chat_request(request)


@app.post("/predict")
async def predict_endpoint(request: Dict[str, str]):
    """Simple prediction endpoint"""
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    text = request.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")
    
    chat_request = ChatRequest(
        text=text,
        generate_response=False,
        include_confidence=True
    )
    
    response = await inference_engine.process_chat_request(chat_request)
    
    return {
        "intent": response.intent_prediction.intent,
        "intent_confidence": response.intent_prediction.confidence,
        "slots": [{"text": e["text"], "type": e["type"]} for e in response.slot_prediction.entities],
        "cultural_context": response.cultural_context.dict()
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": inference_engine is not None,
        "timestamp": time.time()
    }


@app.get("/model_info")
async def model_info():
    """Get model information"""
    if not inference_engine:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return {
        "model_version": "1.0",
        "device": str(inference_engine.device),
        "intent_labels": list(inference_engine.intent_id_to_label.values()),
        "slot_labels": list(inference_engine.slot_id_to_label.values()),
        "cache_enabled": inference_engine.cache is not None
    }


def main():
    """Run the inference server"""
    config = InferenceConfig()
    
    # Setup CORS
    if config.enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    # Run server
    uvicorn.run(
        app,
        host=config.api_host,
        port=config.api_port,
        log_level="info"
    )


if __name__ == "__main__":
    main()
