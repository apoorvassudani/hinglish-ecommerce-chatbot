"""
Comprehensive Evaluation Metrics for Hinglish E-commerce Joint Model

This module provides:
1. Intent classification metrics with cultural context awareness
2. Slot filling evaluation with entity-specific scoring
3. Joint evaluation metrics for holistic performance
4. Cultural sensitivity and bias analysis
5. Error analysis and failure case identification
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from collections import defaultdict, Counter
import json
import logging
from dataclasses import dataclass
from pathlib import Path

# Core metrics libraries
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import seqeval.metrics as seq_metrics

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation pipeline"""
    # Output settings
    output_dir: str = "evaluation_results"
    save_plots: bool = True
    save_detailed_reports: bool = True
    
    # Evaluation types
    evaluate_intent: bool = True
    evaluate_slots: bool = True
    evaluate_joint: bool = True
    evaluate_cultural_context: bool = True
    
    # Analysis settings
    perform_error_analysis: bool = True
    analyze_cultural_bias: bool = True
    compute_confidence_metrics: bool = True
    
    # Visualization settings
    plot_confusion_matrix: bool = True
    plot_class_distribution: bool = True
    plot_confidence_distribution: bool = True


class IntentEvaluator:
    """Specialized evaluator for intent classification"""
    
    def __init__(self):
        self.cultural_intents = {
            'festival_related': ['diwali_sale', 'eid_offer', 'festival_discount'],
            'regional_specific': ['local_delivery', 'regional_product'],
            'cultural_context': ['gift_suggestion', 'cultural_item']
        }
    
    def evaluate_intent_classification(self, y_true: List[int], y_pred: List[int], 
                                     label_names: List[str] = None,
                                     y_proba: Optional[np.ndarray] = None) -> Dict:
        """
        Comprehensive intent classification evaluation
        
        Args:
            y_true: True intent labels
            y_pred: Predicted intent labels
            label_names: Intent label names
            y_proba: Prediction probabilities (if available)
            
        Returns:
            Dictionary with detailed evaluation metrics
        """
        results = {}
        
        # Basic metrics
        results['accuracy'] = accuracy_score(y_true, y_pred)
        results['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        results['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        results['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        results['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        results['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        results['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        if label_names:
            class_report = classification_report(
                y_true, y_pred, 
                target_names=label_names, 
                output_dict=True,
                zero_division=0
            )
            results['per_class_metrics'] = class_report
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        results['confusion_matrix'] = cm.tolist()
        
        # AUC-ROC (if probabilities available)
        if y_proba is not None:
            try:
                n_classes = len(np.unique(y_true))
                if n_classes > 2:
                    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
                    auc_scores = []
                    for i in range(n_classes):
                        if np.sum(y_true_bin[:, i]) > 0:  # Check if class exists
                            auc = roc_auc_score(y_true_bin[:, i], y_proba[:, i])
                            auc_scores.append(auc)
                    results['auc_macro'] = np.mean(auc_scores) if auc_scores else 0.0
                else:
                    results['auc'] = roc_auc_score(y_true, y_proba[:, 1])
            except Exception as e:
                logger.warning(f"Could not compute AUC: {e}")
                results['auc_macro'] = 0.0
        
        # Cultural context metrics
        if label_names:
            cultural_metrics = self._evaluate_cultural_intents(
                y_true, y_pred, label_names
            )
            results['cultural_metrics'] = cultural_metrics
        
        # Confidence analysis
        if y_proba is not None:
            confidence_metrics = self._analyze_prediction_confidence(
                y_true, y_pred, y_proba
            )
            results['confidence_analysis'] = confidence_metrics
        
        return results
    
    def _evaluate_cultural_intents(self, y_true: List[int], y_pred: List[int], 
                                 label_names: List[str]) -> Dict:
        """Evaluate performance on culturally sensitive intents"""
        cultural_performance = {}
        
        for category, intent_list in self.cultural_intents.items():
            # Find indices of cultural intents
            cultural_indices = []
            for i, label in enumerate(label_names):
                if any(cultural_intent in label.lower() for cultural_intent in intent_list):
                    cultural_indices.append(i)
            
            if cultural_indices:
                # Filter predictions for cultural intents
                cultural_mask = [i for i, true_label in enumerate(y_true) 
                               if true_label in cultural_indices]
                
                if cultural_mask:
                    cult_y_true = [y_true[i] for i in cultural_mask]
                    cult_y_pred = [y_pred[i] for i in cultural_mask]
                    
                    cultural_performance[category] = {
                        'accuracy': accuracy_score(cult_y_true, cult_y_pred),
                        'f1': f1_score(cult_y_true, cult_y_pred, average='weighted', zero_division=0),
                        'count': len(cultural_mask)
                    }
        
        return cultural_performance
    
    def _analyze_prediction_confidence(self, y_true: List[int], y_pred: List[int],
                                     y_proba: np.ndarray) -> Dict:
        """Analyze prediction confidence and calibration"""
        max_proba = np.max(y_proba, axis=1)
        
        # Confidence statistics
        confidence_stats = {
            'mean_confidence': np.mean(max_proba),
            'median_confidence': np.median(max_proba),
            'std_confidence': np.std(max_proba),
            'min_confidence': np.min(max_proba),
            'max_confidence': np.max(max_proba)
        }
        
        # Confidence vs accuracy analysis
        correct_predictions = (np.array(y_true) == np.array(y_pred))
        
        # Bin by confidence levels
        confidence_bins = np.linspace(0, 1, 11)
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for i in range(len(confidence_bins) - 1):
            bin_mask = (max_proba >= confidence_bins[i]) & (max_proba < confidence_bins[i + 1])
            if np.sum(bin_mask) > 0:
                bin_accuracy = np.mean(correct_predictions[bin_mask])
                bin_confidence = np.mean(max_proba[bin_mask])
                bin_count = np.sum(bin_mask)
                
                bin_accuracies.append(bin_accuracy)
                bin_confidences.append(bin_confidence)
                bin_counts.append(int(bin_count))
            else:
                bin_accuracies.append(0)
                bin_confidences.append(0)
                bin_counts.append(0)
        
        # Expected Calibration Error (ECE)
        total_samples = len(y_true)
        ece = sum(
            (count / total_samples) * abs(acc - conf)
            for acc, conf, count in zip(bin_accuracies, bin_confidences, bin_counts)
            if count > 0
        )
        
        confidence_stats.update({
            'calibration_bins': {
                'accuracies': bin_accuracies,
                'confidences': bin_confidences,
                'counts': bin_counts
            },
            'expected_calibration_error': ece,
            'confidence_correct_mean': np.mean(max_proba[correct_predictions]),
            'confidence_incorrect_mean': np.mean(max_proba[~correct_predictions])
        })
        
        return confidence_stats


class SlotEvaluator:
    """Specialized evaluator for slot filling (sequence labeling)"""
    
    def __init__(self):
        self.entity_types = {
            'product': ['B-PRODUCT', 'I-PRODUCT'],
            'brand': ['B-BRAND', 'I-BRAND'],
            'price': ['B-PRICE', 'I-PRICE'],
            'quantity': ['B-QUANTITY', 'I-QUANTITY'],
            'size': ['B-SIZE', 'I-SIZE'],
            'color': ['B-COLOR', 'I-COLOR']
        }
    
    def evaluate_slot_filling(self, y_true: List[List[str]], y_pred: List[List[str]]) -> Dict:
        """
        Comprehensive slot filling evaluation using seqeval
        
        Args:
            y_true: True slot labels (list of sequences)
            y_pred: Predicted slot labels (list of sequences)
            
        Returns:
            Dictionary with detailed evaluation metrics
        """
        results = {}
        
        # Overall metrics using seqeval
        results['accuracy'] = seq_metrics.accuracy_score(y_true, y_pred)
        results['precision'] = seq_metrics.precision_score(y_true, y_pred)
        results['recall'] = seq_metrics.recall_score(y_true, y_pred)
        results['f1'] = seq_metrics.f1_score(y_true, y_pred)
        
        # Per-entity-type metrics
        entity_results = {}
        for entity_type, entity_labels in self.entity_types.items():
            # Extract sequences for this entity type
            filtered_true = []
            filtered_pred = []
            
            for true_seq, pred_seq in zip(y_true, y_pred):
                filtered_true_seq = []
                filtered_pred_seq = []
                
                for true_label, pred_label in zip(true_seq, pred_seq):
                    if true_label in entity_labels or true_label == 'O':
                        filtered_true_seq.append(true_label)
                        filtered_pred_seq.append(pred_label if pred_label in entity_labels else 'O')
                    else:
                        filtered_true_seq.append('O')
                        filtered_pred_seq.append('O')
                
                filtered_true.append(filtered_true_seq)
                filtered_pred.append(filtered_pred_seq)
            
            # Calculate metrics for this entity type
            if any(label != 'O' for seq in filtered_true for label in seq):
                entity_results[entity_type] = {
                    'precision': seq_metrics.precision_score(filtered_true, filtered_pred),
                    'recall': seq_metrics.recall_score(filtered_true, filtered_pred),
                    'f1': seq_metrics.f1_score(filtered_true, filtered_pred),
                    'support': sum(1 for seq in filtered_true for label in seq if label != 'O')
                }
            else:
                entity_results[entity_type] = {
                    'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 0
                }
        
        results['per_entity_metrics'] = entity_results
        
        # Classification report
        try:
            flat_true = [label for seq in y_true for label in seq]
            flat_pred = [label for seq in y_pred for label in seq]
            
            class_report = classification_report(
                flat_true, flat_pred,
                output_dict=True,
                zero_division=0
            )
            results['classification_report'] = class_report
        except Exception as e:
            logger.warning(f"Could not generate classification report: {e}")
        
        # Confusion matrix for flattened labels
        try:
            unique_labels = sorted(list(set(flat_true + flat_pred)))
            cm = confusion_matrix(flat_true, flat_pred, labels=unique_labels)
            results['confusion_matrix'] = cm.tolist()
            results['label_names'] = unique_labels
        except Exception as e:
            logger.warning(f"Could not generate confusion matrix: {e}")
        
        return results
    
    def analyze_slot_errors(self, y_true: List[List[str]], y_pred: List[List[str]],
                           texts: List[str] = None) -> Dict:
        """Analyze common slot filling errors"""
        error_analysis = {
            'boundary_errors': 0,
            'type_errors': 0,
            'missed_entities': 0,
            'spurious_entities': 0,
            'examples': []
        }
        
        for i, (true_seq, pred_seq) in enumerate(zip(y_true, y_pred)):
            # Extract entities from both sequences
            true_entities = self._extract_entities(true_seq)
            pred_entities = self._extract_entities(pred_seq)
            
            # Identify different types of errors
            for true_entity in true_entities:
                matching_pred = None
                for pred_entity in pred_entities:
                    if true_entity['span'] == pred_entity['span']:
                        matching_pred = pred_entity
                        break
                
                if matching_pred is None:
                    error_analysis['missed_entities'] += 1
                elif matching_pred['type'] != true_entity['type']:
                    error_analysis['type_errors'] += 1
                # Check for boundary errors
                else:
                    boundary_match = False
                    for pred_entity in pred_entities:
                        if (true_entity['type'] == pred_entity['type'] and 
                            len(set(true_entity['span']) & set(pred_entity['span'])) > 0):
                            if true_entity['span'] != pred_entity['span']:
                                error_analysis['boundary_errors'] += 1
                            boundary_match = True
                            break
                    
                    if not boundary_match:
                        error_analysis['missed_entities'] += 1
            
            # Count spurious entities
            for pred_entity in pred_entities:
                if not any(true_entity['span'] == pred_entity['span'] 
                          for true_entity in true_entities):
                    error_analysis['spurious_entities'] += 1
            
            # Store example if there are errors and we have text
            if (len(true_entities) != len(pred_entities) or 
                any(t['type'] != p['type'] for t, p in zip(true_entities, pred_entities))) and texts:
                error_analysis['examples'].append({
                    'text': texts[i] if i < len(texts) else "",
                    'true_entities': true_entities,
                    'pred_entities': pred_entities
                })
        
        return error_analysis
    
    def _extract_entities(self, labels: List[str]) -> List[Dict]:
        """Extract entity spans from BIO labels"""
        entities = []
        current_entity = None
        
        for i, label in enumerate(labels):
            if label.startswith('B-'):
                if current_entity:
                    entities.append(current_entity)
                current_entity = {
                    'type': label[2:],
                    'span': [i],
                    'start': i,
                    'end': i
                }
            elif label.startswith('I-') and current_entity and label[2:] == current_entity['type']:
                current_entity['span'].append(i)
                current_entity['end'] = i
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        if current_entity:
            entities.append(current_entity)
        
        return entities


class JointEvaluator:
    """Joint evaluation combining intent and slot metrics"""
    
    def __init__(self):
        self.intent_evaluator = IntentEvaluator()
        self.slot_evaluator = SlotEvaluator()
    
    def evaluate_joint_model(self, intent_true: List[int], intent_pred: List[int],
                           slot_true: List[List[str]], slot_pred: List[List[str]],
                           intent_proba: Optional[np.ndarray] = None,
                           intent_labels: List[str] = None,
                           texts: List[str] = None) -> Dict:
        """
        Comprehensive joint evaluation
        
        Args:
            intent_true: True intent labels
            intent_pred: Predicted intent labels
            slot_true: True slot label sequences
            slot_pred: Predicted slot label sequences
            intent_proba: Intent prediction probabilities
            intent_labels: Intent label names
            texts: Original texts for error analysis
            
        Returns:
            Dictionary with comprehensive evaluation results
        """
        results = {}
        
        # Intent evaluation
        intent_results = self.intent_evaluator.evaluate_intent_classification(
            intent_true, intent_pred, intent_labels, intent_proba
        )
        results['intent_metrics'] = intent_results
        
        # Slot evaluation
        slot_results = self.slot_evaluator.evaluate_slot_filling(slot_true, slot_pred)
        results['slot_metrics'] = slot_results
        
        # Joint metrics
        joint_accuracy = sum(
            1 for i, j, s_t, s_p in zip(intent_true, intent_pred, slot_true, slot_pred)
            if i == j and s_t == s_p
        ) / len(intent_true)
        
        joint_f1 = (intent_results['f1_weighted'] + slot_results['f1']) / 2
        
        results['joint_metrics'] = {
            'joint_accuracy': joint_accuracy,
            'joint_f1': joint_f1,
            'intent_weight': 0.5,
            'slot_weight': 0.5
        }
        
        # Error analysis
        if texts:
            error_analysis = self._analyze_joint_errors(
                intent_true, intent_pred, slot_true, slot_pred, texts, intent_labels
            )
            results['error_analysis'] = error_analysis
        
        return results
    
    def _analyze_joint_errors(self, intent_true: List[int], intent_pred: List[int],
                            slot_true: List[List[str]], slot_pred: List[List[str]],
                            texts: List[str], intent_labels: List[str] = None) -> Dict:
        """Analyze joint model errors"""
        error_types = {
            'intent_only_errors': 0,
            'slot_only_errors': 0,
            'both_errors': 0,
            'no_errors': 0,
            'examples': {
                'intent_only': [],
                'slot_only': [],
                'both_errors': []
            }
        }
        
        for i, (i_true, i_pred, s_true, s_pred, text) in enumerate(
            zip(intent_true, intent_pred, slot_true, slot_pred, texts)
        ):
            intent_correct = i_true == i_pred
            slot_correct = s_true == s_pred
            
            example = {
                'text': text,
                'intent_true': intent_labels[i_true] if intent_labels else i_true,
                'intent_pred': intent_labels[i_pred] if intent_labels else i_pred,
                'slots_true': s_true,
                'slots_pred': s_pred
            }
            
            if intent_correct and slot_correct:
                error_types['no_errors'] += 1
            elif intent_correct and not slot_correct:
                error_types['slot_only_errors'] += 1
                if len(error_types['examples']['slot_only']) < 10:
                    error_types['examples']['slot_only'].append(example)
            elif not intent_correct and slot_correct:
                error_types['intent_only_errors'] += 1
                if len(error_types['examples']['intent_only']) < 10:
                    error_types['examples']['intent_only'].append(example)
            else:
                error_types['both_errors'] += 1
                if len(error_types['examples']['both_errors']) < 10:
                    error_types['examples']['both_errors'].append(example)
        
        return error_types


class CulturalBiasAnalyzer:
    """Analyzer for cultural bias and fairness in model predictions"""
    
    def __init__(self):
        self.cultural_markers = {
            'festivals': ['diwali', 'eid', 'holi', 'christmas', 'navratri'],
            'regional_terms': ['bhai', 'yaar', 'ji', 'boss', 'anna'],
            'languages': ['hindi', 'english', 'hinglish']
        }
    
    def analyze_cultural_bias(self, texts: List[str], predictions: List[int],
                            true_labels: List[int], label_names: List[str] = None) -> Dict:
        """Analyze cultural bias in model predictions"""
        bias_analysis = {}
        
        # Categorize texts by cultural markers
        categorized_texts = self._categorize_texts_by_culture(texts)
        
        # Analyze performance across cultural categories
        for category, text_indices in categorized_texts.items():
            if text_indices:
                category_preds = [predictions[i] for i in text_indices]
                category_true = [true_labels[i] for i in text_indices]
                
                category_accuracy = accuracy_score(category_true, category_preds)
                category_f1 = f1_score(category_true, category_preds, average='weighted', zero_division=0)
                
                bias_analysis[category] = {
                    'count': len(text_indices),
                    'accuracy': category_accuracy,
                    'f1': category_f1,
                    'sample_texts': [texts[i] for i in text_indices[:3]]
                }
        
        # Compute fairness metrics
        fairness_metrics = self._compute_fairness_metrics(bias_analysis)
        bias_analysis['fairness_metrics'] = fairness_metrics
        
        return bias_analysis
    
    def _categorize_texts_by_culture(self, texts: List[str]) -> Dict[str, List[int]]:
        """Categorize texts by cultural markers"""
        categories = defaultdict(list)
        
        for i, text in enumerate(texts):
            text_lower = text.lower()
            
            # Check for festival markers
            for festival in self.cultural_markers['festivals']:
                if festival in text_lower:
                    categories[f'festival_{festival}'].append(i)
            
            # Check for regional terms
            for term in self.cultural_markers['regional_terms']:
                if term in text_lower:
                    categories[f'regional_{term}'].append(i)
            
            # Check language composition
            if any(marker in text_lower for marker in ['hai', 'ka', 'ki', 'ke', 'mein']):
                categories['hindi_heavy'].append(i)
            elif text_lower.isascii() and not any(marker in text_lower for marker in self.cultural_markers['regional_terms']):
                categories['english_only'].append(i)
            else:
                categories['code_mixed'].append(i)
        
        return dict(categories)
    
    def _compute_fairness_metrics(self, bias_analysis: Dict) -> Dict:
        """Compute fairness metrics across cultural categories"""
        accuracies = [data['accuracy'] for data in bias_analysis.values() if isinstance(data, dict) and 'accuracy' in data]
        f1_scores = [data['f1'] for data in bias_analysis.values() if isinstance(data, dict) and 'f1' in data]
        
        if not accuracies:
            return {'error': 'No valid accuracy scores found'}
        
        return {
            'accuracy_std': np.std(accuracies),
            'accuracy_range': max(accuracies) - min(accuracies),
            'f1_std': np.std(f1_scores),
            'f1_range': max(f1_scores) - min(f1_scores),
            'mean_accuracy': np.mean(accuracies),
            'mean_f1': np.mean(f1_scores)
        }


class IntentSlotEvaluator:
    """Main evaluator class combining all evaluation components"""
    
    def __init__(self, config: EvaluationConfig = None):
        self.config = config or EvaluationConfig()
        self.joint_evaluator = JointEvaluator()
        self.bias_analyzer = CulturalBiasAnalyzer()
        
        # Create output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
    
    def comprehensive_evaluation(self, 
                               intent_true: List[int],
                               intent_pred: List[int],
                               slot_true: List[List[str]],
                               slot_pred: List[List[str]],
                               texts: List[str],
                               intent_labels: List[str] = None,
                               intent_proba: Optional[np.ndarray] = None) -> Dict:
        """
        Run comprehensive evaluation pipeline
        
        Args:
            intent_true: True intent labels
            intent_pred: Predicted intent labels
            slot_true: True slot sequences
            slot_pred: Predicted slot sequences
            texts: Original text inputs
            intent_labels: Intent label names
            intent_proba: Intent prediction probabilities
            
        Returns:
            Complete evaluation results
        """
        logger.info("Starting comprehensive evaluation...")
        
        results = {}
        
        # Joint model evaluation
        joint_results = self.joint_evaluator.evaluate_joint_model(
            intent_true, intent_pred, slot_true, slot_pred,
            intent_proba, intent_labels, texts
        )
        results.update(joint_results)
        
        # Cultural bias analysis
        if self.config.analyze_cultural_bias:
            bias_results = self.bias_analyzer.analyze_cultural_bias(
                texts, intent_pred, intent_true, intent_labels
            )
            results['cultural_bias_analysis'] = bias_results
        
        # Generate visualizations
        if self.config.save_plots:
            self._generate_visualizations(results)
        
        # Save detailed reports
        if self.config.save_detailed_reports:
            self._save_detailed_reports(results)
        
        # Compute summary metrics
        summary = self._compute_summary_metrics(results)
        results['summary'] = summary
        
        logger.info("Evaluation completed successfully")
        return results
    
    def _generate_visualizations(self, results: Dict):
        """Generate and save evaluation visualizations"""
        # Intent confusion matrix
        if 'intent_metrics' in results and 'confusion_matrix' in results['intent_metrics']:
            plt.figure(figsize=(10, 8))
            cm = np.array(results['intent_metrics']['confusion_matrix'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Intent Classification Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            plt.savefig(f"{self.config.output_dir}/intent_confusion_matrix.png")
            plt.close()
        
        # Confidence distribution
        if ('intent_metrics' in results and 
            'confidence_analysis' in results['intent_metrics']):
            confidence_data = results['intent_metrics']['confidence_analysis']
            
            plt.figure(figsize=(12, 4))
            
            # Confidence histogram
            plt.subplot(1, 2, 1)
            plt.hist([confidence_data['confidence_correct_mean'], 
                     confidence_data['confidence_incorrect_mean']], 
                    bins=20, alpha=0.7, label=['Correct', 'Incorrect'])
            plt.xlabel('Confidence')
            plt.ylabel('Frequency')
            plt.title('Confidence Distribution')
            plt.legend()
            
            # Calibration plot
            plt.subplot(1, 2, 2)
            bin_data = confidence_data['calibration_bins']
            plt.plot(bin_data['confidences'], bin_data['accuracies'], 'o-', label='Model')
            plt.plot([0, 1], [0, 1], '--', label='Perfect Calibration')
            plt.xlabel('Confidence')
            plt.ylabel('Accuracy')
            plt.title('Calibration Plot')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(f"{self.config.output_dir}/confidence_analysis.png")
            plt.close()
    
    def _save_detailed_reports(self, results: Dict):
        """Save detailed evaluation reports"""
        # JSON report
        with open(f"{self.config.output_dir}/evaluation_results.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Text report
        with open(f"{self.config.output_dir}/evaluation_report.txt", 'w') as f:
            f.write("HINGLISH E-COMMERCE CHATBOT EVALUATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            if 'summary' in results:
                f.write("SUMMARY METRICS\n")
                f.write("-" * 20 + "\n")
                for key, value in results['summary'].items():
                    f.write(f"{key}: {value:.4f}\n")
                f.write("\n")
            
            if 'intent_metrics' in results:
                f.write("INTENT CLASSIFICATION METRICS\n")
                f.write("-" * 30 + "\n")
                intent_metrics = results['intent_metrics']
                f.write(f"Accuracy: {intent_metrics['accuracy']:.4f}\n")
                f.write(f"F1 (Weighted): {intent_metrics['f1_weighted']:.4f}\n")
                f.write(f"Precision (Weighted): {intent_metrics['precision_weighted']:.4f}\n")
                f.write(f"Recall (Weighted): {intent_metrics['recall_weighted']:.4f}\n")
                f.write("\n")
            
            if 'slot_metrics' in results:
                f.write("SLOT FILLING METRICS\n")
                f.write("-" * 20 + "\n")
                slot_metrics = results['slot_metrics']
                f.write(f"F1: {slot_metrics['f1']:.4f}\n")
                f.write(f"Precision: {slot_metrics['precision']:.4f}\n")
                f.write(f"Recall: {slot_metrics['recall']:.4f}\n")
                f.write(f"Accuracy: {slot_metrics['accuracy']:.4f}\n")
                f.write("\n")
            
            if 'joint_metrics' in results:
                f.write("JOINT MODEL METRICS\n")
                f.write("-" * 20 + "\n")
                joint_metrics = results['joint_metrics']
                f.write(f"Joint Accuracy: {joint_metrics['joint_accuracy']:.4f}\n")
                f.write(f"Joint F1: {joint_metrics['joint_f1']:.4f}\n")
                f.write("\n")
    
    def _compute_summary_metrics(self, results: Dict) -> Dict:
        """Compute high-level summary metrics"""
        summary = {}
        
        if 'intent_metrics' in results:
            summary['intent_f1'] = results['intent_metrics']['f1_weighted']
            summary['intent_accuracy'] = results['intent_metrics']['accuracy']
        
        if 'slot_metrics' in results:
            summary['slot_f1'] = results['slot_metrics']['f1']
            summary['slot_accuracy'] = results['slot_metrics']['accuracy']
        
        if 'joint_metrics' in results:
            summary['joint_f1'] = results['joint_metrics']['joint_f1']
            summary['joint_accuracy'] = results['joint_metrics']['joint_accuracy']
        
        # Overall performance score
        if 'intent_f1' in summary and 'slot_f1' in summary:
            summary['overall_score'] = (summary['intent_f1'] + summary['slot_f1']) / 2
        
        return summary


def compute_joint_metrics(intent_true: List[int], intent_pred: List[int],
                         slot_true: List[List[str]], slot_pred: List[List[str]],
                         **kwargs) -> Dict:
    """
    Convenience function for quick joint evaluation
    
    Args:
        intent_true: True intent labels
        intent_pred: Predicted intent labels
        slot_true: True slot sequences
        slot_pred: Predicted slot sequences
        **kwargs: Additional arguments
        
    Returns:
        Basic joint metrics
    """
    evaluator = IntentSlotEvaluator()
    results = evaluator.comprehensive_evaluation(
        intent_true, intent_pred, slot_true, slot_pred, 
        kwargs.get('texts', [''] * len(intent_true)),
        kwargs.get('intent_labels'),
        kwargs.get('intent_proba')
    )
    
    return results['summary'] if 'summary' in results else results


if __name__ == "__main__":
    # Example usage
    intent_true = [0, 1, 2, 0, 1]
    intent_pred = [0, 1, 1, 0, 1]
    slot_true = [['O', 'B-PRODUCT', 'O'], ['O', 'O'], ['B-BRAND', 'I-BRAND'], ['O'], ['B-PRICE']]
    slot_pred = [['O', 'B-PRODUCT', 'O'], ['O', 'O'], ['B-BRAND', 'O'], ['O'], ['B-PRICE']]
    texts = ["iPhone latest model", "good quality", "Samsung phone", "okay", "100 rupees"]
    
    evaluator = IntentSlotEvaluator()
    results = evaluator.comprehensive_evaluation(
        intent_true, intent_pred, slot_true, slot_pred, texts
    )
    
    print("Evaluation Results:")
    print(f"Intent F1: {results['summary']['intent_f1']:.4f}")
    print(f"Slot F1: {results['summary']['slot_f1']:.4f}")
    print(f"Joint F1: {results['summary']['joint_f1']:.4f}")
